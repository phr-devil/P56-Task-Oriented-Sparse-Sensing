# -*- coding: utf-8 -*-
"""R61 · 严格嵌套协议：适配器只用外层训练集 OOF 拟合，外层测试受试者零参与

用户 R61 B 节要求：用外层训练集 OOF 预测训练适配器，外层测试受试者不得参与任何有标签校准。

本脚本对比三种协议，量化"协议宽松度"带来的虚高：
  P-A 严格嵌套：adapter 在外层训练集的内层 OOF 上拟合（受试者不重叠），
                施加到外层测试受试者的预测上 —— 唯一可部署的口径。
  P-B 测试折留一受试者（R60 用的口径）：adapter 在外层测试折的其他受试者上拟合。
                该口径用了部署受试者的标签，不可部署，只作对照。
  P-C 无适配器：直接报告模型原始误差。

同时给出逐关节 vs 全局两种适配器，说明增益来自逐关节结构还是整体缩放。
配对不确定度按受试者自助法（2000 次）给出。

产物 r61_out/NESTED_<outer>.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r56_lib as L  # noqa: E402
from r55_data import NJ, joint_err  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r61_out")
JN = ["Head", "Neck", "Thorax", "Waist", "Hip", "LThigh", "LShin",
      "LFoot", "RThigh", "RShin", "RFoot", "LHand", "RHand", "?"]
BUD = ["0.05", "0.14", "0.28", "0.50"]


def metric(pred, gt, vis):
    return float(np.mean(np.nanmean(joint_err(pred, gt, vis), axis=1)))


def fit_affine(P, gt, vis, joint=True, lam=1e-3):
    """逐关节（或全局）仿射：pred' = a*pred + c，按坐标分别拟合，标准化后加岭。"""
    W = np.zeros((NJ, 2, 2), np.float32)   # (joint, coord, [a, c])
    groups = [(j,) for j in range(NJ)] if joint else [tuple(range(NJ))]
    for g in groups:
        for ax in range(2):
            x = P[:, list(g), ax].reshape(-1)
            y = gt[:, list(g), ax].reshape(-1)
            m = vis[:, list(g)].reshape(-1) > 0
            x, y = x[m], y[m]
            mu, sd = x.mean(), x.std() + 1e-8
            xs = (x - mu) / sd
            X = np.stack([xs, np.ones_like(xs)], 1)
            A = X.T @ X + lam * np.eye(2)
            w = np.linalg.solve(A, X.T @ y)
            a = w[0] / sd
            c = w[1] - w[0] * mu / sd
            for j in g:
                W[j, ax] = [a, c]
    return W


def apply_affine(P, W):
    return P * W[None, :, :, 0] + W[None, :, :, 1]


def boot_gain(sub, e_af, e_bs, n=2000, seed=0):
    """按受试者自助，返回 Δ% 的均值与 95% 区间。"""
    rng = np.random.default_rng(seed)
    us = np.unique(sub)
    out = []
    for _ in range(n):
        pick = rng.choice(us, len(us), replace=True)
        idx = np.concatenate([np.where(sub == u)[0] for u in pick])
        a, b = np.nanmean(e_af[idx]), np.nanmean(e_bs[idx])
        out.append((a / b - 1) * 100)
    out = np.array(out)
    return float(out.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def load_inner(prefix, nk=4):
    """合并内层 OOF：返回 dict[budget] = (idx, pred) 覆盖全部外层训练帧"""
    out = {}
    for b in BUD:
        idxs, prs = [], []
        for i in range(nk):
            f = os.path.join(DEST, "JAPI_pred_%s%d.npz" % (prefix, i))
            if not os.path.exists(f):
                return None
            z = np.load(f)
            idxs.append(z["te"])
            prs.append(z["p" + b.replace(".", "")])
        out[b] = (np.concatenate(idxs), np.concatenate(prs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", default="jc_f0s0")
    ap.add_argument("--inner-prefix", default="in_f0_", dest="ip")
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()
    ds = L.Data()
    tr, te = ds.folds(5, 0)[args.fold]
    gt_t, vis_t = ds.J[te], ds.V[te] > 0
    sub_t = ds.sid[te]
    oof = load_inner(args.ip)
    if oof is None:
        print("内层 OOF 未就绪：%s*" % args.ip)
        return
    z = np.load(os.path.join(DEST, "JAPI_pred_%s.npz" % args.outer))
    assert np.array_equal(z["te"], te), "外层帧序不一致"
    res = {"outer": args.outer, "protocol": "adapter 只用外层训练集 OOF 拟合", "budget": {}}
    for b in BUD:
        key = "p" + b.replace(".", "")
        Pte = z[key]
        oi, op = oof[b]
        gt_o, vis_o = ds.J[oi], ds.V[oi] > 0
        e0 = metric(Pte, gt_t, vis_t)
        row = {"err_raw": e0, "n_oof": int(len(oi)), "n_test": int(len(te))}
        # P-A 严格嵌套
        for jt, nm in ((True, "joint"), (False, "global")):
            W = fit_affine(op, gt_o, vis_o, joint=jt)
            Pa = apply_affine(Pte, W)
            e1 = metric(Pa, gt_t, vis_t)
            eaf = np.nanmean(joint_err(Pa, gt_t, vis_t), 1)
            ebs = np.nanmean(joint_err(Pte, gt_t, vis_t), 1)
            m, lo, hi = boot_gain(sub_t, eaf, ebs)
            row["strict_" + nm] = {"err": e1, "gain_pct": (e1 / e0 - 1) * 100,
                                   "boot_mean": m, "boot_ci": [lo, hi],
                                   "n_subject_benefit": int(sum(
                                       np.nanmean(joint_err(Pa, gt_t, vis_t)[sub_t == u], 0).mean() <
                                       np.nanmean(joint_err(Pte, gt_t, vis_t)[sub_t == u], 0).mean()
                                       for u in np.unique(sub_t)))}
        # P-B 测试折留一受试者（R60 口径，仅作对照）
        esum, cnt, gs = 0.0, 0, []
        for u in np.unique(sub_t):
            ho = sub_t == u
            if ho.sum() < 20 or (~ho).sum() < 200:
                continue
            W = fit_affine(Pte[~ho], gt_t[~ho], vis_t[~ho], joint=True)
            e_af = metric(apply_affine(Pte[ho], W), gt_t[ho], vis_t[ho])
            e_bs = metric(Pte[ho], gt_t[ho], vis_t[ho])
            esum += e_af * ho.sum()
            cnt += ho.sum()
            gs.append((e_af / e_bs - 1) * 100)
        row["loso_test_protocol"] = {"err": esum / cnt, "gain_pct": (esum / cnt / e0 - 1) * 100,
                                     "median_subject_gain": float(np.median(gs)),
                                     "n_subject": len(gs)}
        res["budget"][b] = row
        print("[%s] b=%s raw %.5f | strict-joint %.5f (%+.2f%% [%+.2f,%+.2f])  strict-global %+.2f%%"
              "  | loso-test %+.2f%%"
              % (args.outer, b, e0, row["strict_joint"]["err"],
                 row["strict_joint"]["gain_pct"], row["strict_joint"]["boot_ci"][0],
                 row["strict_joint"]["boot_ci"][1], row["strict_global"]["gain_pct"],
                 row["loso_test_protocol"]["gain_pct"]), flush=True)
    with open(os.path.join(DEST, "NESTED_%s.json" % args.outer), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved NESTED_%s.json" % args.outer)


if __name__ == "__main__":
    main()

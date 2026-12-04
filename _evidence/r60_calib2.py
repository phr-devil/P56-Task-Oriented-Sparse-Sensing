# -*- coding: utf-8 -*-
"""R60 · 后验决策的监督校准：逐关节仿射（含加性偏差项）

GATED 已给出：全局 α 只在 5% 有用；按 spread 分箱无增益（再次否证"后验分散度可作门控"）；
**逐关节 α 在四个预算上都优于全局**。说明模型的失准是**逐关节系统性**的，不是逐帧的。

本脚本把校准从「逐关节尺度」扩到「逐关节尺度 + 加性偏差」：
    pred_j = prior_j + a_j (m_j - prior_j) + c_j
并回答三个可证伪的问题：
  Q1 加性偏差项是否带来额外增益（相对只有 a_j）？
  Q2 校准参数在两半折上是否一致（一致性 = 系统性偏差，不是过拟合）？
  Q3 在一个预算上拟合的校准，能否迁移到另一个预算（偏差是否与读出率无关）？

协议：折 0 测试集按帧奇偶二分，双向交叉；校准只用拟合半折的标签，评估在另一半。

产物：r60_out/CALIB2.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r56_lib as L  # noqa: E402
from r55_data import R, C, NJ, joint_err  # noqa: E402

DIAG = float(np.hypot(R, C))
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r60_out")
BUDGETS = [0.05, 0.14, 0.28, 0.50]
NAMES = ["ankL", "knL", "hipL", "hipR", "knR", "ankR",
         "wrL", "elL", "shL", "shR", "elR", "wrR", "neck", "head"]


def metric(pred, gt, vis):
    return float(np.mean(np.nanmean(joint_err(pred, gt, vis), axis=1)))


def prior_of(ds, tr_idx):
    J, V = ds.J, ds.V
    seen, uniq = set(), []
    for i in tr_idx:
        k = (int(ds.sid[i]), int(ds.frm[i]))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(i)
    uniq = np.array(uniq)
    p = np.zeros((NJ, 2), np.float32)
    for j in range(NJ):
        ok = V[uniq, j] > 0
        p[j] = J[uniq][ok, j].mean(0) if ok.any() else J[uniq][:, j].mean(0)
    return p


def fit_affine(m, gt, vis, prior, fit_mask, per="joint2d", grid=None):
    """在 fit_mask 上拟合 (a, c)，返回可作用于任意 (n,14,2) 的函数参数。"""
    a = np.ones((NJ, 2), np.float32)
    c = np.zeros((NJ, 2), np.float32)
    for j in range(NJ):
        for ax in range(2):
            v = vis[fit_mask, j]
            if v.sum() < 50:
                continue
            x = m[fit_mask, j, ax] - prior[j, ax]
            y = gt[fit_mask, j, ax] - prior[j, ax]
            x, y = x[v], y[v]
            if per == "joint2d":
                # 最小二乘 y = a x + c
                A = np.stack([x, np.ones_like(x)], 1)
                sol, *_ = np.linalg.lstsq(A, y, rcond=None)
                a[j, ax], c[j, ax] = sol
            elif per == "joint_scale":
                a[j, ax] = float((x * y).sum() / max((x * x).sum(), 1e-9))
            else:
                a[j, ax], c[j, ax] = 1.0, 0.0
    return a, c


def apply_affine(m, prior, a, c):
    return prior[None] + a[None] * (m - prior[None]) + c[None]


def main():
    ds = L.Data()
    J, V = ds.J, ds.V
    tr_idx, _ = ds.folds(5, 0)[0]
    prior = prior_of(ds, tr_idx)
    res = {"budget": {}, "protocol": "fold0 test 奇偶二分，双向交叉，校准只用拟合半折标签"}

    data = {}
    for b in BUDGETS:
        z = np.load(os.path.join(HERE, "r59_out", "KCURVE_f0_b%g.npz" % b), allow_pickle=True)
        PA = z["PA"].astype(np.float32)
        te = z["te"]
        gt, vis = J[te], (V[te] > 0)
        m = PA.mean(0)
        data[b] = (te, m, gt, vis)
        n = len(te)
        res["budget"]["%.2f" % b] = {"err_identity": metric(m, gt, vis),
                                     "err_null": metric(np.broadcast_to(
                                         prior, (n, NJ, 2)).copy(), gt, vis)}
        print("=== b=%.2f identity %.5f null %.5f"
              % (b, res["budget"]["%.2f" % b]["err_identity"],
                 res["budget"]["%.2f" % b]["err_null"]), flush=True)

        for per in ("joint_scale", "joint2d"):
            errs, params = [], []
            for flip in (0, 1):
                hf = (np.arange(n) % 2 == flip)
                ho = ~hf
                a, c = fit_affine(m, gt, vis, prior, hf, per)
                pred = apply_affine(m, prior, a, c)
                errs.append(metric(pred[ho], gt[ho], vis[ho]))
                params.append((a.copy(), c.copy()))
            base = metric(m, gt, vis)
            res["budget"]["%.2f" % b][per] = {
                "err_bidir": float(np.mean(errs)),
                "gain_pct": float((np.mean(errs) / base - 1) * 100),
                "a_half0": params[0][0].tolist(), "c_half0": params[0][1].tolist(),
                "a_half1": params[1][0].tolist(), "c_half1": params[1][1].tolist(),
                "a_agree_r": float(np.corrcoef(params[0][0].ravel(),
                                               params[1][0].ravel())[0, 1]),
                "c_agree_r": float(np.corrcoef(params[0][1].ravel(),
                                               params[1][1].ravel())[0, 1]),
            }
            print("    %-12s %.5f  %+.2f%%   a 两半一致 r=%.3f  c 一致 r=%.3f"
                  % (per, np.mean(errs), (np.mean(errs) / base - 1) * 100,
                     res["budget"]["%.2f" % b][per]["a_agree_r"],
                     res["budget"]["%.2f" % b][per]["c_agree_r"]), flush=True)

    # ---- Q3：跨预算迁移（在 b1 上拟合，施加到 b2）----
    print("\n跨预算迁移（joint2d 校准，拟合于行预算 / 施加于列预算）:")
    trans = {}
    n = len(data[BUDGETS[0]][0])
    hf = (np.arange(n) % 2 == 0)
    ho = ~hf
    for b1 in BUDGETS:
        te1, m1, gt1, vis1 = data[b1]
        a, c = fit_affine(m1, gt1, vis1, prior, hf, "joint2d")
        row = {}
        for b2 in BUDGETS:
            te2, m2, gt2, vis2 = data[b2]
            assert np.array_equal(te1, te2)
            base = metric(m2[ho], gt2[ho], vis2[ho])
            pr = apply_affine(m2, prior, a, c)[ho]
            row["%.2f" % b2] = float((metric(pr, gt2[ho], vis2[ho]) / base - 1) * 100)
        trans["from_%.2f" % b1] = row
        print("  fit b=%.2f -> " % b1 +
              "  ".join("b%s %+.2f%%" % (k, v) for k, v in row.items()))
    res["transfer_gain_pct"] = trans

    os.makedirs(DEST, exist_ok=True)
    json.dump(res, open(os.path.join(DEST, "CALIB2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    # 打印 50% 的逐关节 a（可读）
    d = res["budget"]["0.50"]["joint2d"]
    a = np.array(d["a_half0"]).mean(1)
    print("\n50%% 逐关节尺度 a（x/y 平均）与零信息误差:")
    for j in range(NJ):
        print("  %-5s a=%.3f" % (NAMES[j], a[j]))
    print("\nsaved r60_out/CALIB2.json")


if __name__ == "__main__":
    main()

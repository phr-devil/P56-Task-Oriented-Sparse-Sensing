# -*- coding: utf-8 -*-
"""R62-C | 推理期收缩算子：用理论预测的 lambda 做后验收缩，留一折外拟合

理论（T1）：对每个关节、每个预算，向先验收缩的最优系数为
    lambda* = s^2 / (s^2 + sigma^2)          （无偏情形）
    lambda* = s^2 / (s^2 + sigma^2 + b^2)    （含偏置情形）
其中 s^2 是"先验到真值"的方差（即该预算下信息能提供多少），sigma^2 是估计噪声。

本脚本不重训模型，只做**推理期**检验：把 y' = prior + lambda*(y - prior) 的
lambda 当自由参数，在**其余折**上拟合、在**留出折**上评估（严格折外）。
若收缩真的有效，折外误差应下降；若无下降，说明理论的最优性在当前模型上不成立/已被吸收。

同时报告拟合出的 lambda(k) 与 T1 预测的 lambda*(k) 的一致性。
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r56_lib as L  # noqa: E402
import r63_japi3 as J3  # noqa: E402
from r55_data import NJ, joint_err  # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KS = [1, 2, 4, 10, 20, 36, 72]


def pk(z, k):
    for key in ("pk%d" % k, "p%d" % k, "k%d" % k):
        if key in z.files:
            return z[key].astype(np.float64)
    return None


def err_of(P, gt, vis):
    return np.nanmean(joint_err(P, gt, vis))


def fit_lambda(P, gt, prior, vis, grid):
    """逐关节网格搜索 lambda（最小化平均欧氏误差），返回 (NJ,) 数组。"""
    lam = np.ones(NJ)
    base = prior[None] - gt                      # (n,NJ,2)
    dev = P - prior[None]
    for j in range(NJ):
        m = vis[:, j] > 0
        if m.sum() < 20:
            continue
        b = base[m, j]
        d = dev[m, j]
        best = (1e18, 1.0)
        for x in grid:
            e = np.linalg.norm(b + x * d, axis=-1).mean()
            if e < best[0]:
                best = (e, x)
        lam[j] = best[1]
    return lam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="pred_m_f*s0.npz")
    ap.add_argument("--out", default="POSTSHRINK.json")
    ap.add_argument("--lo", type=float, default=0.0)
    ap.add_argument("--hi", type=float, default=2.0)
    ap.add_argument("--n", type=int, default=41)
    a = ap.parse_args()
    ds = L.Data()
    grid = np.linspace(a.lo, a.hi, a.n)
    files = sorted(glob.glob(os.path.join(DEST, a.pattern)))
    if not files:
        print("no files", a.pattern)
        return
    data = {}
    for f in files:
        z = np.load(f)
        tag = os.path.basename(f)[5:-4]
        data[tag] = {"te": z["te"], "prior": z["prior"].astype(np.float64) * J3.DIAG,
                     "z": z}
    tags = sorted(data.keys())
    print("folds:", tags)

    res = {"pattern": a.pattern, "folds": tags, "budget": {}}
    for k in KS:
        e_raw_all, e_shr_all = [], []
        lams = []
        ok = True
        for i, tg in enumerate(tags):
            d = data[tg]
            P = pk(d["z"], k)
            if P is None:
                ok = False
                break
            te = d["te"]
            gt, vis = ds.J[te], ds.V[te]
            tr_tags = [t for t in tags if t != tg]
            # 折外拟合 lambda：用其余折的帧
            Ps = np.concatenate([pk(data[t]["z"], k) for t in tr_tags])
            gs = np.concatenate([ds.J[data[t]["te"]] for t in tr_tags])
            vs = np.concatenate([ds.V[data[t]["te"]] for t in tr_tags])
            pr = d["prior"]
            lam = fit_lambda(Ps, gs, pr, vs, grid)
            y = pr[None] + lam[None, :, None] * (P - pr[None])
            e_raw_all.append(err_of(P, gt, vis))
            e_shr_all.append(err_of(y, gt, vis))
            lams.append(lam)
        if not ok:
            continue
        er, es = float(np.mean(e_raw_all)), float(np.mean(e_shr_all))
        L_ = np.mean(np.array(lams), 0)
        res["budget"]["k%d" % k] = {
            "err_raw": er, "err_shrink": es, "delta_pct": (es / er - 1) * 100,
            "per_fold_raw": e_raw_all, "per_fold_shrink": e_shr_all,
            "lambda_mean": float(L_.mean()), "lambda_per_joint": [float(x) for x in L_],
            "frac_lambda_lt_1": float(np.mean(L_ < 1.0)),
            "frac_lambda_lt_0.5": float(np.mean(L_ < 0.5))}
        # 逐关节的误差变化
        res["budget"]["k%d" % k]["lambda_by_joint"] = {J3.JN[j]: float(L_[j]) for j in range(NJ)}
        print("  k=%-3d raw %.5f -> shrink %.5f  (%+.2f%%)  mean_lam %.3f  lam<0.5 占 %.2f"
              % (k, er, es, (es / er - 1) * 100, L_.mean(), np.mean(L_ < 0.5)), flush=True)

    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()

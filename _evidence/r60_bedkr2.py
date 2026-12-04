# -*- coding: utf-8 -*-
"""R60-C3 | BedPress 核回归的嵌套超参选择（消除选择偏差）

R60-C2 的 157.72 mm 是在 90 个 (pca_dim, gamma, alpha) 组合里对**测试折**
挑最优得到的，属选择偏差，不能作为结论。本脚本把全部三个超参放进**训练折内部**
的 3 折交叉验证里选，再在留出受试者上评估一次。这是可报告的数字。

同时报告 R60-C2 的"oracle-grid"值作为上界参照，两者差值就是选择偏差的量级。
输出 _evidence/r60_out/BED_KRN.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r60_core as K  # noqa: E402
import r60_bedkr as B  # noqa: E402


def pca_fit(X, k):
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, Vt[:k].T


def inner_select(X, Y, pca_dims, gammas, alphas, nf=3):
    """训练集内部 K 折选 (pca_dim, gamma, alpha)。"""
    idx = np.arange(len(X))
    best = (1e18, None)
    for kd in pca_dims:
        # 内层折内再拟合 PCA，避免用全部训练集的测试信息（更严格）
        for g in gammas:
            for al in alphas:
                e = []
                for f in range(nf):
                    ho = idx % nf == f
                    if ho.sum() < 5 or (~ho).sum() < 15:
                        continue
                    mu, V = pca_fit(X[~ho], kd)
                    A, Bq = (X[~ho] - mu) @ V, (X[ho] - mu) @ V
                    sc = float((A ** 2).sum(1).mean()) + 1e-9
                    m = B.krr_fit(B.rbf(A, A, g, sc), Y[~ho], al)
                    pr = B.krr_pred(B.rbf(Bq, A, g, sc), m)
                    e.append(np.linalg.norm(pr - Y[ho], axis=-1).mean())
                if e and np.mean(e) < best[0]:
                    best = (float(np.mean(e)), (kd, g, al))
    return best[1]


def main():
    X, Y, Jabs, sid, n = B.load()
    pca_dims = [30, 60, 120]
    gammas = [0.5, 1.0, 2.0]
    alphas = [0.01, 0.1, 1.0]
    vals, chosen = [], []
    for h in np.unique(sid):
        te = np.where(sid == h)[0]
        tr = np.where(sid != h)[0]
        kd, g, al = inner_select(X[tr], Y[tr], pca_dims, gammas, alphas)
        mu, V = pca_fit(X[tr], kd)
        A, Bq = (X[tr] - mu) @ V, (X[te] - mu) @ V
        sc = float((A ** 2).sum(1).mean()) + 1e-9
        m = B.krr_fit(B.rbf(A, A, g, sc), Y[tr], al)
        pr = B.krr_pred(B.rbf(Bq, A, g, sc), m)
        e = B.mpjpe(pr, Y[te])
        vals.append(e)
        chosen.append({"hold": int(h), "mpjpe": round(e, 2),
                       "pca": kd, "gamma": g, "alpha": al})
        print("  hold %2d  k=%3d g=%.1f a=%.2f  MPJPE %7.2f" % (h, kd, g, al, e),
              flush=True)
    mean = float(np.mean(vals))
    res = {"n": int(n), "nested_mpjpe": round(mean, 2),
           "sd": round(float(np.std(vals)), 2), "per_fold": chosen,
           "linear_ridge_ref": 174.15,
           "delta_vs_linear_pct": round((mean / 174.15 - 1) * 100, 1),
           "oracle_grid_ref": 157.72,
           "selection_bias_pct": round((mean / 157.72 - 1) * 100, 1),
           "search_space": {"pca_dims": pca_dims, "gammas": gammas,
                            "alphas": alphas, "inner_folds": 3}}
    K.atomic_json(res, os.path.join(HERE, "r60_out", "BED_KRN.json"))
    print("NESTED MPJPE %.2f +- %.2f mm  (%+.1f%% vs linear 174.15, 选择偏差 %+.1f%%)"
          % (mean, np.std(vals), (mean / 174.15 - 1) * 100,
             (mean / 157.72 - 1) * 100))


if __name__ == "__main__":
    main()

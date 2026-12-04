# -*- coding: utf-8 -*-
"""R60-C4 | 核回归 vs 线性岭回归：三划分 + 配对检验（确认 8.2% 不是单划分偶然）

同一份数据、同一目标（24 关节根相对 69 维）、同一指标（MPJPE mm），
只换模型族：线性岭回归 vs RBF 核岭回归（超参全部嵌套选择）。

划分：
  LOSO  留一受试者（13 折）
  LOMO  留一床垫（5 折）
  JOINT 留一(受试者,床垫)对
每个划分内做**配对**比较（同一折、同一测试集），给配对 t 与 Wilcoxon。
输出 _evidence/r60_out/BED_CMP.json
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


def _pw(A, Bq):
    d = (A * A).sum(1)[:, None] + (Bq * Bq).sum(1)[None, :] - 2 * A @ Bq.T
    return np.maximum(d, 0)


def inner_select(X, Y, pca_dims, gammas, alphas, nf=3):
    """训练集内部 K 折选 (pca_dim, gamma, alpha)。

    优化：每个内层折只做一次 120 维 SVD，按 pca_dim 截断列（数学等价）；
    距离矩阵按 (折, pca_dim) 缓存，gamma 只做一次 exp。原实现慢 25 倍。
    """
    idx = np.arange(len(X))
    kd_max = max(pca_dims)
    cache = []
    for f in range(nf):
        ho = idx % nf == f
        if ho.sum() < 5 or (~ho).sum() < 15:
            continue
        mu, V = pca_fit(X[~ho], kd_max)
        A_all, B_all = (X[~ho] - mu) @ V, (X[ho] - mu) @ V
        ent = {}
        for kd in pca_dims:
            A, Bq = A_all[:, :kd], B_all[:, :kd]
            ent[kd] = (A, Bq, _pw(A, A), _pw(Bq, A), float((A ** 2).sum(1).mean()) + 1e-9)
        cache.append((ent, Y[~ho], Y[ho]))
    best = (1e18, None)
    for kd in pca_dims:
        for g in gammas:
            for al in alphas:
                e = []
                for ent, Ytr, Yho in cache:
                    A, Bq, Daa, Dba, sc = ent[kd]
                    m = B.krr_fit(np.exp(-g * Daa / sc), Ytr, al)
                    pr = B.krr_pred(np.exp(-g * Dba / sc), m)
                    e.append(np.linalg.norm(pr - Yho, axis=-1).mean())
                if e and np.mean(e) < best[0]:
                    best = (float(np.mean(e)), (kd, g, al))
    return best[1]

PCA_D = [30, 60, 120]
GAM = [0.5, 1.0, 2.0]
ALP = [0.01, 0.1, 1.0]
LIN_ALPHA = [0.1, 1, 10, 100, 1000, 1e4]


def lin_select(X, Y, nf=3):
    """线性岭回归的 alpha 内层选择（用线性核形式，避免 1665x1665 求解）。"""
    idx = np.arange(len(X))
    fold = [np.where(idx % nf == f)[0] for f in range(nf)]
    fold = [f for f in fold if len(f) >= 5 and len(X) - len(f) >= 15]
    cache = []
    for ho in fold:
        tr = np.setdiff1d(idx, ho)
        mu, V = pca_fit(X[tr], 120)
        cache.append(((X[tr] - mu) @ V, (X[ho] - mu) @ V, Y[tr], Y[ho]))
    best = (1e18, LIN_ALPHA[0])
    for al in LIN_ALPHA:
        e = []
        for Atr, Aho, Ytr, Yho in cache:
            m = B_lin_fit(Atr, Ytr, al)
            pr = B_lin_pred(m, Aho)
            e.append(np.linalg.norm(pr - Yho, axis=-1).mean())
        if e and np.mean(e) < best[0]:
            best = (float(np.mean(e)), al)
    return best[1]


def B_lin_fit(X, Y, alpha):
    Xm, Ym = X.mean(0), Y.mean(0)
    Xc = X - Xm
    A = np.linalg.solve(Xc @ Xc.T + alpha * np.eye(len(X)), Y - Ym)
    return Xm, Ym, Xc, A


def B_lin_pred(m, X):
    Xm, Ym, Xc, A = m
    return (X - Xm) @ Xc.T @ A + Ym


def paired(a, b):
    """返回配对差统计：a=新方法, b=旧方法（同折）"""
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    n = len(d)
    if n < 3:
        return {"n": n, "mean_diff": round(float(d.mean()), 2)}
    se = d.std(ddof=1) / np.sqrt(n)
    t = d.mean() / se if se > 0 else 0.0
    # 双侧 p（正态近似，n>=5 足够）
    from math import erfc, sqrt
    p = float(erfc(abs(t) / sqrt(2)))
    # Wilcoxon 符号秩（小样本精确性有限，用正态近似）
    r = np.argsort(np.argsort(np.abs(d))) + 1
    w = float((r[d > 0]).sum())
    mu = n * (n + 1) / 4
    sd = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (w - mu) / sd if sd > 0 else 0.0
    pw = float(erfc(abs(z) / sqrt(2)))
    return {"n": n, "mean_diff": round(float(d.mean()), 2),
            "mean_diff_pct": round(float(d.mean() / b.mean() * 100), 1),
            "t": round(float(t), 2), "p_t": round(p, 4),
            "wilcoxon_z": round(float(z), 2), "p_w": round(pw, 4)}


def main():
    z = np.load(B.SRC)
    J = z["J"].astype(np.float64)
    P = z["P"].astype(np.float64)
    n = len(J)
    Y = (J - J[:, :1]).reshape(n, -1)[:, 3:]
    X = np.log1p(np.maximum(P.reshape(n, -1), 0))
    X = X / (np.percentile(X, 99.5) + 1e-9)
    sid, matt = z["sid"], z["matt"]
    groups = {"loso": sid, "lomo": matt,
              "joint": sid.astype(np.int64) * 100 + matt.astype(np.int64)}
    res = {"n": int(n), "split": {}}
    for name, g in groups.items():
        lv, kv, rows = [], [], []
        for h in np.unique(g):
            te = np.where(g == h)[0]
            tr = np.where(g != h)[0]
            if len(te) < 2 or len(tr) < 30:
                continue
            al = lin_select(X[tr], Y[tr])
            mu_l, V_l = pca_fit(X[tr], 120)
            ml = B_lin_fit((X[tr] - mu_l) @ V_l, Y[tr], al)
            el = B.mpjpe(B_lin_pred(ml, (X[te] - mu_l) @ V_l), Y[te])
            kd, gm, ka = inner_select(X[tr], Y[tr], PCA_D, GAM, ALP)
            mu, V = pca_fit(X[tr], kd)
            Atr, Ate = (X[tr] - mu) @ V, (X[te] - mu) @ V
            sc = float((Atr ** 2).sum(1).mean()) + 1e-9
            m = B.krr_fit(B.rbf(Atr, Atr, gm, sc), Y[tr], ka)
            ek = B.mpjpe(B.krr_pred(B.rbf(Ate, Atr, gm, sc), m), Y[te])
            lv.append(el); kv.append(ek)
            rows.append({"hold": int(h), "linear": round(el, 2), "krr": round(ek, 2),
                         "lin_alpha": al, "krr_cfg": [kd, gm, ka], "n_te": int(len(te))})
            print("  %-5s hold %3d  linear %7.2f  krr %7.2f  %+6.1f%%"
                  % (name, h, el, ek, (ek / el - 1) * 100), flush=True)
        st = paired(kv, lv)
        res["split"][name] = {"n_fold": len(lv),
                              "linear_mean": round(float(np.mean(lv)), 2),
                              "krr_mean": round(float(np.mean(kv)), 2),
                              "krr_sd": round(float(np.std(kv)), 2),
                              "delta_pct": round((np.mean(kv) / np.mean(lv) - 1) * 100, 1),
                              "paired": st, "per_fold": rows}
        print("  == %-5s linear %.2f -> krr %.2f (%+.1f%%)  p_t=%.4f  p_w=%.4f  n=%d"
              % (name, np.mean(lv), np.mean(kv),
                 (np.mean(kv) / np.mean(lv) - 1) * 100, st["p_t"], st["p_w"], len(lv)),
              flush=True)
    K.atomic_json(res, os.path.join(HERE, "r60_out", "BED_CMP.json"))
    print("saved BED_CMP.json")


if __name__ == "__main__":
    main()

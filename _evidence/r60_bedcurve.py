# -*- coding: utf-8 -*-
"""R60-C1 | BedPress 三维基准的两项诊断（纯 CPU，不占 GPU）

目的
----
C 节要求"以岭回归 174.2 mm 为强基线尝试实质超越"。超越的前提是知道瓶颈在哪，
所以在动手改模型之前先测两件事：

1. **学习曲线**：固定模型族（岭回归），训练集从 15% 加到 100%，测试 MPJPE 如何变。
   若曲线仍显著下行 ⇒ 数据量是瓶颈，此时"更大的模型"必然无效，
   只能靠**更强的先验/约束**（低维表示、骨长、支撑面）；
   若曲线早已平台 ⇒ 瓶颈是表征/模型族，换模型才有意义。

2. **低维运动学表示**：目标 69 维（23 关节×3）。在训练折内拟合 PCA，
   回归到前 k 个系数再反变换。这是"低维表示"的最直接实现，
   同时检验"姿态落在低维流形上"这一假设是否带来更低的泛化误差。

两项都不涉及测试折信息（PCA 与 alpha 都只在训练折内拟合）。
输出 _evidence/r60_out/BED_CURVE.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r60_core as K  # noqa: E402

ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "_DATA_STAGING", "R58", "bedpress_j3d.npz")
OUTD = os.path.join(HERE, "r60_out")
os.makedirs(OUTD, exist_ok=True)
ALPHAS = [0.1, 1, 10, 100, 1000, 1e4]


def ridge_fit(X, Y, alpha):
    Xm, Ym = X.mean(0), Y.mean(0)
    Xc = X - Xm
    A = np.linalg.solve(Xc @ Xc.T + alpha * np.eye(len(X)), Y - Ym)
    return Xm, Ym, Xc, A


def ridge_pred(m, X):
    Xm, Ym, Xc, A = m
    return (X - Xm) @ Xc.T @ A + Ym


def nested_alpha(X, Y, alphas=ALPHAS):
    idx = np.arange(len(X))
    best = (1e18, alphas[0])
    for al in alphas:
        e = []
        for f in range(3):
            ho = idx % 3 == f
            if ho.sum() < 5 or (~ho).sum() < 10:
                continue
            m = ridge_fit(X[~ho], Y[~ho], al)
            e.append(np.linalg.norm(ridge_pred(m, X[ho]) - Y[ho], axis=-1).mean())
        if e and np.mean(e) < best[0]:
            best = (float(np.mean(e)), al)
    return best[1]


def mpjpe(pr, gt):
    return float(np.linalg.norm(pr.reshape(-1, 23, 3) - gt.reshape(-1, 23, 3),
                                axis=-1).mean() * 1000)


def load():
    z = np.load(SRC)
    J = z["J"].astype(np.float64)
    P = z["P"].astype(np.float64)
    n = len(J)
    Y = (J - J[:, :1]).reshape(n, -1)[:, 3:]
    X = np.log1p(np.maximum(P.reshape(n, -1), 0))
    X = X / (np.percentile(X, 99.5) + 1e-9)
    X = np.concatenate([X, np.ones((n, 1))], 1)
    return X, Y, z["sid"], z["matt"], n


def main():
    X, Y, sid, matt, n = load()
    res = {"n": int(n), "curve": {}, "pca": {}, "meta": {}}

    # ---------- 1. 学习曲线（LOSO，训练集等比抽样，5 次重复）
    print("[curve] LOSO, subsample train", flush=True)
    fracs = [0.15, 0.30, 0.50, 0.75, 1.00]
    for frac in fracs:
        vals, ntr = [], []
        for rep in range(5 if frac < 1.0 else 1):
            rng = np.random.RandomState(100 + rep)
            for h in np.unique(sid):
                te = np.where(sid == h)[0]
                tr = np.where(sid != h)[0]
                if frac < 1.0:
                    m = max(20, int(round(frac * len(tr))))
                    tr = rng.choice(tr, m, replace=False)
                al = nested_alpha(X[tr], Y[tr])
                mm = ridge_fit(X[tr], Y[tr], al)
                vals.append(mpjpe(ridge_pred(mm, X[te]), Y[te]))
                ntr.append(len(tr))
        res["curve"]["%.2f" % frac] = {"mpjpe_mean": round(float(np.mean(vals)), 2),
                                       "sd": round(float(np.std(vals)), 2),
                                       "n_train": int(np.mean(ntr)),
                                       "reps": 5 if frac < 1.0 else 1}
        print("  frac %.2f  n_train %3d  MPJPE %7.2f +- %5.2f"
              % (frac, np.mean(ntr), np.mean(vals), np.std(vals)), flush=True)
    c = res["curve"]
    lo, hi = c["0.15"]["mpjpe_mean"], c["1.00"]["mpjpe_mean"]
    res["meta"]["curve_gain_full_vs_15pct"] = round((hi / lo - 1) * 100, 1)
    print("  15%% -> 100%% 训练量: %+.1f%%" % ((hi / lo - 1) * 100), flush=True)

    # ---------- 2. 低维运动学表示（训练折内 PCA）
    print("[pca] target PCA in-fold", flush=True)
    for kdim in [3, 5, 8, 12, 20, 40, 69]:
        vals = []
        for h in np.unique(sid):
            te = np.where(sid == h)[0]
            tr = np.where(sid != h)[0]
            mu = Y[tr].mean(0)
            U, S, Vt = np.linalg.svd(Y[tr] - mu, full_matrices=False)
            V = Vt[:kdim].T                       # (69, k)
            Ztr = (Y[tr] - mu) @ V
            al = nested_alpha(X[tr], Ztr)
            mm = ridge_fit(X[tr], Ztr, al)
            Zte = ridge_pred(mm, X[te])
            vals.append(mpjpe(Zte @ V.T + mu, Y[te]))
        res["pca"][str(kdim)] = {"mpjpe_mean": round(float(np.mean(vals)), 2),
                                 "sd": round(float(np.std(vals)), 2)}
        print("  k=%2d  MPJPE %7.2f +- %5.2f" % (kdim, np.mean(vals), np.std(vals)),
              flush=True)

    # ---------- 3. 训练集内外误差（检验实现/优化而非泛化）
    print("[fit] in-sample vs held-out", flush=True)
    h = np.unique(sid)[0]
    te = np.where(sid == h)[0]
    tr = np.where(sid != h)[0]
    al = nested_alpha(X[tr], Y[tr])
    mm = ridge_fit(X[tr], Y[tr], al)
    ins = mpjpe(ridge_pred(mm, X[tr]), Y[tr])
    out = mpjpe(ridge_pred(mm, X[te]), Y[te])
    res["meta"]["in_sample_mm"] = round(ins, 2)
    res["meta"]["held_out_mm"] = round(out, 2)
    print("  in-sample %.2f mm   held-out %.2f mm   ratio %.2f"
          % (ins, out, out / ins), flush=True)

    K.atomic_json(res, os.path.join(OUTD, "BED_CURVE.json"))
    print("saved BED_CURVE.json")


if __name__ == "__main__":
    main()

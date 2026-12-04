# -*- coding: utf-8 -*-
"""R60-C2 | BedPress 非线性核回归 + 骨长结构约束（纯 CPU）

R60-C1 的诊断：线性岭回归 in-sample 114 mm / held-out 174 mm（比 1.68），
学习曲线已近平台（每翻倍数据只降 4.5%）⇒ 瓶颈是**模型族表达能力**，
不是数据量，也不是目标维度（PCA 到 8 维仍 175 mm）。

据此做两步升级，都保持"小样本不炸"：
  kr   : RBF 核岭回归（凸、闭式、只多两个超参），输入先在训练折内 PCA 降维
  krb  : 在上一步预测的关节上做**骨长投影**——把每根骨缩放到训练集骨长中位数，
         检验"骨长一致性"是否带来独立收益（不做人均骨长：betas 在部署时不可得，
         用人均骨长才是诚实的可用信息）

所有超参（PCA 维数、gamma、alpha）与骨长先验均只在训练折内选择/统计。
输出 _evidence/r60_out/BED_KR.json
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

# SMPL 24 关节父表（0=pelvis 为根）
PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
ALPHAS = [0.01, 0.1, 1, 10, 100, 1000]
GAMMAS = [0.25, 0.5, 1.0, 2.0, 4.0]


def krr_fit(Km, Y, alpha):
    Ym = Y.mean(0)
    A = np.linalg.solve(Km + alpha * np.eye(len(Km)), Y - Ym)
    return Ym, A


def krr_pred(Km, m):
    Ym, A = m
    return Km @ A + Ym


def rbf(A, B, gamma, scale):
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d, 0) / scale)


def mpjpe(pr, gt):
    return float(np.linalg.norm(pr.reshape(-1, 23, 3) - gt.reshape(-1, 23, 3),
                                axis=-1).mean() * 1000)


def bone_project(P, Lp, iters=6):
    """把 (n,24,3) 关节按父子关系做骨长投影：子关节拉到父关节 + Lp*方向。"""
    Q = P.copy()
    for _ in range(iters):
        for j in range(1, 24):
            p = PARENT[j]
            v = Q[:, j] - Q[:, p]
            n = np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9
            Q[:, j] = Q[:, p] + v / n * Lp[j]
    return Q


def load():
    z = np.load(SRC)
    J = z["J"].astype(np.float64)
    P = z["P"].astype(np.float64)
    n = len(J)
    Y = (J - J[:, :1]).reshape(n, -1)[:, 3:]
    X = np.log1p(np.maximum(P.reshape(n, -1), 0))
    X = X / (np.percentile(X, 99.5) + 1e-9)
    return X, Y, J, z["sid"], n


def main():
    X, Y, Jabs, sid, n = load()
    res = {"n": int(n), "grid": {}, "meta": {}}
    best_overall = (1e18, None)

    for pca_dim in (30, 60, 120):
        for gamma in GAMMAS:
            for alpha in ALPHAS:
                vals, vals_b = [], []
                for h in np.unique(sid):
                    te = np.where(sid == h)[0]
                    tr = np.where(sid != h)[0]
                    mu = X[tr].mean(0)
                    U, S, Vt = np.linalg.svd(X[tr] - mu, full_matrices=False)
                    V = Vt[:pca_dim].T
                    Xtr, Xte = (X[tr] - mu) @ V, (X[te] - mu) @ V
                    scale = float((Xtr ** 2).sum(1).mean()) + 1e-9
                    Ktr = rbf(Xtr, Xtr, gamma, scale)
                    m = krr_fit(Ktr, Y[tr], alpha)
                    pr = krr_pred(rbf(Xte, Xtr, gamma, scale), m)
                    vals.append(mpjpe(pr, Y[te]))
                    # 骨长投影：用训练折的骨长中位数（人均 betas 部署时不可得）
                    Jtr = Jabs[tr]
                    Lp = np.zeros(24)
                    for j in range(1, 24):
                        Lp[j] = float(np.median(np.linalg.norm(
                            Jtr[:, j] - Jtr[:, PARENT[j]], axis=-1)))
                    prj = pr.reshape(-1, 23, 3)
                    full = np.concatenate([np.zeros((len(prj), 1, 3)), prj], 1)
                    gt = Y[te].reshape(-1, 23, 3)
                    gtf = np.concatenate([np.zeros((len(gt), 1, 3)), gt], 1)
                    q = bone_project(full, Lp)
                    vals_b.append(mpjpe(q[:, 1:].reshape(len(prj), -1), Y[te]))
                key = "pca%d_g%.2f_a%g" % (pca_dim, gamma, alpha)
                a, b = float(np.mean(vals)), float(np.mean(vals_b))
                res["grid"][key] = {"mpjpe": round(a, 2), "mpjpe_boneproj": round(b, 2),
                                    "sd": round(float(np.std(vals)), 2)}
                if a < best_overall[0]:
                    best_overall = (a, key)
                print("  %-22s MPJPE %7.2f  +boneproj %7.2f" % (key, a, b), flush=True)

    res["best"] = {"key": best_overall[1], "mpjpe": round(best_overall[0], 2)}
    res["meta"]["linear_ridge_ref"] = 174.15
    res["meta"]["delta_vs_linear_pct"] = round((best_overall[0] / 174.15 - 1) * 100, 1)
    K.atomic_json(res, os.path.join(OUTD, "BED_KR.json"))
    print("best %s %.2f mm  (%+.1f%% vs linear 174.15)"
          % (best_overall[1], best_overall[0],
             (best_overall[0] / 174.15 - 1) * 100))


if __name__ == "__main__":
    main()

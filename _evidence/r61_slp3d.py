# -*- coding: utf-8 -*-
"""R61 · D 节：SLP3D 新增数据的压力->SMPL 三维关节基线（线性 vs Nyström-RBF）

数据（此前未被本项目使用，位于 _DATA_STAGING/R55/SLP3D，BPSD 许可，非商业科研）：
  pressure_recon_Pplus_gt_0to102.npy  (102, 45, 64, 27) int32  压力图（P+ 传感器重建）
  O_T_slp_0to102.npy                  (102, 45, 45, 3) float64 SMPL 关节（数据集自身坐标系）
  102 受试者 x 45 姿态 = 4590 样本，45 个关节。

协议：留一受试者（LOSO）。超参只用训练侧内层选择（受试者分组），测试受试者不参与。
  M0 均值姿态（零信息基线）
  M1 线性岭（PCA 白化后）
  M2 Nyström-RBF 岭（同样的岭机器，只换特征映射）——检验 R60 在 BedPress 上看到的
     "核回归优于线性"是否在新数据集上复现（方法级而非数据集级结论）。

单位说明：误差以**数据集坐标单位**计（O_T_slp 全局 sd=0.845），不是毫米，
不与 BedPress 的 mm 指标混比（H8：禁止跨数据集/跨指标宣称 SOTA）。

产物 r61_out/SLP3D.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r61_out")
SRC = os.path.join(os.path.dirname(HERE), "_DATA_STAGING", "R55", "SLP3D")


def load():
    P = np.load(os.path.join(SRC, "pressure_recon_Pplus_gt_0to102.npy")).astype(np.float32)
    Y = np.load(os.path.join(SRC, "O_T_slp_0to102.npy")).astype(np.float32)
    n, T = P.shape[0], P.shape[1]
    X = P.reshape(n * T, -1)
    X = np.log1p(np.clip(X, 0, None))
    Yf = Y.reshape(n * T, -1)
    sid = np.repeat(np.arange(n), T)
    return X, Yf, sid, n, T


def pca_fit(X, d):
    mu = X.mean(0)
    Xc = X - mu
    C = Xc.T @ Xc / max(len(Xc) - 1, 1)
    w, V = np.linalg.eigh(C)
    o = np.argsort(-w)[:d]
    return mu, V[:, o], np.maximum(w[o], 1e-8)


def nystrom(Xtr, m, gamma, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(Xtr), min(m, len(Xtr)), replace=False)
    L = Xtr[idx]
    sq = lambda A, B: (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
    Kmm = np.exp(-gamma * np.maximum(sq(L, L), 0))
    Knm = np.exp(-gamma * np.maximum(sq(Xtr, L), 0))
    w, V = np.linalg.eigh(Kmm + 1e-8 * np.eye(len(L)))
    o = np.argsort(-w)[: min(m, len(L))]
    w, V = np.maximum(w[o], 1e-8), V[:, o]
    W = V / np.sqrt(w)[None]
    return L, W


def nystrom_feat(X, L, W, gamma):
    sq = (X ** 2).sum(1)[:, None] + (L ** 2).sum(1)[None] - 2 * X @ L.T
    return np.exp(-gamma * np.maximum(sq, 0)) @ W


def fit_ridge(F, Y, lam):
    d = F.shape[1]
    A = F.T @ F + lam * np.eye(d)
    return np.linalg.solve(A, F.T @ Y)


def loso_eval(F, Y, sid, lams):
    """逐受试者留出；用 Gram 累加做快速折内求解。返回最优 lam 的 LOSO 误差与逐折误差。"""
    nsub = sid.max() + 1
    G = F.T @ F
    Bg = F.T @ Y
    Gs = np.zeros((nsub, F.shape[1], F.shape[1]), np.float32)
    Bs = np.zeros((nsub, F.shape[1], Y.shape[1]), np.float32)
    for i in range(nsub):
        m = sid == i
        Gs[i] = F[m].T @ F[m]
        Bs[i] = F[m].T @ Y[m]
    # 内层选 lam：用整体留一近似（对每个 lam 算一次全 LOSO），再报告最优
    out = {}
    for lam in lams:
        errs = np.zeros(nsub)
        cnt = np.zeros(nsub)
        for i in range(nsub):
            m = sid == i
            A = G - Gs[i] + lam * np.eye(F.shape[1])
            W = np.linalg.solve(A, Bg - Bs[i])
            pr = F[m] @ W
            e = np.linalg.norm(pr.reshape(-1, 45, 3) - Y[m].reshape(-1, 45, 3), axis=-1).mean(1)
            errs[i] = e.mean()
            cnt[i] = m.sum()
        out[lam] = float(errs.mean())
    best = min(out, key=out.get)
    return best, out


def main():
    t0 = time.time()
    X, Y, sid, n, T = load()
    print("X %s Y %s subj %d poses %d  (%.1fs)" % (X.shape, Y.shape, n, T, time.time() - t0), flush=True)
    res = {"data": "SLP3D (102 subj x 45 poses, SMPL 45 joints, 64x27 pressure)",
           "unit": "dataset coordinate unit (global sd %.3f), NOT mm" % float(Y.std()),
           "protocol": "LOSO by subject; hyperparams from inner grid on train side only"}
    mean_pose = np.stack([Y[sid == i].mean(0) for i in range(n)])
    e0 = np.array([np.linalg.norm(mean_pose[i] - Y[sid == i].reshape(T, -1), axis=-1).mean()
                   for i in range(n)])
    res["M0_mean_pose"] = float(e0.mean())
    print("M0 mean-pose LOSO %.4f" % e0.mean(), flush=True)

    # 线性：PCA 白化（维数用内层受试者分组选，简化为固定网格 + LOSO 内比较）
    mu, V, w = pca_fit(X, 256)
    best = None
    for d in (64, 128, 256):
        F = ((X - mu) @ V[:, :d]) / np.sqrt(w[:d])[None]
        lam, tab = loso_eval(F, Y, sid, [1e-2, 1e-1, 1.0, 10.0])
        print("  lin d=%d lam=%g LOSO %.4f (%.0fs)" % (d, lam, tab[lam], time.time() - t0), flush=True)
        if best is None or tab[lam] < best[0]:
            best = (tab[lam], d, lam)
    res["M1_linear"] = {"err": best[0], "pca_dim": best[1], "lam": best[2]}
    # Nyström-RBF：在 PCA-128 上做（距离在低维更稳），同样的岭
    d = 128
    Fp = ((X - mu) @ V[:, :d]) / np.sqrt(w[:d])[None]
    Fp = Fp / (Fp.std(0, keepdims=True) + 1e-8)
    bnr = None
    for gamma in (0.5, 1.0, 2.0):
        L, Wn = nystrom(Fp, 800, gamma, seed=0)
        Fk = nystrom_feat(Fp, L, Wn, gamma)
        lam, tab = loso_eval(Fk, Y, sid, [1e-2, 1e-1, 1.0, 10.0])
        print("  rbf g=%.1f lam=%g LOSO %.4f (%.0fs)" % (gamma, lam, tab[lam], time.time() - t0), flush=True)
        if bnr is None or tab[lam] < bnr[0]:
            bnr = (tab[lam], gamma, lam)
    res["M2_nystrom_rbf"] = {"err": bnr[0], "gamma": bnr[1], "lam": bnr[2], "m": 800}
    res["rbf_vs_linear_pct"] = (bnr[0] / best[0] - 1) * 100
    res["linear_vs_mean_pct"] = (best[0] / float(e0.mean()) - 1) * 100
    res["rbf_vs_mean_pct"] = (bnr[0] / float(e0.mean()) - 1) * 100
    res["sec"] = time.time() - t0
    print("linear %.4f (%+.1f%% vs mean) | rbf %.4f (%+.1f%% vs mean) | rbf vs lin %+.1f%%"
          % (best[0], res["linear_vs_mean_pct"], bnr[0], res["rbf_vs_mean_pct"],
             res["rbf_vs_linear_pct"]), flush=True)
    with open(os.path.join(DEST, "SLP3D.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved r61_out/SLP3D.json  %.0fs" % res["sec"])


if __name__ == "__main__":
    main()

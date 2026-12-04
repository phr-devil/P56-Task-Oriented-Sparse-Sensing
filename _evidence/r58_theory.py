# -*- coding: utf-8 -*-
"""R58 | 可预测律：边缘化收益 = 解码器敏感度 × 后验协方差

命题（可检验）：
  设补全后验给出样本场 x_k，解码器 g（冻结教师 + 亚像素解码），部署估计 p_K = (1/K)Σ g(x_k)。
  若 g 在 x̄ 附近可线性化，则
        E‖p_K − y‖² = ‖g(x̄) − y‖² + (1/K)·tr(J Σ Jᵀ)
  其中 Σ 为补全后验协方差，J = ∂g/∂x。
  ⇒ 边缘化收益只由 **后验方差沿解码器敏感方向的分量** 决定，与场的 L1 保真度无关。

做法：
  1) K=24 个补全样本 → x̄、偏差的 PCA（取前 m 方向，λ_j 为方差）
  2) 沿每个主方向做中心差分求方向导数 D_j = ∂g/∂u_j（像素/单位）
  3) 预测量 tr_pred = Σ_j λ_j‖D_j‖²；实测量 tr_true = E_k‖g(x_k) − p̄‖²
  4) 用同一批样本按随机子集平均，量出 err²(K)，检验 err²(K) ≈ bias² + tr/K

输出 r56_out/THEORY_K.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
from r55_data import R, C, decode, joint_err  # noqa: E402
import r56_gen as G  # noqa: E402
from r58_pagg import load_gen  # noqa: E402

OUTD = L.OUTD
DIAG = float(np.hypot(R, C))


def dec(tea, fields, bs=256):
    """fields (n,R,C) numpy -> 关节像素坐标 (n,14,2)（分批，避免显存爆）"""
    out = []
    for i in range(0, len(fields), bs):
        f = torch.from_numpy(fields[i:i + bs, None].astype(np.float32)).cuda()
        tin = torch.cat([f, torch.ones_like(f)], 1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hm = tea(tin.float())
        out.append(decode(hm.float().cpu().numpy()))
    return np.concatenate(out, 0)


def run(fold=0, budget=0.28, nframe=96, K=24, m=8, eps_scale=1.0):
    ds = L.Data()
    xn, J, V = ds.xn, ds.J, ds.V
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te = ds.folds(5, 0)[fold]
    rng = np.random.RandomState(0)
    sub = rng.choice(te, min(nframe, len(te)), replace=False)
    net = load_gen(fold)
    tea = L.load_pose("plain_f%d_s0" % fold)
    k = L.kof(budget)
    sel = np.tile(SP.sel_center(k, SP.region_energy(ds.P[tr]).mean(0)), (len(sub), 1))
    keep = SP.mask_from_regions(sel)
    c = torch.from_numpy(G.cond_of(xn[sub], keep, x0)).cuda()
    chunks = []
    for i0 in range(0, n, 16):                      # 分批采样，避免 1536 个场同时驻留显存
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            chunks.append(G.sample(net, c[i0:i0 + 16], "flow", K, 8).float().cpu().numpy())
    smp = np.concatenate(chunks, 1)[:, :, 0]        # (K,n,R,C)
    n = len(sub)
    gt = J[sub]

    # ---- 线性化：PCA + 方向导数 ----
    xbar = smp.mean(0)
    X = smp.reshape(K, n, -1).transpose(1, 0, 2)                     # (n,K,dim)
    lam = np.zeros((n, m)); pred_tr = np.zeros(n); basis = np.zeros((n, m, X.shape[2]), np.float32)
    for i in range(n):
        Xi = X[i] - X[i].mean(0)
        U, S, Vt = np.linalg.svd(Xi, full_matrices=False)
        mm = min(m, len(S))
        lam[i, :mm] = (S[:mm] ** 2) / max(K - 1, 1)
        basis[i, :mm] = Vt[:mm]
    # 批量构造 ± 扰动场
    for j in range(m):
        sd = np.sqrt(np.maximum(lam[:, j], 1e-12)) * eps_scale
        u = basis[:, j].reshape(n, R, C)
        fp = xbar + sd[:, None, None] * u
        fm = xbar - sd[:, None, None] * u
        pp = dec(tea, fp); pm = dec(tea, fm)
        D = (pp - pm) / 2.0                                          # (n,14,2) 每单位 sd 的位移
        pred_tr += lam[:, j] * (D ** 2).sum(-1).mean(-1)              # 关节平均
    # ---- 实测量 ----
    flat = smp.reshape(K * n, R, C)
    pall = dec(tea, flat).reshape(K, n, 14, 2)
    pbar = pall.mean(0)
    true_tr = ((pall - pbar[None]) ** 2).sum(-1).mean(-1).mean(0)      # 关节平均的迹
    # ---- K 曲线 ----
    Ks = [1, 2, 3, 4, 6, 8, 12, 16, 24]
    Ks = [x for x in Ks if x <= K]
    perm_rng = np.random.RandomState(1)
    P = 8
    err = {}
    for Kx in Ks:
        acc = []
        for _ in range(P):
            idx = np.stack([perm_rng.permutation(K)[:Kx] for _ in range(n)])   # (n,Kx)
            p = np.take_along_axis(pall.transpose(1, 0, 2, 3), idx[:, :, None, None], 1).mean(1)
            e = joint_err(p, gt, V[sub])
            acc.append(np.nanmean(e) ** 2)
        err[Kx] = float(np.mean(acc))
    # bias² 用 K 平均的最优估计（K=24 的均值）近似
    bias2 = float(np.nanmean(joint_err(pbar, gt, V[sub])) ** 2)
    pred_curve = {str(kx): bias2 + true_tr / (kx * DIAG ** 2) for kx in Ks}
    out = {"fold": fold, "budget": budget, "n": n, "K": K, "m_dirs": m,
           "trace_true_px2": round(float(true_tr), 4),
           "trace_pred_px2": round(float(pred_tr.mean()), 4),
           "ratio_pred_over_true": round(float(pred_tr.mean() / max(true_tr, 1e-9)), 4),
           "lam_share_top1": round(float(lam[:, 0].sum() / lam.sum()), 3),
           "lam_share_top3": round(float(lam[:, :3].sum() / lam.sum()), 3),
           "err2_measured": {str(kx): round(v, 6) for kx, v in err.items()},
           "err2_predicted": {str(kx): round(v, 6) for kx, v in pred_curve.items()},
           "bias2": round(bias2, 6)}
    # 以"误差"（而非误差平方）比较：pred_err = sqrt(bias^2 + tr/K)
    pred_err = {str(kx): float(np.sqrt(max(pred_curve[str(kx)], 0.0))) for kx in Ks}
    meas_err = {str(kx): float(np.sqrt(max(err[kx], 0.0))) for kx in Ks}
    rel = [abs(meas_err[str(kx)] - pred_err[str(kx)]) / max(meas_err[str(kx)], 1e-9) for kx in Ks]
    out["err_measured"] = {k: round(v, 5) for k, v in meas_err.items()}
    out["err_predicted"] = {k: round(v, 5) for k, v in pred_err.items()}
    out["curve_rel_err_max"] = round(float(np.max(rel)), 4)
    out["curve_rel_err_mean"] = round(float(np.mean(rel)), 4)
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0")
    ap.add_argument("--budgets", default="0.05,0.28,0.50")
    ap.add_argument("--nframe", type=int, default=96)
    ap.add_argument("--K", type=int, default=24)
    a = ap.parse_args()
    res = {}
    for f in [int(x) for x in a.folds.split(",")]:
        for b in [float(x) for x in a.budgets.split(",")]:
            res["f%d_b%.2f" % (f, b)] = run(f, b, a.nframe, a.K)
    with open(os.path.join(OUTD, "THEORY_K.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print("saved THEORY_K.json")


if __name__ == "__main__":
    main()

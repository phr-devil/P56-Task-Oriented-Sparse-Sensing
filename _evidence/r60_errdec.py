# -*- coding: utf-8 -*-
"""R60 · 误差结构分解：把 err² 拆成「采样方差 / 方向性偏差 / 帧内禀难度」

用已落盘的 K=16 后验解码姿态（r59_out/KCURVE_f0_b*.npz），CPU 离线，无需 GPU。

四个问题：
  Q1 逐帧后验协方差的方向结构：误差落在高方差方向还是低方差方向？
     -> 若落在低方差方向，说明是偏差（采样救不了），与 1/K 律一致但更强（逐帧级）。
  Q2 后验均值向先验收缩能否降误差（α* = ?），且这是否在留出半折上成立？
  Q3 同一帧在不同预算下的难度是否相关（跨预算误差相关）？
     -> 高相关 = 帧内禀难度占主导（不可约成分的可观测证据）；
        低相关 = 预算特定，属于可优化。
  Q4 误差在 28 维姿态空间的分布：哪些关节/轴贡献最大，是否可由压力信息触及。

产物：r60_out/ERRDEC.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r56_lib as L  # noqa: E402
from r55_data import R, C, NJ, joint_err  # noqa: E402

DIAG = float(np.hypot(R, C))
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r60_out")
BUDGETS = [0.05, 0.14, 0.28, 0.50]
NAMES = ["ankL", "knL", "hipL", "hipR", "knR", "ankR",
         "wrL", "elL", "shL", "shR", "elR", "wrR", "neck", "head"]


def load(b):
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "r59_out", "KCURVE_f0_b%s.npz" % (("%g" % b)))
    z = np.load(f, allow_pickle=True)
    return z["PA"].astype(np.float32), z["te"]


def main():
    ds = L.Data()
    J, V = ds.J, ds.V
    out = {"budget": {}, "notes": []}

    # ---------- 逐预算：方向分解 + 收缩 ----------
    store = {}
    for b in BUDGETS:
        PA, te = load(b)                      # (16,n,14,2) 像素
        n = PA.shape[1]
        gt = J[te]                            # (n,14,2)
        vis = (V[te] > 0)                     # (n,14)
        m = PA.mean(0)                        # (n,14,2)
        dev = (PA - m[None]).reshape(PA.shape[0], n, 2 * NJ) / DIAG   # 归一化偏差
        # 逐帧样本协方差的对角（每维方差）
        vdim = (dev ** 2).mean(0)             # (n, 28) 每维后验方差
        tr_loc = vdim.sum(1) / NJ             # 每帧 tr(Σ)/NJ（与 err² 同尺度）
        err_f = np.nanmean(joint_err(m, gt, vis), axis=1)             # (n,)
        store[b] = dict(PA=PA, te=te, m=m, gt=gt, vis=vis, dev=dev,
                        vdim=vdim, err=err_f, tr=tr_loc)

        # --- Q1：池化后验协方差的特征方向 ---
        dflat = dev.reshape(-1, 2 * NJ)                              # (16n,28)
        S = (dflat.T @ dflat) / len(dflat)
        w, U = np.linalg.eigh(S)
        order = np.argsort(-w)
        w, U = w[order], U[:, order]
        # 误差向量（归一化）
        E = (m - gt).reshape(n, 2 * NJ) / DIAG
        E = np.where(np.repeat(vis, 2, axis=1), E, np.nan)
        E0 = np.nan_to_num(E)
        # 投影能量份额
        proj = E0 @ U                                        # (n,28)
        e2 = (E0 ** 2).sum(1)                                # (n,)
        share_var = w / w.sum()
        share_err = (proj ** 2).sum(0) / np.maximum((proj ** 2).sum(), 1e-12)
        # 累计
        cum = {}
        for r in (1, 2, 4, 8):
            cum[str(r)] = {"var": float(share_var[:r].sum()),
                           "err": float(share_err[:r].sum())}
        # 高方差方向(前4)与低方差方向(后16)的「每方向平均误差/方差」比
        hi = slice(0, 4)
        lo = slice(12, 28)
        ratio_hi = float(((proj[:, hi] ** 2).sum() / 4) / max(share_var[hi].sum(), 1e-12))
        ratio_lo = float(((proj[:, lo] ** 2).sum() / 16) / max(share_var[lo].sum(), 1e-12))

        # --- Q2：向先验收缩 ---
        # 先验 = 训练折平均姿态（与零信息基线一致）
        tr_idx, te_idx = ds.folds(5, 0)[0]
        seen, uniq = set(), []
        for i in tr_idx:
            k = (int(ds.sid[i]), int(ds.frm[i]))
            if k in seen:
                continue
            seen.add(k)
            uniq.append(i)
        uniq = np.array(uniq)
        prior = np.zeros((NJ, 2), np.float32)
        for j in range(NJ):
            ok = V[uniq, j] > 0
            prior[j] = J[uniq][ok, j].mean(0) if ok.any() else J[uniq][:, j].mean(0)
        err_null = float(np.nanmean(joint_err(
            np.broadcast_to(prior, (n, NJ, 2)).copy(), gt, vis)))
        # α* 闭式：min ||prior + α(m-prior) - y||²  （逐关节平均、逐帧加权）
        D = (m - prior).reshape(n, 2 * NJ) / DIAG
        T = (gt - prior).reshape(n, 2 * NJ) / DIAG
        M = np.repeat(vis, 2, axis=1)
        num = float((D * T * M).sum())
        den = float((D * D * M).sum())
        alpha = num / max(den, 1e-12)
        # 留出半折（按帧奇偶，1 参数，仅作诚实性检查）
        half = np.arange(n) % 2 == 0
        a0 = float((D[half] * T[half] * M[half]).sum() / max((D[half] ** 2 * M[half]).sum(), 1e-12))
        pred_h = prior[None] + a0 * (m - prior[None])
        err_a = float(np.nanmean(joint_err(pred_h[~half], gt[~half], vis[~half])))
        err_b = float(np.nanmean(joint_err(m[~half], gt[~half], vis[~half])))
        # 全量 alpha 在全体上的效果（乐观，仅参考）
        pred_a = prior[None] + alpha * (m - prior[None])
        err_af = float(np.nanmean(joint_err(pred_a, gt, vis)))

        # --- Q4：逐关节/逐轴 ---
        per_j = np.nanmean(joint_err(m, gt, vis), axis=0)             # (14,)
        per_j_null = np.nanmean(joint_err(
            np.broadcast_to(prior, (n, NJ, 2)).copy(), gt, vis), axis=0)
        bias_j = np.nanmean(np.where(vis[..., None], (m - gt) / DIAG, np.nan), axis=0)
        out["budget"]["%.2f" % b] = {
            "n": int(n),
            "err": float(np.nanmean(err_f)),
            "err_null": err_null,
            "tr_loc_mean": float(np.mean(tr_loc)),
            "var_share_of_err2": float(np.mean(tr_loc) / max(np.mean(err_f) ** 2, 1e-12)),
            "cum_share": cum,
            "err_density_hi4_over_lo16": ratio_hi / max(ratio_lo, 1e-12),
            "alpha_star": alpha,
            "alpha_half_heldout": a0,
            "err_alpha_heldout": err_a,
            "err_alpha_identity_heldout": err_b,
            "err_alpha_full_optimistic": err_af,
            "per_joint": per_j.tolist(),
            "per_joint_null": per_j_null.tolist(),
            "bias_joint_xy": bias_j.tolist(),
            "eig_top8_var": w[:8].tolist(),
        }
        print("b=%.2f err %.5f null %.5f  tr/err2 %.3f  alpha* %.3f (half %.3f)  "
              "heldout %.5f vs %.5f  hi/lo密度 %.2f"
              % (b, np.nanmean(err_f), err_null,
                 float(np.mean(tr_loc) / max(np.nanmean(err_f) ** 2, 1e-12)),
                 alpha, a0, err_a, err_b, ratio_hi / max(ratio_lo, 1e-12)), flush=True)

    # ---------- Q3：跨预算误差相关 ----------
    eg = np.stack([store[b]["err"] for b in BUDGETS], 1)              # (n,4)
    Cm = np.corrcoef(eg.T)
    out["cross_budget_err_corr"] = Cm.tolist()
    out["cross_budget_err_corr_budgets"] = BUDGETS
    # 与零信息的共享难度：用 50% 的误差排名前 10% 帧看其他预算
    q = np.quantile(eg[:, -1], 0.9)
    hard = eg[:, -1] >= q
    out["hard_frame_share"] = {"frac": float(hard.mean())}
    for i, b in enumerate(BUDGETS):
        out["hard_frame_share"]["%.2f" % b] = float(eg[hard, i].mean() / eg[~hard, i].mean())
    print("\n跨预算误差相关:\n", np.round(Cm, 3))
    print("50% 最难 10% 帧 在各预算下误差 / 其余帧误差:")
    for b in BUDGETS:
        print("   b=%.2f  %.3f" % (b, out["hard_frame_share"]["%.2f" % b]))

    os.makedirs(DEST, exist_ok=True)
    json.dump(out, open(os.path.join(DEST, "ERRDEC.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved r60_out/ERRDEC.json")


if __name__ == "__main__":
    main()

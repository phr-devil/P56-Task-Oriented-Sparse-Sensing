# -*- coding: utf-8 -*-
"""R60 · 1/K 律的正确系数：为什么 tr(Σ) 比拟合的 tr 大 1.5~2.2 倍

标量指标（逐关节平均距离）下，e_K = (1/NJ)Σ_j ||m_{K,j} - y_j||。
在 m 附近线性化，u_j = unit(μ_j - y_j) 为**系统偏差方向**，则

    e_K ≈ ē + (1/NJ) Σ_j u_jᵀ δ̄_j ,   δ̄ = (1/K)Σ_i δ_i

    E[e_K²] = A + β/K ,      β = uᵀ Σ u / NJ²

其中 u 是 28 维堆叠的偏差方向、Σ = Cov(δ) 是单样本后验协方差。
β 不是 tr(Σ)/NJ，而是**协方差在偏差方向上的投影**——两者相差多少，
取决于后验发散有多少是「与偏差正交的无用发散」。

R59 的 1/K 律在预测上是对的（0.91%），但它把系数解释成 tr(JΣJᵀ)，这一节检验该解释：
若 β ≈ R59 拟合的 tr，则协方差被投影掉的比例就是可量化的「无用发散」。

产物：r60_out/LAW_BETA.json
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


def main():
    ds = L.Data()
    J, V = ds.J, ds.V
    law = json.load(open(os.path.join(HERE, "r59_out", "THEORY_SUMMARY.json"),
                         encoding="utf-8"))
    out = {"budget": {}}
    print("%-5s %9s %9s %9s %8s %9s %9s %8s" %
          ("b", "tr(Σ)/NJ", "beta", "tr_fit", "beta/tr", "orth_frac", "R2_scale", "err16"))
    for b in BUDGETS:
        z = np.load(os.path.join(HERE, "r59_out", "KCURVE_f0_b%g.npz" % b), allow_pickle=True)
        PA = z["PA"].astype(np.float32)
        te = z["te"]
        K, n = PA.shape[0], PA.shape[1]
        gt, vis = J[te], (V[te] > 0)
        m = PA.mean(0)                                   # (n,14,2)
        # --- 逐帧：偏差方向 u 与后验协方差 ---
        bias_vec = (m - gt).reshape(n, 2 * NJ) / DIAG     # (n,28)
        bn = np.linalg.norm(bias_vec.reshape(n, NJ, 2), axis=-1)   # (n,14) 像素/DIAG
        u = np.zeros_like(bias_vec)
        ok = bn > 1e-6
        # 逐关节单位化（零偏差的关节方向未定义 -> 置 0）
        u3 = np.zeros((n, NJ, 2), np.float32)
        u3[ok] = bias_vec.reshape(n, NJ, 2)[ok] / bn[ok][:, None]
        u = u3.reshape(n, 2 * NJ)
        mask2 = np.repeat(vis, 2, axis=1).astype(np.float32)
        u = u * mask2
        dev = ((PA - m[None]).reshape(K, n, 2 * NJ)) / DIAG       # (K,n,28)
        # --- β = uᵀ Σ u / NJ²（逐帧） ---
        beta_f = np.zeros(n)
        tr_f = np.zeros(n)
        for i in range(n):
            dm = dev[:, i]
            dm = dm - dm.mean(0)                         # (K,28)
            Su = u[i] @ (dm.T @ dm) @ u[i] / (K - 1)     # uᵀΣu
            beta_f[i] = Su / (NJ ** 2)
            tr_f[i] = (dm.var(0, ddof=1) * mask2[i]).sum() / NJ
        beta = float(np.nanmean(beta_f))
        trc = float(np.nanmean(tr_f))
        tr_fit = float(law["budgets"]["%.2f" % b]["tr"])
        # --- 逐帧正确计算 E[e²] 曲线 ---
        # E[e²] 逐帧正确计算：K=1 对 16 个单样本取平均，K=16 用全均值
        e1 = np.stack([np.nanmean(joint_err(PA[i], gt, vis), axis=1) for i in range(K)])
        e2_1 = float(np.mean(e1 ** 2))
        e2_16 = float(np.mean(np.nanmean(joint_err(m, gt, vis), axis=1) ** 2))
        out["budget"]["%.2f" % b] = {
            "tr_over_NJ": trc, "beta": beta, "tr_fit_R59": tr_fit,
            "beta_over_tr": beta / max(trc, 1e-12),
            "orth_frac": 1.0 - beta / max(trc, 1e-12),
            "tr_fit_over_tr": tr_fit / max(trc, 1e-12),
            "err16": float(np.mean(np.nanmean(
                joint_err(m, gt, vis), axis=1))),
            "E_e2_K1": e2_1, "E_e2_K16": e2_16,
            "drop_obs": e2_1 - e2_16,
            "drop_pred_beta": beta * 15 / 16,
            "drop_pred_trace": trc * 15 / 16,
            "beta_per_frame_p50": float(np.percentile(beta_f, 50)),
        }
        print("%-5.2f %9.5f %9.5f %9.5f %8.3f %9.3f %9.3f %8.5f"
              % (b, trc, beta, tr_fit, beta / max(trc, 1e-12),
                 1 - beta / max(trc, 1e-12), tr_fit / max(trc, 1e-12),
                 out["budget"]["%.2f" % b]["err16"]), flush=True)
        print("      E[e²]: K1 %.6f -> K16 %.6f (drop %.6f) | β·15/16 %.6f | tr·15/16 %.6f"
              % (e2_1, e2_16, e2_1 - e2_16, beta * 15 / 16, trc * 15 / 16), flush=True)

    os.makedirs(DEST, exist_ok=True)
    json.dump(out, open(os.path.join(DEST, "LAW_BETA.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved r60_out/LAW_BETA.json")


if __name__ == "__main__":
    main()

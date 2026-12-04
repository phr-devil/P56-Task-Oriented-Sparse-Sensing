# -*- coding: utf-8 -*-
"""R60 · 后验样本相关性诊断：为什么「多采样」不降误差

1/K 律拟合出 tr=0.00675（5% 预算），但直接用 K=16 样本算协方差得 tr≈0.0112，差 1.7 倍。
两者只有在「样本独立」时才应相等。若样本对内相关 ρ>0：

    E||m_K - μ||² = tr·[1 + (K-1)ρ] / K

则 1/K 律拟合的「bias²」其实是 **true_bias² + tr·ρ**，拟合的 tr 是 **tr·(1-ρ)**。
也就是说 R59 报告的「偏差地板」里混进了一块「相关性导致的可消除方差」。

只用样本自身（不需要标签）就能解出 tr 与 ρ：
    A = ½·E||s_i - s_j||²      = tr(1-ρ)
    B = E||s_i - m_{-(i)}||²   = tr·[K + (K-2)ρ]/(K-1)
    q = B/A  ->  ρ = (q(K-1) - K) / (q(K-1) + K - 2),  tr = A/(1-ρ)

产物：r60_out/SAMPCORR.json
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


def solve_tr_rho(S, vis, K):
    """S (K,n,14,2) 归一化样本；vis (n,14) bool。返回 tr, rho, A, B（均按可见关节平均）。"""
    n = S.shape[1]
    m = S.mean(0)
    # A: 相邻两样本对的平均距离平方（取 i 与 i+1，循环，得到每帧一个）
    A_f = np.zeros(n)
    B_f = np.zeros(n)
    for i in range(K):
        j = (i + 1) % K
        d2 = ((S[i] - S[j]) ** 2).sum(-1)                  # (n,14) 关节平方距离
        A_f += (d2 * vis).sum(1) / np.maximum(vis.sum(1), 1)
        mo = (S.sum(0) - S[i]) / (K - 1)
        e2 = ((S[i] - mo) ** 2).sum(-1)
        B_f += (e2 * vis).sum(1) / np.maximum(vis.sum(1), 1)
    A_f /= K
    B_f /= K
    A = float(np.nanmean(A_f)) / 2.0
    B = float(np.nanmean(B_f))
    if A <= 1e-12:
        return None
    q = B / A
    den = q * (K - 1) + (K - 2)
    rho = (q * (K - 1) - K) / den if abs(den) > 1e-12 else 0.0
    rho = float(np.clip(rho, -1.0 / (K - 1) + 1e-6, 0.999))
    tr = A / (1 - rho)
    return tr, rho, A, B


def main():
    ds = L.Data()
    J, V = ds.J, ds.V
    out = {"budget": {}}
    print("%-6s %8s %8s %8s %9s %9s %9s %9s" %
          ("b", "tr_direct", "rho", "tr_true", "K_eff", "bias_fit", "bias_true", "err16"))
    for b in BUDGETS:
        z = np.load(os.path.join(HERE, "r59_out", "KCURVE_f0_b%g.npz" % b), allow_pickle=True)
        PA = z["PA"].astype(np.float32)
        te = z["te"]
        K = PA.shape[0]
        gt, vis = J[te], (V[te] > 0)
        S = PA / DIAG
        r = solve_tr_rho(S, vis, K)
        tr_true, rho, A, B = r
        # 直接协方差（独立假设下应等于 tr_true）
        dev = (PA - PA.mean(0)[None]).reshape(K, len(te), NJ, 2) / DIAG
        var_j = (dev ** 2).mean(0)
        tr_direct = float(np.nanmean((var_j.sum(-1) * vis).sum(1) /
                                     np.maximum(vis.sum(1), 1)) * K / (K - 1))
        err16 = float(np.mean(np.nanmean(joint_err(PA.mean(0), gt, vis), axis=1)))
        # 1/K 律拟合出的 bias²（R59）在该预算的值
        law = json.load(open(os.path.join(HERE, "r59_out", "THEORY_SUMMARY.json"),
                             encoding="utf-8"))
        bias_fit = float(law["budgets"]["%.2f" % b]["bias_rms"])
        tr_fit = float(law["budgets"]["%.2f" % b]["tr"])
        out.setdefault("law_fit", {})["%.2f" % b] = {"bias_rms": bias_fit, "tr": tr_fit}
        # bias²_fit = bias²_true + tr·ρ
        if bias_fit is not None:
            b2_true = bias_fit ** 2 - tr_true * rho
            bias_true = float(np.sqrt(max(b2_true, 1e-12)))
        else:
            b2_true = bias_true = None
        K_eff = 1.0 / rho if rho > 1e-6 else float(K)
        out["budget"]["%.2f" % b] = {
            "K": int(K), "n": int(len(te)),
            "tr_direct_iid_assumed": tr_direct, "tr_true": float(tr_true),
            "rho": rho, "A": A, "B": B,
            "K_eff": float(K_eff),
            "bias_fit_R59": bias_fit, "tr_fit_R59": tr_fit, "bias_true_implied": bias_true,
            "err16": err16,
            "pred_err16_from_tr_rho": float(np.sqrt(max(
                (bias_fit ** 2 - tr_true * rho) + tr_true * (1 + (K - 1) * rho) / K, 0))),
            "identity_check_tr_fit_eq_trtrue_1mrho": float(tr_true * (1 - rho)),
        }
        print("%-6.2f %8.5f %8.3f %8.5f %9.2f %9s %9s %9.5f" %
              (b, tr_direct, rho, tr_true, K_eff,
               ("%.5f" % bias_fit) if bias_fit else "n/a",
               ("%.5f" % bias_true) if bias_true else "n/a", err16), flush=True)

    os.makedirs(DEST, exist_ok=True)
    json.dump(out, open(os.path.join(DEST, "SAMPCORR.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved r60_out/SAMPCORR.json")


if __name__ == "__main__":
    main()

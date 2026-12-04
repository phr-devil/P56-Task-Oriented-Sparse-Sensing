# -*- coding: utf-8 -*-
"""R61 · 平均欧氏损失下的 1/K 律：重推、成立条件与正交协方差项检验

R59/R60 用的是平方损失形式 E[e^2](K) = A + gamma/K（RMS 尺度），
R60 明确承认 gamma != tr(J.Sigma.J^T)，实测 gamma 只有 tr(Sigma)/(N*J) 的 0.62~0.76 倍，
机制未解释、只保留预测力。本节改用**平均欧氏损失**（就是主指标本身）重推：

  设单帧单关节的真实后验为 y*，模型给出 iid 样本 Y_1..Y_K，
  均值 m = E[Y]，偏差 b = m - y*，协方差 Sigma = Cov(Y)，e_K = mean_K(Y) - y*。
  则 b 固定、z_K = mean_K - m ~ (0, Sigma/K)，e_K = b + z_K。

  精确恒等式：      E||e_K||^2 = ||b||^2 + tr(Sigma)/K
  一阶展开（主结果）：E||e_K||   = ||b|| + [tr(Sigma) - u^T Sigma u] / (2 K ||b||) + O((tr Sigma / K)^2 / ||b||^3)
                                 u = b/||b||

关键点：平均欧氏损失下 1/K 的系数**不是** tr(Sigma)/(2||b||)，而是"与偏差方向正交的方差"
(tr Sigma - u^T Sigma u)/(2||b||)。这正是 R60 观测到的 0.62~0.76 收缩：
若偏差方向承载了方差的一部分，可解释系数系统性小于 tr(Sigma) 的朴素值。

成立条件（必须明说）：||b|| >> sqrt(tr Sigma / K)。当 ||b|| -> 0 时一阶式发散，
真实值趋于 c*sqrt(tr Sigma/K)，此时必须改用二阶/精确式。

本脚本同时检验：
  T1 平方恒等式（精确，应到机器精度）
  T2 一阶式预测的 A、gamma 与经验拟合值比较（A=mean||b||, gamma=mean[(trS-u'Su)/(2||b||)]）
  T3 二阶（高斯精确）预测：用 2 维 Gauss-Hermite 逐关节帧算 E||b + L x||，看残差是否解释掉
  T4 系数收缩比 gamma_th/gamma_naive = 1 - u'Su/trS 的实测量
  T5 关节特异性：逐关节 A_j、gamma_j、SNR_j = ||b||^2/(tr S/K)，判定偏差主导 vs 方差主导
  T6 观测位置与风险：关节是否落在已读区域内 / 距最近已读区域的归一化距离
     对 ||b||、tr S、误差的关系
  T7 量纲：sqrt(A+gamma/K) 与 A'+gamma'/K 的 Jensen 间隙（重申 R59 的坑，给出解析来源）

产物 r61_out/THEORY_EUCLID.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP  # noqa: E402
from r55_data import R, C, NJ, SLP  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "r59_out")
DEST = os.path.join(HERE, "r61_out")
os.makedirs(DEST, exist_ok=True)
DIAG = float(np.hypot(R, C))
BUDGETS = ["0.05", "0.14", "0.28", "0.5"]
KS = [1, 2, 4, 6, 8, 12, 16]
JN = ["Head", "Neck", "Thorax", "Waist", "Hip", "LThigh", "LShin",
      "LFoot", "RThigh", "RShin", "RFoot", "LHand", "RHand", "?"]


def gh2d(n=21):
    """标准正态 2 维 Gauss-Hermite 节点与权重（积分为 1）。"""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    X, Y = np.meshgrid(x, x, indexing="ij")
    W = np.outer(w, w)
    return np.stack([X.ravel(), Y.ravel()], 1), W.ravel()


def chol2(S):
    """逐样本 2x2 Cholesky（S: (m,2,2)），退化时加 jitter。"""
    S = S.copy()
    for _ in range(6):
        try:
            L = np.linalg.cholesky(S)
            if np.isfinite(L).all():
                return L
            raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            S = S + np.eye(2)[None] * 1e-8
    return np.zeros_like(S)


def exact_gauss_exp(b, S, K, nodes, wts):
    """E||b + z||, z~N(0,S/K)，逐样本。b (m,2), S (m,2,2)。返回 (m,)"""
    L = chol2(S / max(K, 1))            # (m,2,2)
    z = np.einsum("mij,nj->mni", L, nodes)   # (m, nnode, 2)
    d = np.linalg.norm(b[:, None, :] + z, axis=2)
    return d @ wts


def load_budget(b):
    z = np.load(os.path.join(SRC, "KCURVE_f0_b%s.npz" % b), allow_pickle=True)
    return z["PA"].astype(np.float32), z["te"]


def main():
    ds = SLP()
    nodes, wts = gh2d(21)
    rng = np.random.default_rng(0)
    res = {"law": "E||e_K|| = ||b|| + [tr(S)-u'Su]/(2K||b||);  E||e_K||^2 = ||b||^2 + tr(S)/K",
           "source": "r59_out/KCURVE_f0_b*.npz (gen-flow K=16, fold0, center policy)",
           "diag_px": DIAG, "budgets": {}}

    for b in BUDGETS:
        PA, te = load_budget(b)
        K, n = PA.shape[0], PA.shape[1]
        gt = ds.J[te]                      # (n,14,2) pixel
        vis = ds.V[te] > 0                 # (n,14)
        Y = PA / DIAG                      # 归一化到与主指标同尺度
        G = gt / DIAG

        # ---- 逐关节帧统计 ----
        m_hat = Y.mean(0)                             # (n,14,2)
        Yc = Y - m_hat[None]                          # (K,n,14,2)
        S = np.einsum("kni c,kni d->ni cd", Yc, Yc) / (K - 1)   # (n,14,2,2)
        bvec = m_hat - G                              # (n,14,2)
        bn = np.linalg.norm(bvec, axis=-1)            # (n,14)
        trS = np.trace(S, axis1=-2, axis2=-1)         # (n,14)
        u = bvec / np.maximum(bn, 1e-12)[..., None]
        uSu = np.einsum("ni a,ni ab,ni b->ni", u, S, u)

        msk = vis & (bn > 1e-6)
        # 观测曲线（逐关节帧 -> 平均欧氏误差，与主指标同口径）
        def sub_mean(k, rng):
            if k >= K:
                return m_hat
            sub = np.array([rng.choice(K, k, replace=False) for _ in range(n)]).T  # (k,n)
            ix = np.broadcast_to(sub[..., None, None], (k, n, NJ, 2))
            return np.take_along_axis(Y, ix, 0).mean(0)

        obs_mean = {}
        for k in KS:
            reps = []
            for _ in range(16):
                e = np.linalg.norm(sub_mean(k, rng) - G, axis=-1)
                reps.append(e[msk].mean())
            obs_mean[k] = float(np.mean(reps))
        # 平方恒等式（T1）：用 K 子样本均值的平方误差 vs ||b||^2+trS/K
        t1 = {}
        for k in [2, 4, 8, 16]:
            mk = sub_mean(k, rng)
            e2 = float(np.mean(np.sum((mk - G) ** 2, -1)[msk]))
            pred = float(np.mean(bn[msk] ** 2) + np.mean(trS[msk]) / k)
            t1[str(k)] = {"obs": e2, "pred": pred, "abs": e2 - pred,
                          "rel": (e2 - pred) / pred}

        # ---- T2 一阶理论 ----
        A_th = float(bn[msk].mean())
        gamma_th = float(((trS - uSu) / (2 * np.maximum(bn, 1e-9)))[msk].mean())
        gamma_naive = float((trS / (2 * np.maximum(bn, 1e-9)))[msk].mean())
        # 经验拟合 e = A + g/K（用 K=2,4,6,8,12）
        kf = np.array([2, 4, 6, 8, 12], float)
        yf = np.array([obs_mean[int(k)] for k in kf])
        M = np.stack([np.ones_like(kf), 1 / kf], 1)
        coef, *_ = np.linalg.lstsq(M, yf, rcond=None)
        A_fit, g_fit = float(coef[0]), float(coef[1])

        # ---- T3 二阶精确（高斯）预测 ----
        pred_gh = {}
        for k in [1, 2, 4, 8, 16]:
            eg = exact_gauss_exp(bvec.reshape(-1, 2), S.reshape(-1, 2, 2), k, nodes, wts)
            pred_gh[k] = float(eg[msk.ravel()].mean())
        # 一阶解析
        pred_lin = {k: A_th + gamma_th / k for k in pred_gh}

        # ---- T4 收缩比 ----
        shrinK = float((uSu / np.maximum(trS, 1e-12))[msk].mean())
        # ---- 成立条件 ----
        ratio = (np.sqrt(np.maximum(trS, 0)) / np.maximum(bn, 1e-9))[msk]
        viol = float(np.mean(ratio > 1.0))
        # ---- T7 量纲对比 ----
        sq_fit = None
        ysq = np.array([obs_mean[int(k)] ** 2 for k in kf])
        cs, *_ = np.linalg.lstsq(M, ysq, rcond=None)

        # ---- T5 逐关节 ----
        per_j = {}
        for j in range(NJ):
            mj = msk[:, j]
            if mj.sum() < 50:
                continue
            bj = bn[:, j][mj]
            per_j[JN[j]] = {
                "n": int(mj.sum()),
                "A_bias": float(bj.mean()),
                "trS": float(trS[:, j][mj].mean()),
                "gamma_th": float(((trS[:, j] - uSu[:, j]) / (2 * np.maximum(bn[:, j], 1e-9)))[mj].mean()),
                "shrink_uSu_over_trS": float((uSu[:, j] / np.maximum(trS[:, j], 1e-12))[mj].mean()),
                "SNR_K16": float((bj ** 2).mean() / max(trS[:, j][mj].mean() / 16, 1e-12)),
                "err_K16": float(np.mean(np.linalg.norm(m_hat[:, j] - G[:, j], axis=-1)[mj])),
                "err_K1": float(np.mean(np.linalg.norm(Y[0, :, j] - G[:, j], axis=-1)[mj])),
            }
        # ---- T6 观测位置 ----
        k_reg = max(1, int(round(float(b) * SP.NRG)))
        meanE = SP.region_energy(ds.P[ds.folds(5, 0)[0][0]]).mean(0)
        selreg = set(SP.sel_center(k_reg, meanE).tolist())
        covered = np.zeros((n, NJ), bool)
        dist = np.zeros((n, NJ), float)
        rid = SP.RID
        for j in range(NJ):
            gx = np.clip(G[:, j, 0] * DIAG, 0, C - 1).astype(int)
            gy = np.clip(G[:, j, 1] * DIAG, 0, R - 1).astype(int)
            r = rid[gy, gx]
            covered[:, j] = np.isin(r, list(selreg))
            # 到最近已读区域的欧氏距离（以区域中心计），归一化
            cen = np.array([[0.5 * (SP.RB[i] + SP.RB[i + 1]), 0.5 * (SP.CB[jj] + SP.CB[jj + 1])]
                            for i in range(SP.NR) for jj in range(SP.NC)]) / DIAG
            dl = np.linalg.norm(cen[None, :, :] - G[:, j:j + 1, :], axis=-1)
            dl = np.where(np.isin(np.arange(SP.NRG)[None, :], list(selreg)), dl, np.inf)
            dist[:, j] = dl.min(1)
        t6 = {}
        for nm, mskv in (("covered", covered & msk), ("uncovered", (~covered) & msk)):
            if mskv.sum() > 100:
                t6[nm] = {"n": int(mskv.sum()),
                          "A_bias": float(bn[mskv].mean()),
                          "trS": float(trS[mskv].mean()),
                          "shrink": float((uSu / np.maximum(trS, 1e-12))[mskv].mean())}
        # 距离与风险的相关（逐关节帧，去掉已覆盖的）
        sub = (~covered) & msk
        corr_d_trS = float(np.corrcoef(dist[sub], trS[sub])[0, 1]) if sub.sum() > 100 else None
        corr_d_b = float(np.corrcoef(dist[sub], bn[sub])[0, 1]) if sub.sum() > 100 else None

        res["budgets"][b] = {
            "n_frames": int(n), "n_joint_frames": int(msk.sum()),
            "obs_mean_curve": {str(k): obs_mean[k] for k in KS},
            "T1_sq_identity": t1,
            "T2_first_order": {"A_theory": A_th, "gamma_theory": gamma_th,
                               "gamma_naive_trS": gamma_naive,
                               "A_fit": A_fit, "gamma_fit": g_fit,
                               "A_rel_err": (A_th - A_fit) / A_fit,
                               "gamma_rel_err": (gamma_th - g_fit) / g_fit,
                               "gamma_naive_rel_err": (gamma_naive - g_fit) / g_fit},
            "T3_gauss_exact": {"pred": {str(k): pred_gh[k] for k in pred_gh},
                               "pred_first_order": {str(k): pred_lin[k] for k in pred_lin},
                               "rel_err_exact": {str(k): (pred_gh[k] - obs_mean[k]) / obs_mean[k] for k in pred_gh},
                               "rel_err_first": {str(k): (pred_lin[k] - obs_mean[k]) / obs_mean[k] for k in pred_lin}},
            "T4_shrink": {"uSu_over_trS_mean": shrinK,
                          "gamma_fit_over_naive": g_fit / gamma_naive},
            "validity": {"frac_sqrtTrS_over_b_gt_1": viol,
                         "median_ratio": float(np.median(ratio)),
                         "p90_ratio": float(np.percentile(ratio, 90))},
            "T7_dim": {"sq_fit_A": float(cs[0]), "sq_fit_gamma": float(cs[1]),
                       "jensen_gap_K16": float(np.sqrt(cs[0] + cs[1] / 16) - (A_fit + g_fit / 16))},
            "T5_per_joint": per_j,
            "T6_position": t6,
            "T6_corr_dist_trS": corr_d_trS, "T6_corr_dist_bias": corr_d_b,
        }
        print("[%s] A_th %.5f | A_fit %.5f | g_th %.6f | g_fit %.6f | g_naive %.6f | shrink %.3f"
              % (b, A_th, A_fit, gamma_th, g_fit, gamma_naive, shrinK), flush=True)
        for k in [1, 2, 4, 8, 16]:
            print("    K=%2d obs %.5f  first %.5f (%+.2f%%)  gauss %.5f (%+.2f%%)"
                  % (k, obs_mean[k], pred_lin[k], 100 * (pred_lin[k] - obs_mean[k]) / obs_mean[k],
                     pred_gh[k], 100 * (pred_gh[k] - obs_mean[k]) / obs_mean[k]), flush=True)
        e2 = t1["16"]
        print("    T1 sqrt identity @16: obs %.6f pred %.6f rel %+.2e" % (e2["obs"], e2["pred"], e2["rel"]), flush=True)

    with open(os.path.join(DEST, "THEORY_EUCLID.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved r61_out/THEORY_EUCLID.json")


if __name__ == "__main__":
    main()

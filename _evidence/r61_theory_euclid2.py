# -*- coding: utf-8 -*-
"""R61 · 1/K 律的稳定检验（第二轮）

第一轮发现：用 K=16 池估计 b_hat 与 Sigma_hat 后，截距 A 与斜率 gamma 在 1/K 拟合中
互相补偿，A/gamma 不可分别辨识（A_fit 与 A_th 差 2%，gamma 差 15~20%，但曲线本身几乎重合）。
因此本轮只检验**可辨识量**：

  S1 差分式检验：Delta(K) = e(K) - e(16) 与 gamma_th*(1/K - 1/16) 比较（b_hat 的偏差在差分中抵消）
  S2 高斯矩复现：以 (b_hat, Sigma_hat) 为真值做高斯蒙特卡洛，跑同一估计器，看能否复现整条曲线
     （若能，说明 1/K 行为完全由一二阶矩决定，不存在需要高阶结构解释的残差）
  S3 无偏恒等式：e^2(K) 与 [mean|b_hat|^2 - tr/16 + tr/K] 比较（b_hat 平方的无偏修正）
  S4 量纲表：sqrt(A_sq+gamma_sq/K)（RMS 律）与 (A_fit+gamma_fit/K)（欧氏律）各自对观测的偏差，
     量化 R59 曾踩的 Jensen 间隙随 K 的变化
  S5 逐关节差分：每关节的 e(K=1)-e(16) 与 gamma_j*(15/16) 比较

产物 r61_out/THEORY_EUCLID2.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r55_data import R, C, NJ, SLP  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r61_out")
DIAG = float(np.hypot(R, C))
BUDGETS = ["0.05", "0.14", "0.28", "0.5"]
JN = ["Head", "Neck", "Thorax", "Waist", "Hip", "LThigh", "LShin",
      "LFoot", "RThigh", "RShin", "RFoot", "LHand", "RHand", "?"]


def stats(Y, G, vis):
    K, n = Y.shape[0], Y.shape[1]
    m = Y.mean(0)
    Yc = Y - m[None]
    S = np.einsum("knc,knd->ncd", Yc.reshape(K, -1, 2), Yc.reshape(K, -1, 2)) / (K - 1)
    b = (m - G).reshape(-1, 2)
    bn = np.linalg.norm(b, axis=-1)
    S = S.reshape(-1, 2, 2)
    trS = np.trace(S, axis1=-2, axis2=-1)
    u = b / np.maximum(bn, 1e-12)[:, None]
    uSu = np.einsum("ma,mab,mb->m", u, S, u)
    msk = vis.reshape(-1) & (bn > 1e-6)
    return dict(m=m, b=b, bn=bn, S=S, trS=trS, uSu=uSu, msk=msk, K=K, n=n)


def sub_err(Y, G, k, nrep, rng, msk):
    K, n = Y.shape[0], Y.shape[1]
    out = []
    for _ in range(nrep):
        if k >= K:
            mk = Y.mean(0)
        else:
            sub = np.array([rng.choice(K, k, replace=False) for _ in range(n)]).T
            ix = np.broadcast_to(sub[..., None, None], (k, n, NJ, 2))
            mk = np.take_along_axis(Y, ix, 0).mean(0)
        e = np.linalg.norm(mk - G, axis=-1).reshape(-1)
        out.append(e[msk].mean())
    return float(np.mean(out))


def main():
    ds = SLP()
    rng = np.random.default_rng(7)
    res = {"note": "只检验可辨识量；A 与 gamma 在 1/K 拟合中互相补偿", "budgets": {}}
    for bs in BUDGETS:
        z = np.load(os.path.join(HERE, "r59_out", "KCURVE_f0_b%s.npz" % bs), allow_pickle=True)
        PA = z["PA"].astype(np.float32) / DIAG
        te = z["te"]
        G = ds.J[te] / DIAG
        vis = ds.V[te] > 0
        st = stats(PA, G, vis)
        msk, b, S, bn, trS, uSu = st["msk"], st["b"], st["S"], st["bn"], st["trS"], st["uSu"]
        gamma_th = float(((trS - uSu) / (2 * np.maximum(bn, 1e-9)))[msk].mean())
        gamma_nv = float((trS / (2 * np.maximum(bn, 1e-9)))[msk].mean())
        e16 = sub_err(PA, G, 16, 1, rng, msk)

        # S1 差分
        s1 = {}
        for k in [1, 2, 4, 8]:
            ek = sub_err(PA, G, k, 12, rng, msk)
            th = gamma_th * (1.0 / k - 1.0 / 16)
            nv = gamma_nv * (1.0 / k - 1.0 / 16)
            s1[str(k)] = {"obs_delta": ek - e16, "pred_delta_th": th, "pred_delta_naive": nv,
                          "e_obs": ek, "ratio_th": (ek - e16) / th, "ratio_naive": (ek - e16) / nv}

        # S2 高斯矩复现
        L = None
        for jit in (1e-12, 1e-9, 1e-6):
            try:
                L = np.linalg.cholesky(S + np.eye(2)[None] * jit)
                break
            except np.linalg.LinAlgError:
                continue
        if L is None:
            L = np.zeros_like(S)
        m = len(b)
        Zg = rng.standard_normal((16, m, 2))
        Ysim = np.einsum("mij,kmj->kmi", L, Zg) + b[None]            # (16,m,2) around b
        Ysim = Ysim.reshape(16, st["n"], NJ, 2)
        Gs = np.zeros_like(G)                                        # 目标置 0，误差即 ||b+z||
        s2 = {"K16_sim": sub_err(Ysim, Gs, 16, 1, rng, msk), "K16_obs": e16}
        for k in [1, 2, 4, 8]:
            s2["K%d_sim" % k] = sub_err(Ysim, Gs, k, 12, rng, msk)
            s2["K%d_obs" % k] = s1[str(k)]["e_obs"]
        s2["max_rel_dev"] = max(abs(s2["K%d_sim" % k] - s2["K%d_obs" % k]) / s2["K%d_obs" % k]
                                for k in [1, 2, 4, 8, 16])

        # S3 无偏恒等式
        s3 = {}
        b2u = float((bn[msk] ** 2).mean() - trS[msk].mean() / 16)
        for k in [1, 2, 4, 8]:
            K = PA.shape[0]
            if k < K:
                sub = np.array([rng.choice(K, k, replace=False) for _ in range(st["n"])]).T
                ix = np.broadcast_to(sub[..., None, None], (k, st["n"], NJ, 2))
                mk = np.take_along_axis(PA, ix, 0).mean(0)
            else:
                mk = PA.mean(0)
            o2 = float(np.mean(np.sum((mk - G) ** 2, -1).reshape(-1)[msk]))
            s3[str(k)] = {"obs_e2": o2, "pred_unbiased": b2u + float(trS[msk].mean()) / k,
                          "rel": (o2 - b2u - trS[msk].mean() / k) / o2}

        # S4 量纲表
        kf = np.array([2, 4, 6, 8, 12], float)
        yf = np.array([s1[str(int(k))]["e_obs"] if str(int(k)) in s1 else np.nan for k in kf])
        M = np.stack([np.ones_like(kf), 1 / kf], 1)
        ok = ~np.isnan(yf)
        cf, *_ = np.linalg.lstsq(M[ok], yf[ok], rcond=None)
        cs, *_ = np.linalg.lstsq(M[ok], yf[ok] ** 2, rcond=None)
        s4 = {}
        for k in [1, 2, 4, 8, 16]:
            ek = s1[str(k)]["e_obs"] if k in (1, 2, 4, 8) else e16
            rms = float(np.sqrt(cs[0] + cs[1] / k))
            euc = float(cf[0] + cf[1] / k)
            s4[str(k)] = {"obs": ek, "rms_law": rms, "rms_rel": (rms - ek) / ek,
                          "euc_law": euc, "euc_rel": (euc - ek) / ek}

        # S5 逐关节差分
        s5 = {}
        for j in range(NJ):
            mj = msk.reshape(st["n"], NJ)[:, j]
            if mj.sum() < 50:
                continue
            g_j = float(((trS - uSu) / (2 * np.maximum(bn, 1e-9))).reshape(st["n"], NJ)[mj, j].mean())
            e1 = float(np.linalg.norm(PA.reshape(16, st["n"], NJ, 2)[0, :, j] - G[:, j], axis=-1)[mj].mean())
            e16j = float(np.linalg.norm(PA.reshape(16, st["n"], NJ, 2).mean(0)[:, j] - G[:, j], axis=-1)[mj].mean())
            s5[JN[j]] = {"e1": e1, "e16": e16j, "obs_delta": e1 - e16j,
                         "pred_delta": g_j * (1 - 1 / 16), "ratio": (e1 - e16j) / (g_j * 15 / 16)}

        res["budgets"][bs] = {"gamma_th": gamma_th, "gamma_naive": gamma_nv, "e16": e16,
                              "S1_diff": s1, "S2_gauss": s2, "S3_unbiased": s3,
                              "S4_dim": s4, "S5_joint": s5,
                              "shrink": float((uSu / np.maximum(trS, 1e-12))[msk].mean())}
        print("== %s  gamma_th %.6f naive %.6f shrink %.3f" % (bs, gamma_th, gamma_nv,
              res["budgets"][bs]["shrink"]))
        for k in ["1", "2", "4", "8"]:
            d = s1[k]
            print("   K=%s obs_delta %+.5f pred_th %+.5f ratio %.3f | naive ratio %.3f"
                  % (k, d["obs_delta"], d["pred_delta_th"], d["ratio_th"], d["ratio_naive"]))
        print("   S2 max rel dev %.3f%% | S3 rel(K=4) %+.3f%%" % (100 * s2["max_rel_dev"],
              100 * s3["4"]["rel"]))
        print("   S4 rms_rel@K1 %+.2f%% euc_rel@K1 %+.2f%% | rms@K16 %+.2f%% euc@K16 %+.2f%%"
              % (100 * s4["1"]["rms_rel"], 100 * s4["1"]["euc_rel"],
                 100 * s4["16"]["rms_rel"], 100 * s4["16"]["euc_rel"]))
    with open(os.path.join(DEST, "THEORY_EUCLID2.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=lambda o: float(o))
    print("saved r61_out/THEORY_EUCLID2.json")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""R63-T | 相关误差下的融合系数：λ = clip((A−C)/(A+B−2C), 0, 1) 的检验

两个估计器（直接观测路径 d、间接推断路径 i）在同一帧上的误差 e_d, e_i 相关。记逐关节
    A = E||e_d||²,  B = E||e_i||²,  C = E⟨e_d, e_i⟩
对凸组合 y = w·y_d + (1−w)·y_i，平方损失意义下
    Var(w) = w²A + (1−w)²B + 2w(1−w)C
    dVar/dw = 0  ⇒  w* = (B − C)/(A + B − 2C)，  1 − w* = (A − C)/(A + B − 2C)
**因此用户给出的 λ=(A−C)/(A+B−2C) 是"加在间接路径上的权重"**（A 为直接路径的二阶矩）。
本脚本统一按此约定报告：λ := weight on indirect = (A−C)/(A+B−2C)，clip 到 [0,1]。

同时区分两种损失：
  · 平方损失（MSE）：w* 有闭式解，等价于逐维最优；
  · 实际指标（平均欧氏距离 E||e||）：最优 w 需数值搜索，一阶上
        E||e|| ≈ ||b|| + tr(Σ⊥)/(2||b||)
    偏差 b 存在时，欧氏最优 w 会向"方差更小但偏差更大"的一侧偏移
    （因为方差项被 1/(2||b||) 缩放）。本脚本给出两者的数值差。

产物 FUSION_<tag>.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r56_lib as L  # noqa: E402
import r63_japi3 as J3  # noqa: E402
from r55_data import NJ, joint_err  # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KS = [1, 2, 4, 10, 20, 36, 72]


def pk(z, k):
    for key in ("pk%d" % k, "p%d" % k, "k%d" % k):
        if key in z.files:
            return z[key].astype(np.float64)
    return None


def mse(P, gt, vis):
    d = P - gt
    m = vis > 0
    return float((np.sum(d ** 2, -1) * m).sum() / (2 * m.sum()))


def euc(P, gt, vis):
    return float(np.mean(np.nanmean(joint_err(P, gt, vis), 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", default="pred_a_donly_f0.npz")
    ap.add_argument("--indirect", default="pred_m_f0s0.npz")
    ap.add_argument("--tag", default="f0")
    ap.add_argument("--grid", type=int, default=201)
    a = ap.parse_args()
    ds = L.Data()
    zd = np.load(os.path.join(DEST, a.direct))
    zi = np.load(os.path.join(DEST, a.indirect))
    assert np.array_equal(zd["te"], zi["te"]), "两路预测的测试帧不一致"
    te = zd["te"]
    gt, vis = ds.J[te], ds.V[te]
    m = vis > 0
    ws = np.linspace(0, 1, a.grid)
    res = {"direct": a.direct, "indirect": a.indirect, "n_frame": int(len(te)),
           "budget": {}}

    for k in KS:
        P_d, P_i = pk(zd, k), pk(zi, k)
        if P_d is None or P_i is None:
            continue
        ed, ei = P_d - gt, P_i - gt
        A = np.zeros(NJ); B = np.zeros(NJ); C = np.zeros(NJ)
        bd = np.zeros((NJ, 2)); bi = np.zeros((NJ, 2))
        for j in range(NJ):
            mm = m[:, j]
            if mm.sum() == 0:
                continue
            a_, b_ = ed[mm, j], ei[mm, j]
            A[j] = float(np.mean(np.sum(a_ ** 2, -1)))
            B[j] = float(np.mean(np.sum(b_ ** 2, -1)))
            C[j] = float(np.mean(np.sum(a_ * b_, -1)))
            bd[j] = a_.mean(0); bi[j] = b_.mean(0)
        den = A + B - 2 * C
        lam_an = np.where(np.abs(den) > 1e-12, (A - C) / np.maximum(den, 1e-12), 0.5)
        lam_an = np.clip(lam_an, 0.0, 1.0)

        # 数值最优：平方损失 vs 欧氏距离
        sq, eu = [], []
        for w in ws:
            P = w * P_d + (1 - w) * P_i          # w 加在直接路径上
            sq.append(mse(P, gt, vis))
            eu.append(euc(P, gt, vis))
        sq, eu = np.array(sq), np.array(eu)
        w_sq = float(ws[int(np.argmin(sq))])
        w_eu = float(ws[int(np.argmin(eu))])
        # 逐关节解析 w*（加在直接路径）= 1−λ_an
        lams = []
        for j in range(NJ):
            if abs(den[j]) < 1e-12:
                continue
            wj = (B[j] - C[j]) / den[j]
            P = np.where(m[:, j][:, None], P_d[:, j] * wj + P_i[:, j] * (1 - wj), np.nan)
            lams.append((j, wj))
        # 用逐关节解析 w 融合后的指标
        P_an = np.zeros_like(P_d)
        for j in range(NJ):
            P_an[:, j] = (1 - lam_an[j]) * P_d[:, j] + lam_an[j] * P_i[:, j]
        res["budget"]["k%d" % k] = {
            "A_direct": float(A.mean()), "B_indirect": float(B.mean()),
            "C_cross": float(C.mean()),
            "corr_err": float(C.mean() / np.sqrt(max(A.mean() * B.mean(), 1e-18))),
            "bias_direct": float(np.linalg.norm(bd, axis=1).mean()),
            "bias_indirect": float(np.linalg.norm(bi, axis=1).mean()),
            "lambda_analytic_mean": float(lam_an.mean()),
            "lambda_per_joint": {J3.JN[j]: float(lam_an[j]) for j in range(NJ)},
            "w_on_direct_analytic_mean": float((1 - lam_an).mean()),
            "w_on_direct_numeric_mse": w_sq,
            "w_on_direct_numeric_euclid": w_eu,
            "err_direct": euc(P_d, gt, vis), "err_indirect": euc(P_i, gt, vis),
            "err_fused_analytic": euc(P_an, gt, vis),
            "err_fused_mse_opt": float(eu[int(np.argmin(sq))]),
            "err_fused_euclid_opt": float(eu[int(np.argmin(eu))]),
            "mse_direct": mse(P_d, gt, vis), "mse_indirect": mse(P_i, gt, vis),
            "mse_fused_analytic": mse(P_an, gt, vis)}
        r = res["budget"]["k%d" % k]
        print("k=%-3d A %.5f B %.5f C %.5f corr %.3f | λ_an %.3f (w_d %.3f) "
              "数值 w_d(MSE) %.3f (欧氏) %.3f | 误差 d %.5f i %.5f 融合 %.5f"
              % (k, r["A_direct"], r["B_indirect"], r["C_cross"], r["corr_err"],
                 r["lambda_analytic_mean"], r["w_on_direct_analytic_mean"],
                 w_sq, w_eu, r["err_direct"], r["err_indirect"], r["err_fused_analytic"]),
              flush=True)

    with open(os.path.join(DEST, "FUSION_%s.json" % a.tag), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved FUSION_%s.json" % a.tag)


if __name__ == "__main__":
    main()

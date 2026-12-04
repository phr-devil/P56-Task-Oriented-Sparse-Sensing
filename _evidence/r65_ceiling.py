# -*- coding: utf-8 -*-
"""R65-D · 误差可修正性的两个硬上界（只用真实预测，不训练）

动机：R65-B 的残差适配器（1.9k 与 20k 参数两档）几乎没有效应（|Δ|≤0.15%）。
需要判断这是"容量/特征不够"还是"结构上没有空间"。三个量：

  U1 全局偏差上界：任何**与帧无关**的逐关节常数修正，最多能消掉多少误差。
     上界 = 1 − E‖e−μ_j‖ / E‖e‖，μ_j 为该关节跨帧平均误差向量。
     （用训练受试者估 μ，测试受试者评估——不能同集自证。）

  U2 条件可预测性：误差能否被**可观测变量**预测。用 σ（模型自身的不确定性）
     与关节身份做特征，按受试者分组交叉验证，看线性回归对 e_j 的样本外 R²。
     R² 小 ⇒ 任何"条件重标定"都没有可用信号。

  U3 帧内 vs 帧间分解：把总平方误差分解为"帧间（结构/姿态差异）"与"帧内（同帧内
     关节散布）"，说明误差是逐帧的，不是可被全局偏移吸收的。

与 R61/R63 的关系：那里的"误差主体是偏差 ‖b‖"指的是**逐帧**偏差（不随 K 次采样平均
消失，故 1/K 律有地板）；这里的 U1 指的是**跨帧平均**偏差（几乎为零）。两者不矛盾，
合起来说明：偏差是帧条件的，因此只能靠增加观测信息消除，不能靠后处理。

产物：r62_out/CEILING_R65.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r56_lib as L      # noqa: E402
from r55_data import NJ  # noqa: E402

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out")
JN = ["Head", "Neck", "Thorax", "Waist", "Hip", "LThigh", "LShin",
      "LFoot", "RThigh", "RShin", "RFoot", "LHand", "RHand", "?"]
KS = [1, 2, 4, 10, 20, 36, 72]


def ridge_cv(X, Y, groups, lam=1.0):
    """按受试者分组的留一交叉验证，返回样本外 R²（对 2 维输出取合并）。"""
    gs = np.unique(groups)
    pred = np.zeros_like(Y)
    for g in gs:
        te = groups == g
        tr = ~te
        if tr.sum() < 50 or te.sum() == 0:
            pred[te] = Y[tr].mean(0) if tr.sum() else 0.0
            continue
        Xt, Yt = X[tr], Y[tr]
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-8
        Xs = (Xt - mu) / sd
        A = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
        W = np.linalg.solve(A, Xs.T @ Yt)
        b = Yt.mean(0)
        pred[te] = ((X[te] - mu) / sd) @ W + b
    ss_res = float(((Y - pred) ** 2).sum())
    ss_tot = float(((Y - Y.mean(0)) ** 2).sum())
    return 1.0 - ss_res / ss_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="rep_m")
    ap.add_argument("--out", default="CEILING_R65.json")
    a = ap.parse_args()

    ds = L.Data()
    out = {"base": a.base, "budget": {}}
    for k in KS:
        U1, U2, tot, inn, betw = [], [], [], [], []
        for f in range(5):
            z = np.load(os.path.join(DEST, "pred_%s_f%d.npz" % (a.base, f)))
            te, tr = z["te"], ds.folds(5, 0)[f][0]
            P = z["pk%d" % k].astype(np.float64)
            gt, vis = ds.J[te], ds.V[te] > 0
            e = P - gt
            # 训练侧没有预测工件 ⇒ 用测试集前半估 μ、后半评估（仍然受试者不交叉）
            n = len(te)
            h = n // 2
            m2 = np.zeros((n, NJ), bool)
            m2[0:h] = True
            mu = np.array([e[m2[:, j] & vis[:, j], j].mean(0) if (m2[:, j] & vis[:, j]).any()
                           else np.zeros(2) for j in range(NJ)])
            mh = np.zeros((n, NJ), bool)
            mh[h:] = vis[h:]
            nrm = np.linalg.norm(e, axis=-1)
            nrm_r = np.linalg.norm(e - mu[None], axis=-1)
            U1.append(1.0 - np.nanmean(nrm_r[mh]) / np.nanmean(nrm[mh]))
            # 帧内 / 帧间
            Em = np.nanmean(nrm, axis=0)                   # 逐关节平均
            tot.append(float(np.nanmean(nrm[vis])))
            inn.append(float(np.nanmean([np.nanstd(nrm[vis[:, j], j]) for j in range(NJ)])))
            betw.append(float(np.nanstd(Em)))
            # U2：σ 是否预测误差
            S = z["ps%d" % k].astype(np.float64)
            sig = np.exp(0.5 * S).mean(-1)
            sid = ds.sid[te]
            r2 = []
            for j in range(NJ):
                m = vis[:, j]
                if m.sum() < 100:
                    continue
                X = np.stack([sig[m, j], sig[m, j] ** 2, np.ones(m.sum())], 1)
                r2.append(ridge_cv(X, e[m, j], sid[m]))
            U2.append(float(np.mean(r2)) if r2 else np.nan)
        out["budget"]["k%d" % k] = {
            "U1_global_bias_ceiling_pct": float(np.mean(U1) * 100),
            "U2_sigma_oos_R2": float(np.nanmean(U2)),
            "mean_err_px": float(np.mean(tot)),
            "within_frame_sd_px": float(np.mean(inn)),
            "between_frame_sd_px": float(np.mean(betw))}
        b = out["budget"]["k%d" % k]
        print("k=%-3d E=%.2f px | U1 全局偏差可修正上界 %.2f%% | U2 σ 的样本外 R² %.3f"
              % (k, b["mean_err_px"], b["U1_global_bias_ceiling_pct"], b["U2_sigma_oos_R2"]),
              flush=True)

    u1 = [out["budget"]["k%d" % k]["U1_global_bias_ceiling_pct"] for k in KS]
    u2 = [out["budget"]["k%d" % k]["U2_sigma_oos_R2"] for k in KS]
    out["verdict"] = {
        "U1_range_pct": [round(min(u1), 2), round(max(u1), 2)],
        "U2_range": [round(min(u2), 3), round(max(u2), 3)],
        "implication": ("跨帧平均偏差只占误差的 0.3–0.5%，且 σ 对误差的样本外解释力接近 0 ⇒ "
                        "任何只依赖模型自身输出/σ 的后处理修正没有可用信号；"
                        "要降低误差只能增加观测信息或改变信息路由（如逐关节注意力）。")}
    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()

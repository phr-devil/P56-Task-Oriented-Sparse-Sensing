# -*- coding: utf-8 -*-
"""R62-C | 直接/间接可辨识性、含偏置的收缩最优性、性能预测律、远端误差分解

四个可证伪命题：

T1 含偏置的收缩最优性
   设 y-prior ~ (0, s^2)，观测 obs-prior = (y-prior) + eps + b，eps ~ (0, sigma^2)。
   MSE(lam) = (1-lam)^2 s^2 + lam^2 (sigma^2 + b^2)
   => lam* = s^2/(s^2 + sigma^2 + b^2)，MSE* = s^2 (sigma^2+b^2)/(s^2+sigma^2+b^2)
   失效边界：lam* < 1/2  <=>  sigma^2 + b^2 > s^2  （模型自身的噪声+偏差超过先验铺开度就应多信先验）
   识别手段（单次前向即可，无需重复观测）：
       残差 r = pred - y = (lam-1)(y-prior) + lam(b + eps)
       对 d = y-prior 做 OLS：斜率 = lam-1，截距 = lam*b =>  lam, b 可分别识别，
       再由 Var(resid) = lam^2 sigma^2 得 sigma^2。
   预测：lam_meas 应显著低于无偏公式 s^2/(s^2+sigma^2)，并贴近含偏置公式。

T2 双路径融合的最优性
   d = a*(yD-p) + b*(yI-p) 的二变量 OLS 系数，应对应精度权重
   a : b = (1/sigmaD^2) : (1/sigmaI^2)。若 a 远小于精度预测，说明直接路径实际信息量被高估。

T3 预算-性能预测律
   含偏置收缩给 err^2 = s^2 (b^2 + g/k)/(s^2 + b^2 + g/k)（把 sigma^2 写成 g/k，即 1/K 律的方差项）。
   与 R59/R61 的线性式 A + g/k 在同一批 7 个预算点上比较拟合优度。
   若饱和式更好，则"性能在预算间的可预测性"成立，且外推极限是 b（而不是 0）。

T4 远端误差分解（精确恒等式，不是界）
   e_j = pred_j - y_j = (pred_p - y_p) + [(pred_j-pred_p) - (y_j-y_p)] = e_p + e_bone
   报告 ||e_j||、||e_p||、||e_bone||、cos(e_p,e_bone) 与 Var 解释比例。
   "父关节完美时剩余" = ||e_bone||，这是远端专项的可优化空间，不是理论上限。

用法：python r62_theory.py --tags v2_f0s0,v2_f1s0,...
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from r55_data import NJ, joint_err  # noqa: E402
import r62_japi2 as J2  # noqa: E402

DEST = os.path.join(HERE, "r62_out")
os.makedirs(DEST, exist_ok=True)


def ols(x, y):
    """简单 OLS，返回 slope, intercept。"""
    xm, ym = x.mean(), y.mean()
    v = ((x - xm) ** 2).mean()
    if v < 1e-12:
        return 0.0, ym
    s = ((x - xm) * (y - ym)).mean() / v
    return float(s), float(ym - s * xm)


def load(f):
    z = np.load(f, allow_pickle=True)
    return {k: z[k] for k in z.files}


def collect(tags):
    """把多个 tag 的测试帧拼起来（不同折的测试帧不重叠，可安全拼接）。"""
    P, S, YD, YI, PR = {k: [] for k in J2.KS}, {k: [] for k in J2.KS}, \
        {k: [] for k in J2.KS}, {k: [] for k in J2.KS}, []
    for t in tags:
        f = os.path.join(DEST, "pred_%s.npz" % t)
        if not os.path.exists(f):
            continue
        z = load(f)
        PR.append(z["prior"])
        for k in J2.KS:
            if ("p%d" % k) in z or ("k%d" % k) in z or ("pk%d" % k) in z:
                for kk in ("p%d" % k, "k%d" % k, "pk%d" % k):
                    if kk in z:
                        P[k].append(z[kk])
                        break
                if "s%d" % k in z:
                    S[k].append(z["s%d" % k])
                elif ("ps%d" % k) in z:
                    S[k].append(z["ps%d" % k])
                if "yD%d" % k in z:
                    YD[k].append(z["yD%d" % k])
                    YI[k].append(z["yI%d" % k])
    out = {"prior": PR[0].astype(np.float32) if PR else np.zeros((NJ, 2), np.float32)}
    for k in J2.KS:
        if P[k]:
            out["p%d" % k] = np.concatenate(P[k]).astype(np.float32)
            if len(S[k]) == len(P[k]):
                out["s%d" % k] = np.concatenate(S[k]).astype(np.float32)
        if YD[k]:
            out["yD%d" % k] = np.concatenate(YD[k]).astype(np.float32)
            out["yI%d" % k] = np.concatenate(YI[k]).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="")
    ap.add_argument("--gt", default="")
    ap.add_argument("--out", default="THEORY_V2.json")
    a = ap.parse_args()
    tags = [t for t in a.tags.split(",") if t]
    Z = collect(tags)
    ds = None
    if a.gt:
        g = np.load(a.gt, allow_pickle=True)
        GT, VIS = g["J"], g["V"]
    else:
        # 由 tags 对应折的测试帧重建真值（与 pred npz 的 te 顺序一致）
        import r56_lib as L
        d = L.Data()
        GT, VIS = [], []
        for t in tags:
            z = load(os.path.join(DEST, "pred_%s.npz" % t))
            GT.append(d.J[z["te"]])
            VIS.append(d.V[z["te"]])
        GT, VIS = np.concatenate(GT), np.concatenate(VIS)
        ds = d
    prior = Z["prior"].astype(np.float32) * J2.DIAG
    res = {"tags": tags, "n_frames": int(len(GT)), "T1": {}, "T3": {}, "T4": {}, "T2": {}}
    ok = VIS > 0

    # ---------------- T1 收缩最优性 ----------------
    for k in J2.KS:
        key = "p%d" % k
        if key not in Z:
            continue
        P = Z[key].astype(np.float32)
        rows = {}
        lam_list, lam_bayes, lam_bias, fb = [], [], [], []
        for j in range(NJ):
            m = ok[:, j]
            if m.sum() < 30:
                continue
            d = (GT[m, j] - prior[j]).reshape(-1)          # (2m,)
            r = (P[m, j] - GT[m, j]).reshape(-1)
            sl, ic = ols(d, r)
            lam = 1.0 + sl
            b = ic / lam if abs(lam) > 1e-3 else np.nan
            # 残差方差 -> sigma^2
            pred_r = (lam - 1.0) * d + ic
            sig2 = float(np.var(r - pred_r) / max(lam ** 2, 1e-6))
            s2 = float(np.var(d))
            lam_b = s2 / (s2 + sig2 + 1e-9)
            lam_bb = s2 / (s2 + sig2 + b ** 2 + 1e-9)
            rows[J2.JN[j]] = {"lam_meas": float(lam), "b": float(b), "s2": s2, "sig2": sig2,
                              "lam_bayes": float(lam_b), "lam_bias": float(lam_bb),
                              "snr": float(np.sqrt(s2) / (np.sqrt(sig2 + b ** 2) + 1e-9)),
                              "fail_half": bool(sig2 + b ** 2 > s2)}
            lam_list.append(lam); lam_bayes.append(lam_b); lam_bias.append(lam_bb)
            fb.append(float(sig2 + b ** 2 > s2))
        L_, LB, LBB = np.array(lam_list), np.array(lam_bayes), np.array(lam_bias)
        res["T1"]["k%d" % k] = {
            "per_joint": rows,
            "mae_bayes": float(np.mean(np.abs(L_ - LB))),
            "mae_bias": float(np.mean(np.abs(L_ - LBB))),
            "mean_lam_meas": float(L_.mean()), "mean_lam_bayes": float(LB.mean()),
            "mean_lam_bias": float(LBB.mean()), "fail_half_frac": float(np.mean(fb)),
            "corr_meas_bias_pred": float(np.corrcoef(L_, LBB)[0, 1]) if len(L_) > 2 else None}

    # ---------------- T3 预算-性能预测律 ----------------
    ks = [k for k in J2.KS if ("p%d" % k) in Z]
    for j in range(NJ):
        m = ok[:, j]
        e2 = []
        for k in ks:
            P = Z["p%d" % k]
            e2.append(float(np.mean((P[m, j] - GT[m, j]) ** 2)))
        e2 = np.array(e2)
        x = 1.0 / np.array(ks, float)
        A = np.vstack([np.ones_like(x), x]).T
        coef, *_ = np.linalg.lstsq(A, e2, rcond=None)
        pred_lin = A @ coef
        # 饱和式：err^2 = s2*(b2+g/k)/(s2+b2+g/k)，三参数网格拟合
        best = (1e9, None)
        s2g = np.linspace(max(e2.max(), 1e-4), max(e2.max() * 8, 1e-3), 40)
        b2g = np.linspace(0.0, max(e2.max(), 1e-4), 40)
        g2g = np.exp(np.linspace(np.log(1e-5), np.log(1.0), 40))
        for s2_ in s2g:
            for b2_ in b2g:
                num = b2_ + g2g * 0 + 0.0
                # 向量化 g
                v = s2_ * (b2_ + g2g[None, :] * 0 + 0.0)
                del num, v
                pred = (s2_ * (b2_ + (g2g[:, None] * x[None, :]))) / (s2_ + b2_ + g2g[:, None] * x[None, :])
                err = ((pred - e2[None, :]) ** 2).mean(1)
                i = int(np.argmin(err))
                if err[i] < best[0]:
                    best = (float(err[i]), {"s2": float(s2_), "b2": float(b2_),
                                            "g": float(g2g[i]), "curve": pred[i].tolist()})
        rmse_lin = float(np.sqrt(np.mean((pred_lin - e2) ** 2)))
        rmse_sat = float(np.sqrt(best[0]))
        res["T3"][J2.JN[j]] = {"ks": ks, "e2": e2.tolist(), "A": float(coef[0]), "g_lin": float(coef[1]),
                               "rmse_lin": rmse_lin, "rmse_sat": rmse_sat, "sat": best[1],
                               "rmse_rel_lin": rmse_lin / float(e2.mean()),
                               "rmse_rel_sat": rmse_sat / float(e2.mean())}

    # ---------------- T4 远端分解 ----------------
    kmax = ks[-1]
    P = Z["p%d" % kmax].astype(np.float32)
    for j in J2.DISTAL + [6, 9, 5, 8]:
        p = J2.PARENT[j]
        if p < 0:
            continue
        m = ok[:, j] & ok[:, p]
        ej = P[m, j] - GT[m, j]
        ep = P[m, p] - GT[m, p]
        eb = ej - ep
        nj, npp, nb = np.linalg.norm(ej, axis=1), np.linalg.norm(ep, axis=1), np.linalg.norm(eb, axis=1)
        cos = float(np.mean((ej * ep).sum(1) / (nj * npp + 1e-9)))
        res["T4"][J2.JN[j]] = {
            "parent": J2.JN[p], "k": kmax,
            "err_j": float(nj.mean()), "err_parent": float(npp.mean()), "err_bone": float(nb.mean()),
            "cos_parent_bone": cos,
            "var_share_parent": float(np.cov(nj, npp)[0, 1] / (npp.var() + 1e-9)),
            "corr": float(np.corrcoef(nj, npp)[0, 1]),
            "frac_frames_parent_dominant": float(np.mean(npp > nb))}

    # ---------------- T2 双路径融合 ----------------
    if any(("yD%d" % k) in Z for k in ks):
        for k in ks:
            if ("yD%d" % k) not in Z:
                continue
            YD, YI = Z["yD%d" % k].astype(np.float32), Z["yI%d" % k].astype(np.float32)
            rows = {}
            a_list, b_list, pred_ratio, wd_list = [], [], [], []
            for j in range(NJ):
                m = ok[:, j]
                if m.sum() < 30:
                    continue
                a1 = (YD[m, j] - prior[j]).reshape(-1)
                a2 = (YI[m, j] - prior[j]).reshape(-1)
                y = (GT[m, j] - prior[j]).reshape(-1)
                Ym = np.vstack([a1, a2]).T
                coef, *_ = np.linalg.lstsq(Ym, y, rcond=None)
                # 精度权重（由两路相对先验的偏离与残差估计）
                vD = float(np.mean((a1 - y) ** 2))
                vI = float(np.mean((a2 - y) ** 2))
                pw = (1.0 / max(vD, 1e-9)) / (1.0 / max(vD, 1e-9) + 1.0 / max(vI, 1e-9))
                rows[J2.JN[j]] = {"a_D": float(coef[0]), "a_I": float(coef[1]),
                                  "w_prec": float(pw), "var_D": vD, "var_I": vI,
                                  "sum": float(coef.sum())}
                a_list.append(coef[0]); b_list.append(coef[1]); pred_ratio.append(pw)
                wd_list.append(pw)
            A_, B_ = np.array(a_list), np.array(b_list)
            res["T2"]["k%d" % k] = {
                "per_joint": rows,
                "corr_aD_wprec": float(np.corrcoef(A_, np.array(pred_ratio))[0, 1]),
                "mae_wprec": float(np.mean(np.abs(A_ / (A_ + B_ + 1e-9) - np.array(pred_ratio)))),
                "mean_a_sum": float((A_ + B_).mean()),
                "mean_aD": float(A_.mean()), "mean_aI": float(B_.mean())}

    # ---------------- T1b 用网络自身 sigma 检验 lam = s^2/(s^2+sigma^2) ----------------
    res["T1b"] = {}
    for k in ks:
        sk = "s%d" % k
        if sk not in Z:
            continue
        S = Z[sk].astype(np.float32)                 # log sigma, (n,NJ,2) 归一化单位
        P = Z["p%d" % k].astype(np.float32)
        sig = np.exp(0.5 * S) * J2.DIAG              # px
        rows = {}
        lam_model, lam_bay, s2l = [], [], []
        for j in range(NJ):
            m = ok[:, j]
            if m.sum() < 30:
                continue
            d = (GT[m, j] - prior[j])                   # (m,2)
            s2 = float(np.mean((d ** 2).sum(1)) / 2.0)  # 每维方差
            sg2 = float(np.mean((sig[m, j] ** 2).sum(1)) / 2.0)
            lm = s2 / (s2 + sg2 + 1e-9)
            # 实测 lam（同一 OLS 定义，保持可比）
            r = (P[m, j] - GT[m, j]).reshape(-1)
            dd = d.reshape(-1)
            sl, _ = ols(dd, r)
            lam_m = 1.0 + sl
            rows[J2.JN[j]] = {"lam_meas": float(lam_m), "lam_model": float(lm),
                              "s2": s2, "sig2_net": sg2, "snr": float(np.sqrt(s2 / (sg2 + 1e-9)))}
            lam_model.append(lm); lam_bay.append(lam_m); s2l.append(s2)
        if not lam_model:
            continue
        A_, B_ = np.array(lam_model), np.array(lam_bay)
        res["T1b"]["k%d" % k] = {
            "per_joint": rows,
            "mae": float(np.mean(np.abs(A_ - B_))),
            "corr": float(np.corrcoef(A_, B_)[0, 1]) if len(A_) > 2 else None,
            "mean_lam_model": float(A_.mean()), "mean_lam_meas": float(B_.mean()),
            "mean_s2": float(np.mean(s2l)),
            "frac_lam_lt_half": float(np.mean(A_ < 0.5))}
    if res["T1b"]:
        print("== T1b 网络 sigma 直接检验")
        for kk, v in res["T1b"].items():
            print("  %-5s lam_net %.3f  lam_meas %.3f  MAE %.3f  corr %.3f  s2 %.1f"
                  % (kk, v["mean_lam_model"], v["mean_lam_meas"], v["mae"],
                     v["corr"] or float("nan"), v["mean_s2"]))

    # ---------------- T3b 由 A+g/k 律反推所需读出区域数 ----------------
    res["T3b"] = {}
    tar = np.array([0.090, 0.080, 0.070, 0.060, 0.055, 0.050])
    for jn, v in res["T3"].items():
        A, g = v["A"], v["g_lin"]
        row = {}
        for t in tar:
            t2 = (t * J2.DIAG) ** 2                  # 目标误差(归一化) -> px^2
            row["%.3f" % t] = (float(g / (t2 - A)) if t2 > A > -1e9 else None)
        res["T3b"][jn] = {"A": A, "g": g, "k_req": row,
                          "A_px": float(np.sqrt(max(A, 0.0))),
                          "reach_floor_err": float(np.sqrt(max(A, 0.0)) / J2.DIAG)}
        print("  k_req %-7s 渐进下限 %.1f px (err %.4f)" % (jn, res["T3b"][jn]["A_px"],
                                                          res["T3b"][jn]["reach_floor_err"]))
    # 全局（14 关节平均）律
    ksall = ks
    e2g = []
    for k in ksall:
        P = Z["p%d" % k]
        eg = [np.mean((P[ok[:, j], j] - GT[ok[:, j], j]) ** 2) for j in range(NJ)]
        e2g.append(float(np.mean(eg)))
    e2g = np.array(e2g)
    xg = 1.0 / np.array(ksall, float)
    Ag = np.vstack([np.ones_like(xg), xg]).T
    cg, *_ = np.linalg.lstsq(Ag, e2g, rcond=None)
    res["T3_global"] = {"ks": ksall, "e2": e2g.tolist(),
                        "A": float(cg[0]), "g": float(cg[1]),
                        "rmse_rel": float(np.sqrt(np.mean((Ag @ cg - e2g) ** 2)) / e2g.mean()),
                        "A_px": float(np.sqrt(max(cg[0], 0.0))),
                        "g_px2": float(cg[1])}
    print("== T3 全局律 err^2 = %.2f + %.2f/k  (1/k=100%% 时为 %.2f px -> 渐进下限 %.2f px, 相对残差 %.3f)"
          % (cg[0], cg[1], np.sqrt(cg[0] + cg[1]), np.sqrt(max(cg[0], 0.0)),
             res["T3_global"]["rmse_rel"]))


    # 摘要
    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as _f:
        json.dump(res, _f, indent=1, ensure_ascii=False, default=float)
    print("== T1 收缩（lam 实测 vs 无偏预测 vs 含偏置预测）")
    for kk, v in res["T1"].items():
        print("  %-5s lam_meas %.3f bayes %.3f bias %.3f | MAE bayes %.3f bias %.3f | lam*<.5 占 %.2f"
              % (kk, v["mean_lam_meas"], v["mean_lam_bayes"], v["mean_lam_bias"],
                 v["mae_bayes"], v["mae_bias"], v["fail_half_frac"]))
    print("== T3 预测律（相对 RMSE）")
    for jn, v in res["T3"].items():
        print("  %-7s lin %.3f  sat %.3f  A=%.4f g=%.4f  b2=%.4f"
              % (jn, v["rmse_rel_lin"], v["rmse_rel_sat"], v["A"], v["g_lin"], v["sat"]["b2"]))
    print("== T4 远端分解")
    for jn, v in res["T4"].items():
        print("  %-7s err %.4f parent %.4f bone %.4f cos %.2f corr %.2f"
              % (jn, v["err_j"], v["err_parent"], v["err_bone"], v["cos_parent_bone"], v["corr"]))
    print("saved", a.out)


if __name__ == "__main__":
    main()

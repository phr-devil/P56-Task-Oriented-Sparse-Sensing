# -*- coding: utf-8 -*-
"""R58 | 网格接触正演模型（Mesh Contact Rendering, MCR）与真实压力场的一致性

假设: 压力 ∝ 体表与床面的接近程度，沿垂直轴按指数核加权，投影到传感器网格。
待拟合的只有**全局几何标定**（每米的格子数、平移、旋转、接触核宽度），不含任何姿态相关参数。
若该模型能解释真实压力场，则它是一个可微、与姿态因果相连的正演模型，可用于约束逆问题。

输出 r56_out/MCR.json: 每配置 Pearson r、最优标定参数、与 14 高斯斑基线（0.2389）对比
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "_DATA_STAGING", "R58", "bedpress_j3d.npz")
OUTR = os.path.join(ROOT, "_evidence", "r56_out")
H, W = 26, 64


def splat(u, v, w, H=H, W=W):
    """双线性投放，u 为列坐标，v 为行坐标。"""
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)
    du, dv = u - u0, v - v0
    out = np.zeros(H * W)
    flat = out.reshape(-1)
    for ou, ov, ww in ((0, 0, (1 - du) * (1 - dv)), (1, 0, du * (1 - dv)),
                       (0, 1, (1 - du) * dv), (1, 1, du * dv)):
        uu, vv = u0 + ou, v0 + ov
        m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        idx = vv * W + uu
        np.add.at(flat, idx[m], (w * ww)[m])
    return out.reshape(H, W)


def blur(a, s):
    if s <= 0:
        return a
    r = int(np.ceil(3 * s))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / s) ** 2)
    k /= k.sum()
    b = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 1, a)
    return np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 0, b)


def predict(V, par):
    """V (n,6890,3) -> 预测压力 (n,H,W)"""
    sx, tx, ty, rot, tau, sig = par
    c, s = np.cos(rot), np.sin(rot)
    out = np.zeros((len(V), H, W))
    for i in range(len(V)):
        v = V[i]
        x, y, z = v[:, 0], v[:, 1], v[:, 2]
        zmin = np.percentile(z, 1.0)
        w = np.exp(-(z - zmin) / tau)
        w = w / max(w.sum(), 1e-9)
        xr = c * (x - np.median(x)) - s * (y - np.median(y))
        yr = s * (x - np.median(x)) + c * (y - np.median(y))
        u = W / 2 + tx + sx * xr
        ww = H / 2 + ty + sx * yr
        out[i] = blur(splat(u, ww, w), sig)
    return out


def pcorr(A, B):
    a = A.reshape(len(A), -1)
    b = B.reshape(len(B), -1)
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    num = (a * b).sum(1)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-12
    return num / den


def main():
    z = np.load(SRC)
    V, P = z["V"].astype(np.float64), z["P"].astype(np.float32)
    n = len(V)
    idx = np.arange(n)
    tr_i, te_i = idx[: n // 3], idx[n // 3:]        # 1/3 拟合标定，2/3 报告

    best = None
    # 粗搜：每米格子数由体长 1.72 m 对 64 列 -> ~7-40 格/米
    for sx in (6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32):
        for tx in (-12, -6, 0, 6, 12):
            for ty in (-8, -4, 0, 4, 8):
                par = (sx, tx, ty, 0.0, 0.03, 1.0)
                r = float(np.mean(pcorr(predict(V[tr_i], par), P[tr_i])))
                if best is None or r > best[0]:
                    best = (r, par)
    print("coarse best r=%.4f par=%s" % (best[0], best[1]), flush=True)

    # 细搜：tau / sigma / rot
    r0, par0 = best
    for tau in (0.015, 0.025, 0.04, 0.06, 0.09, 0.14, 0.2):
        for sig in (0.0, 0.8, 1.5, 2.5, 4.0):
            for rot in (-0.3, -0.15, 0.0, 0.15, 0.3):
                par = (par0[0], par0[1], par0[2], rot, tau, sig)
                r = float(np.mean(pcorr(predict(V[tr_i], par), P[tr_i])))
                if r > r0:
                    r0, par0 = r, par
    print("fine best r=%.4f par=%s" % (r0, par0), flush=True)

    # 精修 sx/tx/ty
    for _ in range(2):
        for dsx in (-1, -0.5, 0.5, 1):
            for dtx in (-2, -1, 1, 2):
                for dty in (-2, -1, 1, 2):
                    par = (par0[0] + dsx, par0[1] + dtx, par0[2] + dty, par0[3], par0[4], par0[5])
                    r = float(np.mean(pcorr(predict(V[tr_i], par), P[tr_i])))
                    if r > r0:
                        r0, par0 = r, par
    print("refined r=%.4f par=%s" % (r0, par0), flush=True)

    pred = predict(V, par0)
    r_all = pcorr(pred, P)
    r_te = pcorr(pred[te_i], P[te_i])
    # 逐配置归一化后的 L1（压力按各自最大值归一）
    pn = pred / (pred.max((1, 2), keepdims=True) + 1e-9)
    Pn = P / (P.max((1, 2), keepdims=True) + 1e-9)
    l1 = np.abs(pn - Pn).mean((1, 2))

    out = {"model": "MCR (mesh contact rendering, 6 全局标定参数)",
           "n": int(n), "n_calib": int(len(tr_i)), "n_test": int(len(te_i)),
           "best_par": {"grid_per_m": round(float(par0[0]), 3), "off_u": round(float(par0[1]), 2),
                        "off_v": round(float(par0[2]), 2), "rot": round(float(par0[3]), 3),
                        "tau": round(float(par0[4]), 4), "sigma": round(float(par0[5]), 2)},
           "pearson_test_mean": round(float(r_te.mean()), 4),
           "pearson_test_med": round(float(np.median(r_te)), 4),
           "pearson_test_p10": round(float(np.percentile(r_te, 10)), 4),
           "pearson_test_p90": round(float(np.percentile(r_te, 90)), 4),
           "pearson_all_mean": round(float(r_all.mean()), 4),
           "normL1_test_mean": round(float(l1[te_i].mean()), 4),
           "baseline_gauss14_r": 0.2389}
    with open(os.path.join(OUTR, "MCR.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    np.savez_compressed(os.path.join(ROOT, "_DATA_STAGING", "R58", "mcr_pred.npz"),
                        pred=pred.astype(np.float32), par=np.array(par0))


if __name__ == "__main__":
    main()

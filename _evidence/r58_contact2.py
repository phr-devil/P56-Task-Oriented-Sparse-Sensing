# -*- coding: utf-8 -*-
"""R58 | MCR-v2：按身体部位分解的接触正演（线性最小二乘拟合部位载荷）

物理形式：  P_sensor = Σ_{p=1..24} g_p · Splat(接触权重 of part p)
  - 接触权重由网格顶点到床面的接近度给出（指数核），几何标定沿用 MCR-v1
  - g_p 为各部位等效载荷（非负），**唯一自由参数 24 个**，在标定集上用 NNLS 全局拟合
  - 不含任何与具体姿态相关的参数 ⇒ 可作为逆问题的可微前向模型

对比：MCR-v1（无部位载荷，r=0.4704）、14 高斯斑基线（r=0.2389）
输出 r56_out/MCR2.json，参数存 _DATA_STAGING/R58/mcr2.npz
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r58_smpl as S  # noqa: E402
from r58_contact import splat, blur, pcorr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "_DATA_STAGING", "R58", "bedpress_j3d.npz")
OUTD = os.path.join(ROOT, "_DATA_STAGING", "R58")
OUTR = os.path.join(ROOT, "_evidence", "r56_out")
H, W = 26, 64


def part_maps(V, part, par, tau=0.06, sig=2.0):
    """V (n,6890,3) -> (n,24,H,W) 每部位接触图"""
    sx, tx, ty, rot, _, _ = par
    c, s = np.cos(rot), np.sin(rot)
    n = len(V)
    out = np.zeros((n, 24, H, W), np.float32)
    for i in range(n):
        v = V[i]
        x, y, z = v[:, 0], v[:, 1], v[:, 2]
        zmin = np.percentile(z, 1.0)
        w = np.exp(-(z - zmin) / tau)
        xr = c * (x - np.median(x)) - s * (y - np.median(y))
        yr = s * (x - np.median(x)) + c * (y - np.median(y))
        u = W / 2 + tx + sx * xr
        vv = H / 2 + ty + sx * yr
        for p in range(24):
            m = part == p
            if not m.any():
                continue
            out[i, p] = blur(splat(u[m], vv[m], w[m]), sig)
    return out


def nnls(A, b, iters=400, lr=0.05):
    """简单的乘性更新（非负最小二乘），避免引入 scipy 依赖问题。"""
    g = np.ones(A.shape[1], np.float64) * 0.01
    AtA = A.T @ A
    Atb = A.T @ b
    for _ in range(iters):
        grad = AtA @ g - Atb
        g = np.maximum(g - lr * grad / (np.diag(AtA).max() + 1e-9), 0)
    return g


def main():
    z = np.load(SRC)
    V, P = z["V"].astype(np.float64), z["P"].astype(np.float64)
    n = len(V)
    M = S.get("m")
    part = M.part_of_vertex()
    # 用 v1 拟合出的几何参数（唯一全局标定），tau/sigma 取更物理的值
    par = np.array([29.5, 11.0, -1.0, 0.3, 0.06, 2.0])
    Cm = part_maps(V, part, par, tau=par[4], sig=par[5])
    print("part maps", Cm.shape, "mass per part",
          np.round(Cm.sum((0, 2, 3)) / Cm.sum() * 100, 2), flush=True)

    idx = np.arange(n); tr, te = idx[: n // 3], idx[n // 3:]
    A = Cm[tr].reshape(len(tr), 24, -1).transpose(0, 2, 1).reshape(-1, 24)
    b = P[tr].reshape(-1)
    # 逐像素归一化，避免整体幅值主导
    scale = b.mean() + 1e-9
    g = nnls(A / scale, b / scale) * scale
    print("part loads", np.round(g, 4), flush=True)

    pred = np.einsum("nphw,p->nhw", Cm, g)
    r = pcorr(pred, P)
    pn = pred / (pred.max((1, 2), keepdims=True) + 1e-9)
    Pn = P / (P.max((1, 2), keepdims=True) + 1e-9)
    l1 = np.abs(pn - Pn).mean((1, 2))
    r2 = 1 - ((pred - P) ** 2).sum((1, 2)) / (((P - P.mean((1, 2), keepdims=True)) ** 2).sum((1, 2)) + 1e-9)
    out = {"model": "MCR-v2 (24 per-part equivalent loads, NNLS)",
           "n": int(n), "n_calib": int(len(tr)), "n_test": int(len(te)),
           "geom_par": {"grid_per_m": 29.5, "off_u": 11.0, "off_v": -1.0, "rot": 0.3,
                        "tau": 0.06, "sigma": 2.0},
           "part_loads": [round(float(x), 4) for x in g],
           "pearson_test_mean": round(float(r[te].mean()), 4),
           "pearson_test_med": round(float(np.median(r[te])), 4),
           "pearson_medoid_parts": {
               "top5": [int(i) for i in np.argsort(-g)[:5]],
               "names": [S.JOINTS[int(i)] for i in np.argsort(-g)[:5]]},
           "R2_test_mean": round(float(r2[te].mean()), 4),
           "normL1_test_mean": round(float(l1[te].mean()), 4),
           "vs_v1_r": 0.4704, "vs_gauss14_r": 0.2389}
    with open(os.path.join(OUTR, "MCR2.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(OUTD, "mcr2.npz"), g=g, par=par, Cm=Cm[te].astype(np.float32))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

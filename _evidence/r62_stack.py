# -*- coding: utf-8 -*-
"""R62-C | 可部署栈的组合检验：折外后验收缩 + 外层 OOF σ 标定能否叠加

两个"不重训、不加参数"的推理期算子：
  (1) 后验收缩  y' = prior + lambda * (y - prior)，lambda 在**其余折**上逐关节拟合（严格折外）；
  (2) σ 尺度标定 σ' = a * σ，a 在**外层训练集内层 OOF** 上拟合（CALIB_f0.json）。

本脚本回答一个此前没测的问题：二者叠加后
  - 点估计误差是否仍是"收缩后"的水平（收缩不应被标定破坏）；
  - 覆盖率是否仍接近名义值（收缩降低误差但不动 σ，故会过度覆盖 → 需要给出重新标定的 a*）。

诚实边界：a 来自 CALIB_f0（fold0 内层 OOF），与 fold0 的 lambda（来自其余折）来源不同、
互不接触测试集，但**不是同一个标定流程**；a* 是在测试集上求解的，只作诊断，不作可部署声明。
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r55_data as D  # noqa: E402
import r56_lib as L  # noqa: E402
import r63_japi3 as J3  # noqa: E402
from r55_data import NJ, joint_err  # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KS = [1, 2, 4, 10, 20, 36, 72]
# 二维（归一化单位）→ 像素的经验尺度，用于与 CALIB 的像素口径对齐
SQ = {50: 0.6745, 80: 1.2816, 95: 1.96}


def pk(z, k):
    for key in ("pk%d" % k, "p%d" % k, "k%d" % k):
        if key in z.files:
            return z[key].astype(np.float64)
    return None


def sk(z, k):
    for key in ("ps%d" % k, "s%d" % k):
        if key in z.files:
            return z[key].astype(np.float64)
    return None


def fit_lambda(P, gt, prior, vis, grid):
    lam = np.ones(NJ)
    base = prior[None] - gt
    dev = P - prior[None]
    for j in range(NJ):
        m = vis[:, j] > 0
        if m.sum() < 20:
            continue
        b, d = base[m, j], dev[m, j]
        best = (1e18, 1.0)
        for x in grid:
            e = np.linalg.norm(b + x * d, axis=-1).mean()
            if e < best[0]:
                best = (e, x)
        lam[j] = best[1]
    return lam


def cov95(P, gt, vis, sig_px):
    """逐关节各向同性覆盖率：||e|| <= z95 * sigma。返回 (cov50, cov80, cov95)。"""
    out = []
    for z in (0.6745, 1.2816, 1.96):
        hit, n = 0.0, 0.0
        for j in range(NJ):
            m = vis[:, j] > 0
            if m.sum() == 0:
                continue
            e = np.linalg.norm(P[m, j] - gt[m, j], axis=-1)
            s = sig_px[m, j]
            hit += float((e <= z * s).sum())
            n += float(m.sum())
        out.append(hit / max(n, 1.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="pred_m_f*s0.npz")
    ap.add_argument("--calib", default="CALIB_f0.json")
    ap.add_argument("--diag", default="DIAG.npy")
    ap.add_argument("--out", default="STACK.json")
    ap.add_argument("--lo", type=float, default=0.0)
    ap.add_argument("--hi", type=float, default=2.0)
    ap.add_argument("--n", type=int, default=41)
    a = ap.parse_args()

    ds = L.Data()
    grid = np.linspace(a.lo, a.hi, a.n)
    files = sorted(glob.glob(os.path.join(DEST, a.pattern)))
    print("folds:", [os.path.basename(f) for f in files])
    data = {}
    for f in files:
        z = np.load(f)
        data[os.path.basename(f)[5:-4]] = {"te": z["te"], "z": z,
                                           "prior": z["prior"].astype(np.float64) * J3.DIAG}
    tags = sorted(data)

    cal = json.load(open(os.path.join(DEST, a.calib), encoding="utf-8"))
    res = {"pattern": a.pattern, "calib": a.calib, "folds": tags, "budget": {}}

    for k in KS:
        rows = []
        for tg in tags:
            d = data[tg]
            P = pk(d["z"], k)
            S = sk(d["z"], k)
            if P is None or S is None:
                continue
            te = d["te"]
            gt, vis = ds.J[te], ds.V[te]
            pr = d["prior"]
            others = [t for t in tags if t != tg]
            Ps = np.concatenate([pk(data[t]["z"], k) for t in others])
            gs = np.concatenate([ds.J[data[t]["te"]] for t in others])
            vs = np.concatenate([ds.V[data[t]["te"]] for t in others])
            lam = fit_lambda(Ps, gs, pr, vs, grid)
            Y = pr[None] + lam[None, :, None] * (P - pr[None])
            sig = np.exp(0.5 * S) * float(J3.DIAG)      # (n,NJ,2) 像素
            sig = sig.mean(-1)                          # 各向同性化，与 r62_calib 一致
            rows.append({"tag": tg, "lam": lam, "P": P, "Y": Y, "sig": sig,
                         "gt": gt, "vis": vis})
        if not rows:
            continue
        ck = cal["budget"]["k%d" % k]
        aa = float(ck["a"])
        # 像素口径：CALIB 的误差是像素，这里的 gt/P 是归一化单位 → 用 DIAG 换算
        diag = np.asarray(J3.DIAG, dtype=np.float64)
        px = float(np.mean(diag))
        e_raw = float(np.mean([np.nanmean(joint_err(r["P"], r["gt"], r["vis"])) for r in rows]))
        e_shr = float(np.mean([np.nanmean(joint_err(r["Y"], r["gt"], r["vis"])) for r in rows]))

        def pooled(key):
            P = np.concatenate([r[key] for r in rows])
            g = np.concatenate([r["gt"] for r in rows])
            v = np.concatenate([r["vis"] for r in rows])
            s = np.concatenate([r["sig"] for r in rows])
            return P, g, v, s

        P0, g0, v0, s0 = pooled("P")
        Y0, _, _, _ = pooled("Y")
        # 覆盖率：σ 为归一化单位；缩放 a 由像素口径拟合，直接作用在 σ 上（尺度不变）
        c_raw = cov95(P0, g0, v0, s0)
        c_cal = cov95(P0, g0, v0, aa * s0)
        c_shr = cov95(Y0, g0, v0, aa * s0)
        # 诊断：让收缩后的 cov95 命中的 a*
        lo, hi = 1.0, 6.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if cov95(Y0, g0, v0, mid * s0)[2] < 0.95:
                lo = mid
            else:
                hi = mid
        a_star = 0.5 * (lo + hi)
        res["budget"]["k%d" % k] = {
            "err_raw": e_raw, "err_shrunk": e_shr,
            "shrunk_pct": (e_shr / e_raw - 1) * 100,
            "a_oof": aa, "lambda_mean": float(np.mean([r["lam"].mean() for r in rows])),
            "cov_raw_uncal": [round(x, 4) for x in c_raw],
            "cov_raw_cal": [round(x, 4) for x in c_cal],
            "cov_shrunk_cal": [round(x, 4) for x in c_shr],
            "a_star_for_shrunk": float(a_star),
            "px_scale": px}
        print("  k=%-3d err %.5f -> %.5f (%+.2f%%) | cov95 raw %.3f, cal %.3f, shrunk+cal %.3f"
              " | a=%.2f a*=%.2f" % (k, e_raw, e_shr, (e_shr / e_raw - 1) * 100,
                                     c_raw[2], c_cal[2], c_shr[2], aa, a_star), flush=True)

    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()

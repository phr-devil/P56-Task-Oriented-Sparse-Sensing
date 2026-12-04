"""R22 / R22C：机制归因。

三个问题，每个都是对 R22A 结果的一种解释或反驳：

M1 质量的集中度是否等于误差的集中度？
   R21B 报"有效区数 2.18–2.4"（基于**均值**份额的逆 Simpson 指数），据此会预期
   "读 3–6 个区就够"。但 M4a 是**逐区等权的尾部**量。若尾部集中度远低于均值集中度，
   聚焦的天花板就远低于 R21B 暗示的水平。这里把三种集中度并列：
     均值份额 / q90 份额 / q99.9 份额，各算逆 Simpson 有效区数。

M2 解码器错配有多大？
   R22A 里 base_region1_affine 的 M4a 略好于 raw（0.1535 vs 0.1543），M2 却明显更差
   （0.0588 vs 0.0396）——最小二乘优化 L2、评价用 L1。这里做一个稳健收缩探针
   a → a/(1+κ·cv_f)，κ ∈ {0,0.25,0.5,1.0}，检验"是否需要收缩斜率"。
   注：L1 最优斜率在对称残差下与最小残差 SD 同解，故 LS 已是 L1 的近似解；
       本项检验的是**是否需要额外收缩**，不是"是否该用 L1"。

M3 测量结构：区域聚合（一个通道覆盖两个区）值不值？
   Np=36 固定：Nc=18（每区 2 点）vs Nc=9（每通道 2 个区、共 4 点）。
   聚合臂无法分离两个区，只能按训练侧先验份额拆分——这本身就是聚合的代价，
   所以按"比例拆分"实现是它的**最好情形**（不给它额外的跨区协方差信息）。

只读；不写 56-data；不改生产代码。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "p_b"))

import exp_core as EC          # noqa: E402
import protocol as P           # noqa: E402
import r19_a0 as A0            # noqa: E402
from r22_mde import (accum_subject, merge, q_region, DMAX, MIN_WIN,
                     fit_affine)  # noqa: E402


def inv_simpson(v):
    v = np.asarray(v, float)
    v = v / max(v.sum(), 1e-15)
    return float(1.0 / max((v * v).sum(), 1e-15))


def l1_of(Rt_by, Rh_by):
    parts = []
    for j in Rt_by:
        a, b, ok = A0._cs(Rt_by[j], Rh_by[j])
        if a.shape[1]:
            parts.append(np.abs(b - a))
    return float(np.hstack(parts).mean()) if parts else float("nan")


def main() -> int:
    t0 = time.time()
    act, region_pos, ns, na = EC.load_geom()
    stats = [accum_subject(s, act, region_pos) for s in range(ns)]
    tot = merge(stats)
    N = tot["N"]
    mean = np.array([tot["Sy"][r] / N for r in range(18)])
    q90 = q_region(tot, 0.90)
    q999 = q_region(tot, 0.999)

    M1 = {"mean_share": [float(v) for v in (mean / mean.sum())],
          "q90_share": [float(v) for v in (q90 / q90.sum())],
          "q999_share": [float(v) for v in (q999 / q999.sum())],
          "eff_regions_mean": inv_simpson(mean),
          "eff_regions_q90": inv_simpson(q90),
          "eff_regions_q999": inv_simpson(q999),
          "top6_mean": float(np.sort(mean / mean.sum())[::-1][:6].sum()),
          "top6_q90": float(np.sort(q90 / q90.sum())[::-1][:6].sum()),
          "top9_q90": float(np.sort(q90 / q90.sum())[::-1][:9].sum()),
          "rank_order_mean": np.argsort(-mean).tolist(),
          "rank_order_q90": np.argsort(-q90).tolist()}
    print("=== M1 集中度 ===")
    print(f"  有效区数（逆 Simpson）：均值 {M1['eff_regions_mean']:.2f} | "
          f"q90 {M1['eff_regions_q90']:.2f} | q99.9 {M1['eff_regions_q999']:.2f}")
    print(f"  top-6 份额：均值 {M1['top6_mean']:.3f} | q90 {M1['top6_q90']:.3f} | "
          f"q90 的 top-9 {M1['top9_q90']:.3f}")

    rows = {}
    for s in range(ns):
        tr = [t for t in range(ns) if t != s]
        tt = merge([stats[t] for t in tr])
        recs = []
        for j, xa, _ in EC.iter_subject(s, act):
            W = xa.shape[1] - DMAX
            if W < MIN_WIN:
                continue
            recs.append((j, P.region_mass(xa, region_pos)[:, :W],
                         np.maximum(xa, 0.0).astype(np.float64)[:, :W]))
        if not recs:
            continue
        a, b, pick = fit_affine(tt, region_pos, 1)
        NT = tt["N"]
        fbar = np.array([tt["Sx"][r][pick[r]].sum() / NT for r in range(18)])
        sff = np.array([tt["Sxx"][r][np.ix_(pick[r], pick[r])].sum() / NT
                        for r in range(18)])
        cv = np.sqrt(np.maximum(sff - fbar ** 2, 1e-12)) / np.maximum(fbar, 1e-9)

        def run(a_vec, Ffun):
            Rt_by, Rh_by = {}, {}
            for j, Rt, X in recs:
                F = Ffun(X, Rt.shape[1])
                Rt_by[j] = Rt
                Rh_by[j] = np.maximum(a_vec[:, None] * F + b[:, None], 0.0)
            return {"M4a": A0.m4a_of(Rt_by, Rh_by)["M4a"], "M2": l1_of(Rt_by, Rh_by)}

        def F_sep(X, W):
            F = np.empty((18, W))
            for r in range(18):
                F[r] = X[region_pos[r][pick[r]], :].sum(axis=0)
            return F

        for kappa in (0.0, 0.25, 0.5, 1.0):
            rows.setdefault(f"M2_shrink_{kappa}", []).append(run(a / (1 + kappa * cv), F_sep))

        # M3：聚合臂（Nc=9，每通道 2 个区 × 2 个点）
        pick2 = [np.argsort(-tt["Sx"][r])[:2] for r in range(18)]
        prior = q90 / q90.sum()
        pair = [(g, g + 9) for g in range(9)]

        def run_agg(prop=True):
            Rt_by, Rh_by = {}, {}
            for j, Rt, X in recs:
                W = Rt.shape[1]
                Fg = np.empty((9, W))
                for g, (r1, r2) in enumerate(pair):
                    Fg[g] = (X[region_pos[r1][pick2[r1]], :].sum(axis=0)
                             + X[region_pos[r2][pick2[r2]], :].sum(axis=0))
                Rh = np.zeros((18, W))
                for g, (r1, r2) in enumerate(pair):
                    wsum = prior[r1] + prior[r2]
                    Rh[r1] = Fg[g] * (prior[r1] / wsum)
                    Rh[r2] = Fg[g] * (prior[r2] / wsum)
                Rt_by[j] = Rt; Rh_by[j] = Rh
            return {"M4a": A0.m4a_of(Rt_by, Rh_by)["M4a"], "M2": l1_of(Rt_by, Rh_by)}

        def run_sep2():
            a2 = np.zeros(18); b2 = np.zeros(18)
            for r in range(18):
                o = pick2[r]
                s2 = tt["Sxx"][r][np.ix_(o, o)].sum()
                f2 = tt["Sx"][r][o].sum()
                y2 = tt["Sxy"][r][o].sum()
                sy = tt["Sy"][r]
                try:
                    sol = np.linalg.solve(np.array([[s2, f2], [f2, NT]]),
                                          np.array([y2, sy]))
                    a2[r], b2[r] = sol
                except np.linalg.LinAlgError:
                    a2[r], b2[r] = 0.0, sy / NT
            Rt_by, Rh_by = {}, {}
            for j, Rt, X in recs:
                W = Rt.shape[1]
                F = np.empty((18, W))
                for r in range(18):
                    F[r] = X[region_pos[r][pick2[r]], :].sum(axis=0)
                Rt_by[j] = Rt
                Rh_by[j] = np.maximum(a2[:, None] * F + b2[:, None], 0.0)
            return {"M4a": A0.m4a_of(Rt_by, Rh_by)["M4a"], "M2": l1_of(Rt_by, Rh_by)}

        rows.setdefault("M3_agg9_Np36", []).append(run_agg())
        rows.setdefault("M3_sep18_Np36", []).append(run_sep2())
        print(f"  [fold {s:2d}] agg9={rows['M3_agg9_Np36'][-1]['M4a']:.4f} "
              f"sep18={rows['M3_sep18_Np36'][-1]['M4a']:.4f} {time.time()-t0:.0f}s",
              flush=True)

    M2M3 = {}
    for tag, v in rows.items():
        arr = np.array([x["M4a"] for x in v], float)
        M2M3[tag] = {"M4a": float(arr.mean()),
                     "se": float(arr.std(ddof=1) / np.sqrt(arr.size)),
                     "M2": float(np.mean([x["M2"] for x in v])),
                     "per_fold": arr.tolist()}
    print("\n=== M2 / M3 ===")
    for tag, v in sorted(M2M3.items(), key=lambda kv: kv[1]["M4a"]):
        print(f"  {tag:18s} M4a {v['M4a']:.4f} (SE {v['se']:.4f})  M2 {v['M2']:.4f}")

    # 配对检验：agg9 vs sep18
    d = np.array(M2M3["M3_sep18_Np36"]["per_fold"]) - np.array(M2M3["M3_agg9_Np36"]["per_fold"])
    tval = float(d.mean() / (d.std(ddof=1) / np.sqrt(d.size)))
    print(f"  [配对] sep18 − agg9 = {d.mean():+.4f}  t={tval:.2f}")

    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "M1_concentration": M1, "M2M3_variants": M2M3,
           "M3_paired_sep_minus_agg": {"delta": float(d.mean()), "t": tval},
           "note_M2": "shrink_* 是稳健收缩探针 a/(1+κ·cv_f)，不是 L1 最优解；"
                      "LS 在对称残差下已近似 L1 最优，故本项检验'是否需要收缩'。"}
    Path(HERE / "R22C_MECH.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

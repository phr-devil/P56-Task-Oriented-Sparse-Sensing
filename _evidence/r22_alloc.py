"""R22 / R22B：等物理节点预算下的非均匀分配 + 预算阶梯（逆设计曲线）。

MDE（R22A）的结论是"覆盖不可放弃"：在**逐区等权尾部**指标下，某个区不被读，
其误差会在该区的尾部帧上全额计入。因此非均匀分配只能在 n_r ≥ 1 的约束下做，
也就是 Np > 18 才开始有自由度。本脚本就测这个自由度值不值得用。

预算模型：P（物理节点）。Np 个 sensel，18 个读出通道（每区 1 路），
  n_r ≥ 1，Σ n_r = Np。区质量估计 ŷ_r = a_r·Σ_{S_r} x_i + b_r（训练侧最小二乘）。
  聚合/求和本身不额外花钱（同区节点共用一个通道），这是 P 与 R 的唯一接口处。

分配规则（全部只用训练侧统计量，不看测试标签）：
  uniform       n_r 尽量均分（余数给均值最大的区）
  prop_mean     n_r ∝ 区质量均值
  prop_tail     n_r ∝ 区质量 q90（尾部集中的区多给点）
  prop_sd       n_r ∝ 区质量标准差（混叠最严重的区多给点）
  wf_mean       水填充：min Σ w_r σ_r²/n_r，w_r = 1/ȳ_r²（相对误差加权）⇒ n_r ∝ ȳ_r 归一化的 σ_r/ȳ_r
  wf_tail       同上，但 w_r = 1/q90_r²

区内选点方式：
  hot           训练侧均值最高的 n_r 个
  disp          贪心最大-最小相关（用区内节点相关矩阵，数据驱动"分散"，不依赖几何）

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
from r22_mde import (accum_subject, merge, q_region, DMAX, MIN_WIN)  # noqa: E402

NP_GRID = [18, 22, 26, 30, 36, 45, 54, 72, 108, 180, 361]


def choose_nodes(tot, region_pos, r, n, mode):
    Sx = tot["Sx"][r]; Sxx = tot["Sxx"][r]
    m = Sx.size
    n = int(min(max(n, 1), m))
    if mode == "hot" or n >= m:
        return np.argsort(-Sx)[:n]
    d = np.sqrt(np.maximum(np.diag(Sxx), 1e-12))
    R = Sxx / np.outer(d, d)
    sel = [int(np.argmax(Sx))]
    while len(sel) < n:
        c = np.abs(R[sel, :]).max(axis=0)
        c[sel] = np.inf
        sel.append(int(np.argmin(c)))
    return np.array(sel, dtype=int)


def alloc_rule(tot, region_pos, Np, rule):
    msz = np.array([len(idx) for idx in region_pos], dtype=float)
    cap = msz.astype(int)
    mean = np.array([tot["Sy"][r] / max(tot["N"], 1.0) for r in range(18)])
    sd = np.array([np.sqrt(max(tot["Syy"][r] / max(tot["N"], 1.0) - mean[r] ** 2, 0.0))
                   for r in range(18)])
    q90 = q_region(tot, 0.90)
    if rule == "uniform":
        w = np.ones(18)
    elif rule == "prop_mean":
        w = mean.copy()
    elif rule == "prop_tail":
        w = q90.copy()
    elif rule == "prop_sd":
        w = sd.copy()
    elif rule == "wf_mean":
        w = np.sqrt(np.maximum(sd ** 2 / np.maximum(mean, 1e-9) ** 2, 0.0))
    elif rule == "wf_tail":
        w = np.sqrt(np.maximum(sd ** 2 / np.maximum(q90, 1e-9) ** 2, 0.0))
    else:
        raise ValueError(rule)
    w = np.maximum(w, 1e-12)
    n = np.ones(18, dtype=int)
    budget = Np - 18
    if budget > 0:
        # 按权重做最大余数法，同时受区内节点数上限约束
        for _ in range(budget):
            free = n < cap
            if not free.any():
                break
            # 水填充的精确边际收益：w/n − w/(n+1) = w/(n(n+1))
            score = np.where(free, w / (n * (n + 1.0)), -np.inf)
            n[int(np.argmax(score))] += 1
    return n


def main() -> int:
    t0 = time.time()
    act, region_pos, ns, na = EC.load_geom()
    print("[1] 充分统计量 ...", flush=True)
    stats = [accum_subject(s, act, region_pos) for s in range(ns)]
    print(f"    {time.time()-t0:.0f}s", flush=True)

    RULES = ["uniform", "prop_mean", "prop_tail", "prop_sd", "wf_mean", "wf_tail"]
    res = {}
    alloc_trace = {}
    for s in range(ns):
        tr = [t for t in range(ns) if t != s]
        tot = merge([stats[t] for t in tr])
        recs = []
        for j, xa, _ in EC.iter_subject(s, act):
            W = xa.shape[1] - DMAX
            if W < MIN_WIN:
                continue
            recs.append((j, P.region_mass(xa, region_pos)[:, :W],
                         np.maximum(xa, 0.0).astype(np.float64)[:, :W]))
        if not recs:
            continue
        for Np in NP_GRID:
            for rule in RULES:
                nvec = alloc_rule(tot, region_pos, Np, rule)
                if s == 0:
                    alloc_trace.setdefault(f"{rule}|{Np}", nvec.tolist())
                for inmode in ("hot", "disp"):
                    a = np.zeros(18); b = np.zeros(18); picks = []
                    N = tot["N"]
                    for r in range(18):
                        o = choose_nodes(tot, region_pos, r, nvec[r], inmode)
                        picks.append(o)
                        sff = tot["Sxx"][r][np.ix_(o, o)].sum()
                        sf = tot["Sx"][r][o].sum()
                        sfy = tot["Sxy"][r][o].sum()
                        sy = tot["Sy"][r]
                        M = np.array([[sff, sf], [sf, N]])
                        v = np.array([sfy, sy])
                        try:
                            sol = np.linalg.solve(M, v); a[r], b[r] = sol
                        except np.linalg.LinAlgError:
                            a[r], b[r] = 0.0, sy / max(N, 1.0)
                    Rt_by, Rh_by = {}, {}
                    for j, Rt, X in recs:
                        F = np.empty((18, Rt.shape[1]))
                        for r in range(18):
                            F[r] = X[region_pos[r][picks[r]], :].sum(axis=0)
                        Rt_by[j] = Rt
                        Rh_by[j] = np.maximum(a[:, None] * F + b[:, None], 0.0)
                    out = A0.m4a_of(Rt_by, Rh_by)
                    ll = []
                    for j in Rt_by:
                        aa, bb, okk = A0._cs(Rt_by[j], Rh_by[j])
                        if aa.shape[1]:
                            ll.append(np.abs(bb - aa))
                    key = f"{rule}|{Np}|{inmode}"
                    res.setdefault(key, []).append(
                        (out["M4a"], float(np.hstack(ll).mean()) if ll else np.nan))
        print(f"  [fold {s:2d}] {time.time()-t0:.0f}s", flush=True)

    agg = {}
    for key, v in res.items():
        arr = np.array(v, float)
        agg[key] = {"M4a": float(arr[:, 0].mean()),
                    "se": float(arr[:, 0].std(ddof=1) / np.sqrt(arr.shape[0])),
                    "M2": float(np.nanmean(arr[:, 1])),
                    "n_folds": int(arr.shape[0])}
    base18 = agg["uniform|18|hot"]["M4a"]
    for key in agg:
        agg[key]["rel_vs_uniform18"] = float((base18 - agg[key]["M4a"]) / base18)

    # 逆设计曲线：每个 Np 的最优规则
    curve = {}
    for Np in NP_GRID:
        cand = {k: v["M4a"] for k, v in agg.items()
                if k.split("|")[1] == str(Np) and k.split("|")[2] == "hot"}
        best = min(cand, key=lambda x: cand[x])
        curve[Np] = {"best_rule": best.split("|")[0], "M4a": cand[best],
                     "uniform_M4a": agg[f"uniform|{Np}|hot"]["M4a"],
                     "gain_vs_uniform": float((agg[f"uniform|{Np}|hot"]["M4a"] - cand[best])
                                              / agg[f"uniform|{Np}|hot"]["M4a"])}

    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "budget_model": "P（物理节点）+ 18 读出通道（每区 1 路，同区节点共用通道）",
           "window": f"W = n - {DMAX}", "cv": "LOSO 22",
           "np_grid": NP_GRID, "rules": RULES,
           "variants": agg, "inverse_curve": {str(k): v for k, v in curve.items()},
           "alloc_example_subject0": alloc_trace}
    Path(HERE / "R22B_ALLOC.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 逆设计曲线（区内 hot）===")
    print(f"{'Np':>5s} {'best_rule':12s} {'M4a':>7s} {'uniform':>8s} {'gain':>7s}")
    for Np in NP_GRID:
        c = curve[Np]
        print(f"{Np:5d} {c['best_rule']:12s} {c['M4a']:7.4f} "
              f"{c['uniform_M4a']:8.4f} {c['gain_vs_uniform']*100:+6.2f}%")

    print("\n=== 规则 × Np（区内 hot）===")
    print(f"{'rule':10s}" + "".join(f"{n:>8d}" for n in NP_GRID))
    for rule in RULES:
        print(f"{rule:10s}" + "".join(
            f"{agg[f'{rule}|{n}|hot']['M4a']:8.4f}" for n in NP_GRID))
    print("\n=== hot vs disp（Np=36/54）===")
    for n in (36, 54):
        for rule in RULES:
            h = agg[f"{rule}|{n}|hot"]; d = agg[f"{rule}|{n}|disp"]
            print(f"  {rule:10s} Np={n}: M4a hot {h['M4a']:.4f} disp {d['M4a']:.4f} "
                  f"({(h['M4a']-d['M4a'])/h['M4a']*100:+.2f}%) | "
                  f"M2 hot {h['M2']:.4f} disp {d['M2']:.4f} "
                  f"({(h['M2']-d['M2'])/h['M2']*100:+.2f}%)")
    print(f"[done] {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""R23C：原创算法候选 + 机制消融 + 2×2 交互检验。

候选（都满足：部署信息合法、每帧 ≤18 点、训练侧调参）：
  tara_sched   加权 staleness 调度：index_r = (w_r+ρ_r)·σ_r·(1+age_r/τ)
               ——"信息年龄驱动的探索"最直接的实现（按风险加权的到期优先）
  tara_density 贪心密度分配：index(r,n) = (w_r+ρ_r)·σ_r/√(1+n)，每区至多 4 点
               ——"预期功能风险降低量驱动"最直接的实现
  ucb_w        尾部加权乐观项：未读区奖励 = β(w_r+ρ_r)σ_r·18
               ——"功能风险"进入 R22 的 UCB 结构
  trd          尾部导向解码：ŝ ← b + γ(ŝ−b)，γ 由训练侧内层二折选

2×2 交互（用同一批折内的策略，配对到受试者）：
  证据(0/1) × 探索(0/1)
    (0,0) static_bsigma9  固定 σ 排序布局
    (1,0) static_b9       证据排序但自锁（等价于 dyn(μ) 的不动点）
    (0,1) rand_regions9   纯随机轮换
    (1,1) dyn_ucb9        证据 + 乐观探索
  交互项 I = [M(1,1)−M(1,0)] − [M(0,1)−M(0,0)]，I<0 表示超可加。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r23_lib as L          # noqa: E402

GAMMA_GRID = (0.8, 0.9, 1.0, 1.1, 1.2, 1.4)


def static_rh(recs, subsets, a, b):
    Rt_by, Rh_by = {}, {}
    for j, Rt, X in recs:
        Rh = np.repeat(np.asarray(b, float)[:, None], Rt.shape[1], axis=1)
        for r, arr in subsets.items():
            arr = np.asarray(arr, int)
            if arr.size:
                Rh[r] = np.maximum(a[r] * X[arr, :].sum(0) + b[r], 0.0)
        Rt_by[j] = Rt; Rh_by[j] = Rh
    return Rt_by, Rh_by


def score_gamma(Rt_by, Rh_by, b, gammas):
    out = {}
    bb = np.asarray(b, float)[:, None]
    for g in gammas:
        Rh2 = {j: bb + g * (Rh - bb) for j, Rh in Rh_by.items()}
        out[float(g)] = L._score(Rt_by, Rh2)["M4a"]
    return out


def tara_affines(tot, region_pos, kcap=4):
    rank = L.top_nodes(tot, region_pos, kcap)
    aff = {}
    for k in range(1, kcap + 1):
        sub = {r: L.top_nodes(tot, region_pos, k)[r] for r in range(18)}
        aff[k] = L.fit_affine_subset(tot, region_pos, sub)
    return rank, aff


class ProbeMixin:
    def init(self, W):
        self.hist.append(np.zeros(20, dtype=float))   # [0]=帧数 [1]=总点数 [2..19]=各区点数
        return super().init(W)

    def select(self, st, t):
        sel = super().select(st, t)
        h = self.hist[-1]
        h[0] += 1
        for r, arr in sel:
            h[1] += len(arr); h[2 + r] += len(arr)
        return sel


class ProbeFocus(ProbeMixin, L.FocusDynamic):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hist = []


class ProbeTARA(ProbeMixin, L.TARA):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hist = []


def main() -> int:
    t0 = time.time()
    act, region_pos, ns, na, rc = L.geom()
    _ = L.mass_data()
    stats = [L.accum_subject(s, act, region_pos) for s in range(ns)]
    print(f"[0] 预处理 {time.time()-t0:.0f}s", flush=True)

    rows = {}

    def rec(name, val):
        rows.setdefault(name, []).append(val)

    NF = int(os.environ.get("R23_FOLDS", ns))
    for s in range(min(ns, NF)):
        tot = L.merge([stats[t] for t in range(ns) if t != s])
        recs = L.recs_cached(s, region_pos)
        h, sd = L.region_stats(tot)
        n1 = L.top_nodes(tot, region_pos, 1)
        n2 = L.top_nodes(tot, region_pos, 2)
        a1, b1 = L.fit_affine_subset(tot, region_pos, n1)
        a2, b2 = L.fit_affine_subset(tot, region_pos, n2)
        prior = b1.copy(); prior9 = b2.copy()
        rank, aff = tara_affines(tot, region_pos, 4)
        q = L.tail_weights(tot, region_pos, 0.90)
        w_tail = q / max(q.sum(), 1e-9)

        # 参照与 2×2 的四个角
        Rt_by, Rh_by = static_rh(recs, n1, a1, b1)
        rec("r1_affine", L._score(Rt_by, Rh_by))
        rec("dyn_ucb9", L.run(recs, L.FocusDynamic(n2, a2, b2, 9, sd, prior9,
                                                  mode="ucb", beta=0.5, memory=False), tag="ucb"))
        rec("ucb_b1", L.run(recs, L.FocusDynamic(n2, a2, b2, 9, sd, prior9,
                                                mode="ucb", beta=1.0, memory=False), tag="ucb1"))
        sub_b9 = {int(r): n2[int(r)] for r in np.argsort(-prior9)[:9]}
        a9b, b9b = L.fit_affine_subset(tot, region_pos, sub_b9)
        rec("static_b9", L.run(recs, L.StaticRegion(sub_b9, a9b, b9b), tag="sb9"))
        sub_bs = {int(r): n2[int(r)] for r in np.argsort(-(prior9 + 0.5 * sd))[:9]}
        a9s, b9s = L.fit_affine_subset(tot, region_pos, sub_bs)
        rec("static_bsigma9", L.run(recs, L.StaticRegion(sub_bs, a9s, b9s), tag="sbs9"))
        rec("rand_regions9", L.run(recs, L.FocusDynamic(n2, a2, b2, 9, sd, prior9, mode="rand",
                                                        rng=np.random.default_rng(101)), tag="rnd9"))

        # 候选
        for tau in (1.0, 4.0):
            rec(f"tara_sched_tau{int(tau)}",
                L.run(recs, L.FocusDynamic(n2, a2, b2, 9, sd, prior9, mode="tara",
                                           age_tau=tau, age_pow=1.0, memory=False,
                                           w=w_tail, share_term=True), tag="sched"))
        rec("tara_density", L.run(recs, L.TARA(rank, aff, sd, prior, w_tail,
                                               age_tau=240.0, kcap=4), tag="dens"))
        for beta in (1.0, 2.0):
            rec(f"ucb_w_b{int(beta)}", L.run(recs, L.FocusDynamic(
                n2, a2, b2, 9, sd, prior9, mode="ucb_w", beta=beta, memory=False,
                w=w_tail, share_term=True), tag="ucbw"))

        # 分配结构
        pf = ProbeFocus(n2, a2, b2, 9, sd, prior9, mode="tara", age_tau=1.0, age_pow=1.0,
                        memory=False, w=w_tail, share_term=True)
        L.run(recs, pf, tag="probe_f")
        th = np.sum(pf.hist, axis=0)
        rec("_alloc", {"M4a": float("nan"), "M2": float("nan"), "M3": float("nan"),
                       "nodes_per_frame": float(th[1] / max(th[0], 1)),
                       "regions_per_frame": float((th[2:] / max(th[0], 1) > 0.01).sum()),
                       "nodes_per_region": (th[2:] / max(th[0], 1)).round(3).tolist(),
                       "max_nodes_per_frame": 18})

        # TRD：训练侧内层二折选 γ
        keys = [t for t in range(ns) if t != s]
        halves = [keys[0::2], keys[1::2]]
        gs_c = {float(g): [] for g in GAMMA_GRID}
        for i in range(2):
            fitk, evk = halves[1 - i], halves[i]
            tot_in = L.merge([stats[t] for t in fitk])
            n1i = L.top_nodes(tot_in, region_pos, 1)
            a_i, b_i = L.fit_affine_subset(tot_in, region_pos, n1i)
            Rt_in, Rh_in = {}, {}
            for t in evk:
                r_t, h_t = static_rh(L.recs_cached(t, region_pos), n1i, a_i, b_i)
                for j in r_t:
                    Rt_in[t * 100 + j] = r_t[j]; Rh_in[t * 100 + j] = h_t[j]
            sc = score_gamma(Rt_in, Rh_in, b_i, GAMMA_GRID)
            for g in GAMMA_GRID:
                gs_c[float(g)].append(sc[float(g)])
        gmean = {g: float(np.nanmean(v)) for g, v in gs_c.items()}
        gstar = min(gmean, key=lambda g: gmean[g])
        rec("r1_trd", {"M4a": score_gamma(Rt_by, Rh_by, b1, (gstar,))[gstar],
                       "M2": float("nan"), "M3": float("nan"), "max_nodes_per_frame": 18})
        rec("_gamma", {"M4a": float("nan"), "M2": float("nan"), "M3": float("nan"),
                       "gamma_star": gstar, "train_curve": gmean,
                       "max_nodes_per_frame": 18})

        print(f"  [fold {s:2d}] r1={rows['r1_affine'][-1]['M4a']:.4f} "
              f"ucb={rows['dyn_ucb9'][-1]['M4a']:.4f} "
              f"sb9={rows['static_b9'][-1]['M4a']:.4f} sbs9={rows['static_bsigma9'][-1]['M4a']:.4f} "
              f"rnd={rows['rand_regions9'][-1]['M4a']:.4f} "
              f"sch1={rows['tara_sched_tau1'][-1]['M4a']:.4f} "
              f"dens={rows['tara_density'][-1]['M4a']:.4f} "
              f"ucbw2={rows['ucb_w_b2'][-1]['M4a']:.4f} g*={gstar} {time.time()-t0:.0f}s",
              flush=True)

    agg = {}
    NFu = len(rows["r1_affine"])
    for name, lst in rows.items():
        if name == "_gamma":
            agg["gamma_star_counts"] = {str(k): int(sum(1 for r in lst if r["gamma_star"] == k))
                                        for k in GAMMA_GRID}
            agg["gamma_train_curve_mean"] = {str(g): float(np.mean([r["train_curve"][g] for r in lst]))
                                             for g in GAMMA_GRID}
            continue
        if name == "_alloc":
            agg["alloc_structure"] = {
                "nodes_per_frame": float(np.mean([r["nodes_per_frame"] for r in lst])),
                "regions_per_frame": float(np.mean([r["regions_per_frame"] for r in lst])),
                "nodes_per_region": np.mean(np.array([r["nodes_per_region"] for r in lst]), axis=0).round(3).tolist(),
            }
            continue
        d = {"M4a": float(np.nanmean([r["M4a"] for r in lst])),
             "per_fold": [float(r["M4a"]) for r in lst],
             "M2": float(np.nanmean([r["M2"] for r in lst])),
             "M3": float(np.nanmean([r["M3"] for r in lst])),
             "max_nodes_per_frame": int(max(r.get("max_nodes_per_frame", 18) for r in lst))}
        d["se"] = (float(np.std(d["per_fold"], ddof=1) / np.sqrt(len(d["per_fold"])))
                   if NFu > 1 else float("nan"))
        agg[name] = d

    base = np.asarray(agg["r1_affine"]["per_fold"], float)

    def pv(a_name, b_name):
        x = np.asarray(agg[a_name]["per_fold"], float)
        y = np.asarray(agg[b_name]["per_fold"], float)
        dd = y - x
        return {"delta": float(dd.mean()),
                "t": float(dd.mean() / (dd.std(ddof=1) / np.sqrt(dd.size))) if dd.size > 1 else float("nan"),
                "win_folds": int((dd > 0).sum()), "n": int(dd.size),
                "rel": float(dd.mean() / base.mean())}

    for name in list(agg):
        if isinstance(agg[name], dict) and "M4a" in agg[name] and np.isfinite(agg[name]["M4a"]):
            if name != "r1_affine":
                agg[name]["vs_r1"] = pv(name, "r1_affine")
            if name not in ("dyn_ucb9", "ucb_b1"):
                agg[name]["vs_ucb9"] = pv(name, "dyn_ucb9")

    # 2×2 交互（受试者配对）
    M = {k: np.asarray(agg[k]["per_fold"], float) for k in
         ("static_bsigma9", "static_b9", "rand_regions9", "dyn_ucb9")}
    inter = (M["dyn_ucb9"] - M["static_b9"]) - (M["rand_regions9"] - M["static_bsigma9"])
    agg["interaction_2x2"] = {
        "cells": {"evi0_exp0": float(M["static_bsigma9"].mean()),
                  "evi1_exp0": float(M["static_b9"].mean()),
                  "evi0_exp1": float(M["rand_regions9"].mean()),
                  "evi1_exp1": float(M["dyn_ucb9"].mean())},
        "effect_evidence_at_exp0": float((M["static_b9"] - M["static_bsigma9"]).mean()),
        "effect_evidence_at_exp1": float((M["dyn_ucb9"] - M["rand_regions9"]).mean()),
        "interaction": float(inter.mean()),
        "interaction_t": float(inter.mean() / (inter.std(ddof=1) / np.sqrt(inter.size))) if inter.size > 1 else float("nan"),
        "interaction_win_folds": int((inter < 0).sum()),
        "note": "交互项<0 表示『证据+探索』超可加；两因子单独都不如无自适应参照",
    }

    order = sorted([k for k in agg if isinstance(agg[k], dict) and "M4a" in agg[k]
                    and np.isfinite(agg[k]["M4a"])], key=lambda k: agg[k]["M4a"])
    print("\n" + f"{'variant':18s} {'M4a':>7s} {'SE':>6s} {'rel vs r1':>10s} {'t':>7s} {'win':>5s} {'vs ucb':>9s}")
    print("-" * 68)
    for k in order:
        a = agg[k]; p = a.get("vs_r1", {}); u = a.get("vs_ucb9", {})
        print(f"{k:18s} {a['M4a']:7.4f} {a['se']:6.4f} {100*p.get('rel', 0):+9.1f}% "
              f"{p.get('t', float('nan')):7.2f} {p.get('win_folds', 0):5d} "
              f"{('%.4f' % u['delta']) if u else '     -':>9s}")
    print("\n2×2 交互:", json.dumps(agg["interaction_2x2"], ensure_ascii=False, indent=1))
    print("γ* 分布:", agg["gamma_star_counts"], " 训练曲线:",
          {k: round(v, 4) for k, v in agg["gamma_train_curve_mean"].items()})
    print("sched 分配结构: 每帧 %.1f 点 / %.1f 区" % (
        agg["alloc_structure"]["nodes_per_frame"], agg["alloc_structure"]["regions_per_frame"]))

    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "budget": "P（物理节点，每帧 ≤18 个 sensel）", "window": "W = n−120",
           "cv": "LOSO 22", "folds": NFu, "gamma_grid": list(GAMMA_GRID),
           "result": agg,
           "notes": {
               "tara_sched": "index=(w+ρ)·σ·(1+age/τ)，每帧 9 区×2 点（到期优先调度）",
               "tara_density": "贪心密度分配 index(r,n)=(w+ρ)σ/√(1+n)，每区 ≤4 点",
               "ucb_w": "未读区奖励=β(w+ρ)σ·18；读过的区仍用实读值",
               "trd": "γ 由训练侧内层二折选出，不接触测试受试者",
           },
           "runtime_s": round(time.time() - t0, 1)}
    Path(HERE / "R23C_TARA.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\n[done] {time.time()-t0:.0f}s -> R23C_TARA.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

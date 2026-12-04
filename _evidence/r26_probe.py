# -*- coding: utf-8 -*-
"""R26 探针：时序可利用性 + 时空交织读出的第一组 M4a。

回答三个问题（决定后续分支是否值得投）：
  Q1 逐区份额的帧间相关有多高？（ρ(1), ρ(2), ρ(3) ...）
  Q2 只读「上次值」的 carry 误差随滞后如何增长？（staleness curve）
  Q3 交织相位在**同预算**与**降预算**下的 M4a 是多少？

Q3 的读点预算：phase P × (18/P 区 × 2 点) = 18 点/帧（同预算）；
P=3 时每帧读 6 区 = 12 点（-33%）；P=6 时 3 区 = 6 点（-67%）。
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import r26_lib as X
import r24_lib as R
import r25_lib as Q


def build(db, folds=None, verbose=True):
    ds, tag = X.load(db)
    keys = sorted(ds.folds)
    if folds:
        keys = keys[:folds]
    return ds, tag, keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t0 = time.time()
    ds, tag, keys = build(args.db, args.folds or None)
    nreg = ds.nreg
    get = R.get(ds)

    # ---------- 诊断：只用折内记录（与部署同分布）
    g0 = keys[0]
    recs0 = get(g0)
    rho = X.share_autocorr(recs0)
    stale = X.staleness_curve(recs0)
    print(f"[{tag}] rho {dict((k, round(v,3)) for k,v in rho.items())}", flush=True)
    print(f"[{tag}] staleness {dict((k, round(v,4)) for k,v in stale.items())}", flush=True)

    cfgs = ["static|mean", "ucb|b2", "static|zero",
            "ph2|carry", "ph2|carry_rs", "ph3|carry", "ph3|carry_rs",
            "ph6|carry", "ph6|carry_rs"]
    per = {c: [] for c in cfgs}
    budget = {c: [] for c in cfgs}

    for g in keys:
        ctx = X.fold_ctx(ds, g)
        recs = get(g)
        n2, a2, b2, sd = ctx["nreg"], ctx["a2"], ctx["b2"], ctx["sd"]
        order = np.argsort(-b2)
        regs9 = Q.static_regions(b2)
        pols = {
            "static": Q.StaticPolicy(regs9, ctx["sub"]),
            "ucb": Q.UCBPolicy(ctx["sub"], b2, sd, m=Q.M_REG, beta=0.5),
        }
        specs = {
            "static|mean": (pols["static"], X.SeqMean(ctx["prior_m"])),
            "ucb|b2": (pols["ucb"], X.WrapR25(Q.InterceptPrior(b2))),
            "static|zero": (pols["static"], X.SeqZero(ctx["prior_m"])),
            "ph2|carry": (X.PhasePolicy(ctx["sub"], X.phases_balanced(n2, 2, order)), X.CarryDec(ctx["prior_m"])),
            "ph2|carry_rs": (X.PhasePolicy(ctx["sub"], X.phases_balanced(n2, 2, order)), X.CarryDec(ctx["prior_m"], rescale=True)),
            "ph3|carry": (X.PhasePolicy(ctx["sub"], X.phases_balanced(n2, 3, order)), X.CarryDec(ctx["prior_m"])),
            "ph3|carry_rs": (X.PhasePolicy(ctx["sub"], X.phases_balanced(n2, 3, order)), X.CarryDec(ctx["prior_m"], rescale=True)),
            "ph6|carry": (X.PhasePolicy(ctx["sub"], X.phases_balanced(n2, 6, order)), X.CarryDec(ctx["prior_m"])),
            "ph6|carry_rs": (X.PhasePolicy(ctx["sub"], X.phases_balanced(n2, 6, order)), X.CarryDec(ctx["prior_m"], rescale=True)),
        }
        for c in cfgs:
            pol, dec = specs[c]
            o = X.run_seq(recs, pol, dec, n2, a2, b2)
            per[c].append(float(o["M4a"]))
            budget[c].append(float(o["mean_nodes_per_frame"]))
        print(f"  {tag} fold {g} " + " ".join(f"{c}={per[c][-1]:.4f}" for c in cfgs), flush=True)

    base = np.array(per["static|mean"], float)
    res = {}
    for c in cfgs:
        v = np.array(per[c], float)
        ok = np.isfinite(v) & np.isfinite(base)
        d = v[ok] - base[ok]
        n = int(ok.sum())
        se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        res[c] = {"M4a": float(np.nanmean(v)),
                  "delta": float(d.mean()) if n else float("nan"),
                  "rel": float(d.mean() / base[ok].mean()) if n else float("nan"),
                  "t": float(d.mean() / se) if se and se > 0 else float("nan"),
                  "win": int((d < 0).sum()), "n": n,
                  "nodes_per_frame": float(np.mean(budget[c]))}
    out = {"db": tag, "n_folds": len(keys), "rho": rho, "staleness": stale,
           "results": res, "runtime_s": round(time.time() - t0, 1),
           "note": "M4a 越低越好；delta 相对 static|mean（同折配对）"}
    fn = f"R26A_PROBE_{tag}{args.tag}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[{tag}] " + " ".join(f"{c}:{res[c]['M4a']:.4f}({res[c]['delta']:+.4f})" for c in cfgs), flush=True)
    print(f"[{tag}] runtime {out['runtime_s']}s -> {fn}", flush=True)


if __name__ == "__main__":
    main()

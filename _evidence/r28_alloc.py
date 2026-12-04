# -*- coding: utf-8 -*-
"""R28 风险加权深度分配（ECTS-alloc）。

动机（R28 诊断）：D1 的逐区 CVaR 从 0.006 到 0.402（60 倍），而 R26/R27 的等深度族
在每个相位内把 B 均分给各区（base = B//|Φ|），等于假设各区风险相同。这里改为：

    max_{s_r} Σ_{r∈Φ} [risk_r(1) − risk_r(s_r)]   s.t. Σ_{r∈Φ} s_r ≤ B, 1 ≤ s_r ≤ |R_r|

risk_r(s) = 训练侧 (1/P) Σ_{L<P} E_t[ |m̂_r^{(s)}(t−L) − m_r(t)| / M_t ]（CVaR 口径），
贪心按**边际风险下降/每 sensel** 分配（风险表单调递减且近凸，贪心近似最优）。

对照：同一相位划分下的等深度（uniform）与按份额加权的余数补齐（base+fill）。
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import r26_lib as X
import r24_lib as R
import r28_lib as E
import r27_tcsa as T


_CACHE = {}


def risk_vec(Ms, kind, s, P, nreg):
    key = (kind, s, P)
    if key in _CACHE:
        return _CACHE[key]
    v = T.risk_of(Ms, kind, s, P, nreg)
    if v is None or not np.isfinite(v).all():
        _CACHE[key] = None
        return None
    _CACHE[key] = np.asarray(v, float)
    return _CACHE[key]


def greedy_depth(ph, B, sizes, rv, kind, P, Ms, nreg):
    """相位内按边际风险下降分配 B 个 sensel。"""
    dep = {}
    for r in ph:
        dep[r] = 1 if sizes[r] >= 1 else 0
    spent = sum(dep.values())
    if spent > B:                     # 预算连 1 点/区都不够：保优先级最高的 B 个
        for r in sorted(ph, key=lambda i: -rv[i])[B:]:
            dep[r] = 0
        return dep
    rem = B - spent
    cur = {r: risk_vec(Ms, kind, 1, P, nreg) for r in ph}
    while rem > 0:
        best = None
        for r in ph:
            s = dep[r]
            if s <= 0 or s >= sizes[r]:
                continue
            s2 = s + 1
            v2 = risk_vec(Ms, kind, s2, P, nreg)
            if v2 is None or cur[r] is None:
                continue
            gain = float(cur[r][r] - v2[r])
            if best is None or gain > best[0]:
                best = (gain, r, s2, v2)
        if best is None:
            break
        _g, r, s2, v2 = best
        dep[r] = s2
        cur[r] = v2
        rem -= 1
    return dep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--budget", type=int, default=18)
    ap.add_argument("--ps", default="2,3,6")
    ap.add_argument("--modes", default="rr,block")
    ap.add_argument("--subsets", default="mean,ols")
    ap.add_argument("--kinds", default="cvar")
    ap.add_argument("--lmax", type=int, default=6)
    ap.add_argument("--uniform", type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)
    if args.folds:
        keys = keys[: args.folds]
    B = args.budget
    nreg = ds.nreg
    sizes = [len(x) for x in ds.region_pos]
    get = R.get(ds)
    ks = tuple(sorted(set(T.S_ALL) | {1, 2}))
    rows = {}
    for u in args.subsets.split(","):
        for kind in args.kinds.split(","):
            for P in [int(x) for x in args.ps.split(",")]:
                for m in args.modes.split(","):
                    for alg in ("uni", "alloc"):
                        rows[f"{u}|{kind}|P{P}|{m}|{alg}"] = {"M4a": [], "sensel": []}

    for fi, g in enumerate(keys):
        _CACHE.clear()
        ctx = X.fold_ctx(ds, g)
        tot, b2 = ctx["tot"], ctx["b2"]
        recs = get(g)
        tr = [k for k in sorted(ds.folds) if k != g]
        tr_recs = [r for k in tr for r in get(k)]
        order = [int(r) for r in np.argsort(-b2)]
        rank = {r: i for i, r in enumerate(order)}
        for u in args.subsets.split(","):
            banks = R.bank(tot, ds, ks=ks) if u == "mean" else E.bank_ols(tot, ds, ks)
            Ms = T.build_risk(tr_recs, banks, nreg, Lmax=args.lmax)
            for kind in args.kinds.split(","):
                for P in [int(x) for x in args.ps.split(",")]:
                    for m in args.modes.split(","):
                        phases = E.assign(nreg, P, order, m)
                        dep_a = {}
                        for ph in phases:
                            rv = risk_vec(Ms, kind, 1, P, nreg)
                            if rv is None:
                                rv = b2
                            dep_a.update(greedy_depth(ph, B, sizes, rv, kind, P, Ms, nreg))
                        dep_u = E.build_depth(phases, sizes, B, rank)
                        for alg, dep in (("uni", dep_u), ("alloc", dep_a)):
                            if alg == "uni" and not args.uniform:
                                continue
                            pol = E.Sched(banks, phases, dep, sizes, B, weight=b2)
                            ab = E.ab_of(banks, dep, nreg)
                            o = E.run(recs, pol, E.DECS["carry"](ctx["prior_m"]), nreg, ab)
                            k = f"{u}|{kind}|P{P}|{m}|{alg}"
                            rows[k]["M4a"].append(o["M4a"]); rows[k]["sensel"].append(o["sensel"])
        print(f"  {tag} f{fi} " + " ".join(f"{k}={np.mean(v['M4a']):.4f}"
                                           for k, v in rows.items() if v["M4a"]), flush=True)

    out = {"db": tag, "budget": B, "n_folds": len(keys),
           "results": {k: {"M4a": float(np.mean(v["M4a"])),
                           "sensel": float(np.mean(v["sensel"]))} for k, v in rows.items()},
           "runtime_s": round(time.time() - t0, 1)}
    json.dump(out, open(f"R28A_ALLOC_{tag}_b{B}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    for k in sorted(out["results"], key=lambda k: out["results"][k]["M4a"]):
        v = out["results"][k]
        print(f"  {k:24s} M4a={v['M4a']:.4f} sens={v['sensel']:.1f}", flush=True)
    print(f"[{tag}] {out['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()

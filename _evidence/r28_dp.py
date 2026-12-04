# -*- coding: utf-8 -*-
"""R28：在 R27 的 TCSA/DP 骨架上只替换「选点准则」，检验其独立可加性。

对每折：训练侧建风险表 A_r(s,L)（只用训练折稠密真值）→
  dep  = solve_dp(P 固定为 DCE 选出的 P)      —— R27 的最佳结构
  tcsa = solve_dp(P 自由)
两种准则（top-k 均值 / SSE 贪心）各建一张表，跑 carry（+ 可选 srd）。
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

import r26_lib as X
import r24_lib as R
import r28_lib as E
import r27_tcsa as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="ego")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--budget", type=int, default=18)
    ap.add_argument("--kinds", default="mse")
    ap.add_argument("--subsets", default="mean,ols")
    ap.add_argument("--decs", default="carry,srd")
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)
    if args.folds:
        keys = keys[: args.folds]
    B = args.budget
    nreg = ds.nreg
    get = R.get(ds)
    ks = tuple(sorted(set(T.S_ALL) | {1, 2}))
    rows = {}
    for u in args.subsets.split(","):
        for kind in args.kinds.split(","):
            for pl in ("dep", "tcsa"):
                for d in args.decs.split(","):
                    rows[f"{u}|{kind}|{pl}|{d}"] = {"M4a": [], "sensel": [], "cost": []}

    for fi, g in enumerate(keys):
        ctx = X.fold_ctx(ds, g)
        tot = ctx["tot"]
        recs = get(g)
        tr = [k for k in sorted(ds.folds) if k != g]
        tr_recs = [r for k in tr for r in get(k)]
        sizes = [len(x) for x in ds.region_pos]
        for u in args.subsets.split(","):
            banks = R.bank(tot, ds, ks=ks) if u == "mean" else E.bank_ols(tot, ds, ks)
            Ms = T.build_risk(tr_recs, banks, nreg, Lmax=12)
            for kind in args.kinds.split(","):
                dce = T.solve_dce(sizes, Ms, kind, B)
                p_fix = int(dce[2]) if dce else None
                for pl in ("dep", "tcsa"):
                    sol = (T.solve_dp(sizes, Ms, kind, B, p_fix=p_fix) if pl == "dep"
                           else T.solve_dp(sizes, Ms, kind, B))
                    if sol is None:
                        continue
                    ss = [int(a) for a, _ in sol]
                    pp = [int(b) for _, b in sol]
                    ph, _ld = T.assign_phases(pp, ss, weight=ctx["b2"])
                    sub = []
                    for r in range(nreg):
                        s = max(1, min(ss[r], sizes[r]))
                        sub.append(list(np.asarray(banks[s][0][r], int)[:s]))
                    a = np.array([banks[max(1, min(ss[r], sizes[r]))][1][r] for r in range(nreg)])
                    b = np.array([banks[max(1, min(ss[r], sizes[r]))][2][r] for r in range(nreg)])
                    for dname in args.decs.split(","):
                        pol = E.Adapt(T.TCSAPolicy(sub, pp, ph, nreg), nreg)
                        o = E.run(recs, pol, E.DECS[dname](ctx["prior_m"]), nreg, (a, b))
                        k = f"{u}|{kind}|{pl}|{dname}"
                        rows[k]["M4a"].append(o["M4a"]); rows[k]["sensel"].append(o["sensel"])
                        rows[k]["cost"].append(float(np.mean([ss[r] / pp[r] for r in range(nreg)])))
        print(f"  {tag} f{fi} " + " ".join(
            f"{k.split('|')[0]}/{k.split('|')[2]}|{k.split('|')[3]}={np.mean(v['M4a']):.4f}"
            for k, v in rows.items() if v["M4a"]), flush=True)

    out = {"db": tag, "budget": B, "n_folds": len(keys),
           "results": {k: {"M4a": float(np.mean(v["M4a"])),
                           "sensel": float(np.mean(v["sensel"])),
                           "cost_avg": float(np.mean(v["cost"]))} for k, v in rows.items()},
           "runtime_s": round(time.time() - t0, 1)}
    json.dump(out, open(f"R28D_DP_{tag}_b{B}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    for k, v in out["results"].items():
        print(f"  {k:24s} M4a={v['M4a']:.4f} sensel={v['sensel']:.2f} B_eff={v['cost_avg']:.2f}",
              flush=True)
    print(f"[{tag}] {out['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()

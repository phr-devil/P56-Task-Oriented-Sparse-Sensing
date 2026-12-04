# -*- coding: utf-8 -*-
"""R28：逐折基线（half2|mean / half2|ucb）落盘，供联合结果做配对统计。"""
import json
import numpy as np
import r26_lib as X
import r24_lib as R
import r25_lib as Q

out = {}
for db in ("d1", "ego", "stag"):
    ds, tag = X.load(db)
    get = R.get(ds)
    m, u, sm, su = [], [], [], []
    for g in sorted(ds.folds):
        ctx = X.fold_ctx(ds, g)
        regs9 = Q.static_regions(ctx["b2"])
        o1 = X.run_seq(get(g), Q.StaticPolicy(regs9, ctx["sub"]), X.SeqMean(ctx["prior_m"]),
                       ds.nreg, ctx["a2"], ctx["b2"])
        o2 = X.run_seq(get(g), Q.UCBPolicy(ctx["sub"], ctx["b2"], ctx["sd"], m=Q.M_REG, beta=0.5),
                       X.WrapR25(Q.InterceptPrior(ctx["b2"])), ds.nreg, ctx["a2"], ctx["b2"])
        m.append(o1["M4a"]); u.append(o2["M4a"])
        sm.append(o1["mean_nodes_per_frame"]); su.append(o2["mean_nodes_per_frame"])
    out[tag] = {"folds": [str(k) for k in sorted(ds.folds)],
                "half2_mean": m, "half2_ucb": u,
                "sensel_mean": float(np.mean(sm)), "sensel_ucb": float(np.mean(su))}
    print(tag, "mean", round(float(np.mean(m)), 4), "ucb", round(float(np.mean(u)), 4),
          "sensel", round(float(np.mean(sm)), 2), round(float(np.mean(su)), 2), flush=True)
json.dump(out, open("R28_BASE_PERFOLD.json", "w", encoding="utf-8"), indent=1)

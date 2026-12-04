import time, numpy as np
import r26_lib as X, r26_ridge as RG, r24_lib as R, r25_lib as Q

ds, tag = X.load("d1")
keys = sorted(ds.folds)[:3]
nreg = ds.nreg
get = R.get(ds)
for g in keys:
    ctx = X.fold_ctx(ds, g)
    tot, sd, prior = ctx["tot"], ctx["sd"], ctx["prior_m"]
    banks = {k: R.bank(tot, ds, ks=(k,))[k] for k in (1, 2, 3)}
    sub1, a1, b1 = banks[1]
    order = [int(r) for r in np.argsort(-ctx["b2"])]
    subF, aF, bF = [list(sub1[r])[:1] for r in range(nreg)], a1, b1
    recs = get(g)
    pol = __import__("r26_main").AllocPolicy(subF, np.ones(nreg, int))
    tr = [k for k in sorted(ds.folds) if k != g][:4]
    seqs = [(r[1], r[2]) for k in tr for r in get(k)[:2]]
    out = {}
    for name, lags in [("sridge_l1", (1,)), ("sridge_l12", (1, 2))]:
        d = RG.SpatialRidge(prior, sd, aF, bF, lags=lags)
        d.fit(seqs, subF, aF, bF, prior, max_frames=150, seed=7)
        o = X.run_seq(recs, pol, d, nreg, aF, bF)
        out[name] = (round(float(o["M4a"]), 4), round(float(d.inner_err), 4), d.lam)
    o = X.run_seq(recs, pol, X.SeqMean(prior), nreg, aF, bF)
    out["pass"] = (round(float(o["M4a"]), 4),)
    print(tag, g, out, flush=True)

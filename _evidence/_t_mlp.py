import time, numpy as np
import r26_lib as X, r26_mlp as M, r24_lib as R
import r26_main as MAIN

ds, tag = X.load("d1")
nreg = ds.nreg; get = R.get(ds)
keys = sorted(ds.folds)[:3]
for g in keys:
    t0=time.time()
    ctx = X.fold_ctx(ds, g)
    tot, sd, prior = ctx["tot"], ctx["sd"], ctx["prior_m"]
    banks = {k: R.bank(tot, ds, ks=(k,))[k] for k in (1, 2, 3)}
    sub1, a1, b1 = banks[1]
    subF = [list(sub1[r])[:1] for r in range(nreg)]
    recs = get(g)
    pol = MAIN.AllocPolicy(subF, np.ones(nreg, int))
    tr = [k for k in sorted(ds.folds) if k != g][:4]
    seqs = [(r[1], r[2]) for k in tr for r in get(k)[:2]]
    base = X.run_seq(recs, pol, X.SeqMean(prior), nreg, a1, b1)["M4a"]
    res = {"pass": round(float(base),4)}
    for mode in ("mass","share","joint"):
        for uctx in (False, True):
            d = M.TemporalMLP(prior, sd, a1, b1, mode=mode, epochs=20, h=128, seed=11, use_ctx=uctx)
            d.fit(seqs, subF, a1, b1, P_list=(1,), seed=11, max_frames=60)
            o = X.run_seq(recs, pol, d, nreg, a1, b1)
            res[f"{mode}{'+c' if uctx else ''}"] = round(float(o["M4a"]),4)
    print(tag, g, res, f"{time.time()-t0:.0f}s", flush=True)

"""R25F：零一致性读数模型（机制驱动的最小修正）。

DISCOVERY 给出：D1 的损失 42% 落在**真值为零的区**上，且已读区的损失（0.0814）大于未读区（0.0464）。
读数模型 `max(a*s + b, 0)` 的截距 b>0 会在**无接触**的已读区凭空造出质量。
本脚本把读数模型约束为过原点（b=0，a 由 Σxy/Σxx 重估），与两种未读先验交叉，检验
"零接触假阳性"是否是已读区损失的主因。
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import r25_lib as Q
import r24_lib as R


def origin_slope(tot, sub, locmap, nreg):
    a = np.zeros(nreg)
    for r in range(nreg):
        Sg = np.asarray(sub.get(r, []), dtype=int)
        if Sg.size == 0 or tot["Sxx"][r] is None:
            continue
        S = np.array([locmap[int(p)] for p in Sg], dtype=int)
        sxx = float(tot["Sxx"][r][np.ix_(S, S)].sum())
        sxy = float(tot["Sxy"][r][S].sum())
        a[r] = sxy / sxx if sxx > 1e-12 else 0.0
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1", choices=["d1", "ego", "stag"])
    args = ap.parse_args()
    t0 = time.time()
    ds = {"d1": R.ds_d1, "ego": R.ds_ego, "stag": R.ds_stag}[args.db]()
    tag = ds.name if ds.name != "EgoTactile" else "EGO"
    nreg = ds.nreg
    get = Q.getrec(ds)
    cells = ["affine|mean", "affine|zero", "origin|mean", "origin|zero",
             "origin|mean_ucb", "origin|zero_ucb"]
    per = {k: [] for k in cells}
    zero_true = 0.0
    ncell = 0
    for g in sorted(ds.folds):
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        _h, sd = R.region_sd(tot)
        sub2, a2, b2 = R.bank(tot, ds, ks=(2,))[2]
        a0 = origin_slope(tot, sub2, ds.locmap, nreg)
        b0 = np.zeros(nreg)
        prior = np.array([tot["Sy"][r] / max(tot["N"], 1.0) for r in range(nreg)])
        regs = Q.static_regions(b2)
        recs = get(g)
        for j, Rt, X in recs:
            zero_true += float((np.asarray(Rt) <= 0).sum()); ncell += int(np.asarray(Rt).size)
        for pre_name, prior_vec in (("mean", prior), ("zero", np.zeros(nreg))):
            dec = Q.MeanPrior(prior_vec, sd, a2, b2)
            per[f"affine|{pre_name}"].append(
                float(Q.run_cfg(recs, Q.StaticPolicy(regs, sub2), dec, nreg, a2, b2)["M4a"]))
            dec = Q.MeanPrior(prior_vec, sd, a0, b0)
            per[f"origin|{pre_name}"].append(
                float(Q.run_cfg(recs, Q.StaticPolicy(regs, sub2), dec, nreg, a0, b0)["M4a"]))
            per[f"origin|{pre_name}_ucb"].append(
                float(Q.run_cfg(recs, Q.UCBPolicy(sub2, prior_vec, sd, m=Q.M_REG, beta=0.5),
                                Q.MeanPrior(prior_vec, sd, a0, b0), nreg, a0, b0)["M4a"]))
        if (len(per[cells[0]]) % 5) == 0:
            print(f"  [{tag}] {len(per[cells[0]])}/{len(ds.folds)} t={time.time()-t0:.0f}s", flush=True)
    base = np.array(per["affine|mean"], float)
    out = {"db": tag, "n_folds": len(base), "zero_true_rate": zero_true / max(ncell, 1),
           "cells": {}, "runtime_s": round(time.time() - t0, 1)}
    for k in cells:
        v = np.array(per[k], float)
        d = v - base
        n = int(np.isfinite(d).sum())
        se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        out["cells"][k] = {"M4a": float(np.nanmean(v)), "delta": float(d.mean()),
                           "t": float(d.mean() / se) if se and se > 0 else float("nan"),
                           "win": int((d < 0).sum()), "n": n}
    fn = f"R25F_ORIGIN_{tag}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[{tag}] zero_rate={out['zero_true_rate']:.3f} " +
          " ".join(f"{k}={out['cells'][k]['M4a']:.4f}({out['cells'][k]['delta']:+.4f})" for k in cells), flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""R28 重放：把 R27 的异质 (s_r, P_r) 分配原样搬过来，只换「选点准则」。

目的：隔离三个因素在 R27 最强调度上的**独立**贡献——
  1. 选点准则（top-k 均值 → SSE 贪心）；
  2. 解码器（carry → 份额空间）；
  3. 逐帧预算利用率（R27 的 dep 只用 17.0/18）。
R27 已发布的 dep(mse)|carry 数值同时被复现，作为重放器本身的校验。
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

import r26_lib as X
import r24_lib as R
import r28_lib as E
from r27_tcsa import TCSAPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="ego")
    ap.add_argument("--budget", type=int, default=18)
    ap.add_argument("--subsets", default="mean,ols")
    ap.add_argument("--decs", default="carry,srd")
    ap.add_argument("--plans", default="dep_mse,tcsa_mse")
    ap.add_argument("--note", default="固定结构重放：结构取自 R27 存储的区级分配，逐折只换 bank")
    args = ap.parse_args()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)
    ref = json.load(open(f"R27_TCSA_{tag}_b{args.budget}.json", encoding="utf-8"))
    get = R.get(ds)
    nreg = ds.nreg
    B = args.budget
    subs = args.subsets.split(",")
    decs = args.decs.split(",")
    plans = args.plans.split(",")
    rows = {}
    for plan in plans:
        if plan not in ref["sel"]:
            continue
        for u in subs:
            for dname in decs:
                rows[f"{plan}|{u}|{dname}"] = {"M4a": [], "sensel": []}

    for fi, g in enumerate(keys):
        ctx = X.fold_ctx(ds, g)
        tot, b2 = ctx["tot"], ctx["b2"]
        ks_all = tuple(range(1, B + 1))
        bc = {"mean": R.bank(tot, ds, ks=ks_all)}
        if "ols" in subs:
            bc["ols"] = E.bank_ols(tot, ds, ks_all)
        recs = get(g)
        for plan in plans:
            if plan not in ref["sel"]:
                continue
            ss = ref["sel"][plan]["s"]
            pp = ref["sel"][plan]["P"]
            ph = ref["sel"][plan]["phase"]
            periods = ([int(pp)] * nreg) if isinstance(pp, int) else [int(x) for x in pp]
            depths = [int(x) for x in ss]
            for u in subs:
                banks = bc[u]
                sub = []
                for r in range(nreg):
                    s = max(1, min(depths[r], len(ds.region_pos[r])))
                    arr = banks[s][0][r]
                    sub.append(list(np.asarray(arr, int)[:s]))
                for dname in decs:
                    pol = E.Adapt(TCSAPolicy(sub, periods, ph, nreg), nreg)
                    # 逐区 (a,b) 取对应深度
                    ab = (np.array([banks[max(1, min(depths[r], len(ds.region_pos[r])))][1][r]
                                    for r in range(nreg)]),
                          np.array([banks[max(1, min(depths[r], len(ds.region_pos[r])))][2][r]
                                    for r in range(nreg)]))
                    o = E.run(recs, pol, E.DECS[dname](ctx["prior_m"]), nreg, ab)
                    k = f"{plan}|{u}|{dname}"
                    rows[k]["M4a"].append(o["M4a"])
                    rows[k]["sensel"].append(o["sensel"])
        print(f"  {tag} f{fi}", flush=True)

    out = {"db": tag, "budget": B, "n_folds": len(keys), "plans": plans, "note": args.note,
           "r27_reported": {k: {kk: vv for kk, vv in v.items()
                                if kk in ("M4a", "rel_vs_strong", "sensel", "win_vs_strong")}
                            for k, v in ref["results"].items()},
           "replay": {}}
    for k, v in rows.items():
        a = np.array(v["M4a"], float)
        s = np.array(v["sensel"], float)
        ok = np.isfinite(a)
        out["replay"][k] = {"M4a": float(np.nanmean(a)), "sensel": float(np.nanmean(s)),
                            "n": int(ok.sum())}
    json.dump(out, open(f"R28R_REPLAY_{tag}_b{B}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    for k, v in out["replay"].items():
        print(f"  {k:28s} M4a={v['M4a']:.4f} sensel={v['sensel']:.2f}", flush=True)


if __name__ == "__main__":
    main()

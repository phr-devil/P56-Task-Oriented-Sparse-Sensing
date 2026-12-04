# -*- coding: utf-8 -*-
"""R28 联合算法（ECTS-J）：在一个内层 CV 里同时比较「等深度相位族」与「异质周期 DP 族」。

候选（全部只用训练折信息构造）：
  U(P, mode, 选点准则)   P∈{1,2,3,4,6}，mode∈{block,rr,rand}，准则∈{mean,ols}
  D(plan, 解码)          plan∈{dep(P 固定),tcsa(P 自由)}，DP 目标 mse，解码∈{carry,srd}
内层：训练折抽 n_inner 条记录（截断 cap 帧）逐候选实跑，取 M4a 最小者；
外层：把选中者在该折上跑，记 M4a / 实际 sensel。目标函数与指标逐字一致。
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


def slice_recs(recs, cap):
    return [(j, Rt[:, :min(cap, Rt.shape[1])], Xm[:, :min(cap, Rt.shape[1])])
            for j, Rt, Xm in recs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--budget", type=int, default=18)
    ap.add_argument("--ps", default="1,2,3,4,6")
    ap.add_argument("--modes", default="block,rr,rand")
    ap.add_argument("--subsets", default="mean,ols")
    ap.add_argument("--n_inner", type=int, default=4)
    ap.add_argument("--cap", type=int, default=1200)
    ap.add_argument("--no_dp", type=int, default=0)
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
    Ps = [int(x) for x in args.ps.split(",") if int(x) <= min(B, nreg)]
    subs = args.subsets.split(",")
    modes = args.modes.split(",")
    ks_all = tuple(range(1, B + 1))
    ks_dp = tuple(sorted(set(T.S_ALL) | {1, 2}))

    log, per_cand = [], {}
    sel_M, sel_S = [], []

    for gi, g in enumerate(keys):
        ctx = X.fold_ctx(ds, g)
        tot, b2, sd = ctx["tot"], ctx["b2"], ctx["sd"]
        recs = get(g)
        order = [int(r) for r in np.argsort(-b2)]
        rank = {r: i for i, r in enumerate(order)}
        banks_u = {u: (R.bank(tot, ds, ks=ks_all) if u == "mean"
                       else E.bank_ols(tot, ds, ks=ks_all)) for u in subs}
        tr_keys = [k for k in sorted(ds.folds) if k != g]
        rng = np.random.default_rng(2800 + gi)
        inner = []
        if args.n_inner > 0 and tr_keys:
            pick = list(rng.choice(len(tr_keys), min(args.n_inner, len(tr_keys)), replace=False))
            for k in pick:
                rr = get(tr_keys[k])
                inner.append(rr[int(rng.integers(len(rr)))])
        inner = slice_recs(inner, args.cap)

        # --- 候选 U
        U = [("U", P, m, "carry", u) for u in subs for P in Ps for m in modes]

        def go_u(c, rec_list):
            _t, P, m, dname, u = c
            pol, dep = E.make_sched(ds, banks_u[u], order, P, B, m, rank, seed=11, weight=b2)
            ab = E.ab_of(banks_u[u], dep, nreg)
            return E.run(rec_list, pol, E.DECS[dname](ctx["prior_m"]), nreg, ab)

        # --- 候选 D（需要风险表）
        D = []
        if not args.no_dp:
            tr_recs = [r for k in tr_keys for r in get(k)]
            for u in subs:
                banks = R.bank(tot, ds, ks=ks_dp) if u == "mean" else E.bank_ols(tot, ds, ks_dp)
                Ms = T.build_risk(tr_recs, banks, nreg, Lmax=12)
                dce = T.solve_dce(sizes, Ms, "mse", B)
                p_fix = int(dce[2]) if dce else None
                for pl in ("dep", "tcsa"):
                    sol = (T.solve_dp(sizes, Ms, "mse", B, p_fix=p_fix) if pl == "dep"
                           else T.solve_dp(sizes, Ms, "mse", B))
                    if sol is None:
                        continue
                    ss = [int(a) for a, _ in sol]
                    pp = [int(b) for _, b in sol]
                    ph, _ = T.assign_phases(pp, ss, weight=b2)
                    sub = [list(np.asarray(banks[max(1, min(ss[r], sizes[r]))][0][r], int)
                                [:max(1, min(ss[r], sizes[r]))]) for r in range(nreg)]
                    a = np.array([banks[max(1, min(ss[r], sizes[r]))][1][r] for r in range(nreg)])
                    bb = np.array([banks[max(1, min(ss[r], sizes[r]))][2][r] for r in range(nreg)])
                    for dname in ("carry", "srd"):
                        D.append(("D", pl, u, dname, sub, pp, ph, (a, bb)))

        def go_d(c, rec_list):
            _t, pl, u, dname, sub, pp, ph, ab = c
            pol = E.Adapt(T.TCSAPolicy(sub, pp, ph, nreg), nreg)
            return E.run(rec_list, pol, E.DECS[dname](ctx["prior_m"]), nreg, ab)

        score = {}
        for c in U:
            score[tuple(c)] = go_u(c, inner)["M4a"] if inner else float("nan")
        for c in D:
            score[("D", c[1], c[2], c[3])] = go_d(c, inner)["M4a"] if inner else float("nan")
        best_u = min(U, key=lambda c: score.get(tuple(c), 9e9))
        best_d = min(D, key=lambda c: score.get(("D", c[1], c[2], c[3]), 9e9)) if D else None
        bu = score.get(tuple(best_u), 9e9)
        bd = score.get(("D", best_d[1], best_d[2], best_d[3]), 9e9) if best_d else 9e9
        if bd < bu:
            out = go_d(best_d, recs)
            pick = ("D", best_d[1], best_d[2], best_d[3])
        else:
            out = go_u(best_u, recs)
            pick = ("U", best_u[1], best_u[2], best_u[3], best_u[4])
        sel_M.append(out["M4a"]); sel_S.append(out["sensel"])
        # 逐候选外层（用于事后最优与选择准确度）
        log.append({"fold": str(g), "pick": list(pick),
                    "inner_u": round(bu, 4), "inner_d": round(bd, 4),
                    "outer": round(out["M4a"], 4)})
        print(f"  {tag} f{gi} pick={pick} inner U/D={bu:.4f}/{bd:.4f} "
              f"outer={out['M4a']:.4f} sens={out['sensel']:.1f}", flush=True)

    sel_M = np.array(sel_M); sel_S = np.array(sel_S)
    out = {"db": tag, "budget": B, "n_folds": len(keys),
           "selected": {"M4a": float(np.nanmean(sel_M)),
                        "sensel": float(np.nanmean(sel_S)),
                        "log": log},
           "runtime_s": round(time.time() - t0, 1)}
    json.dump(out, open(f"R28J_JOINT_{tag}_b{B}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[{tag} b{B}] JOINT sel={out['selected']['M4a']:.4f} "
          f"sens={out['selected']['sensel']:.1f} | {out['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""R29 诊断：把"分配"与"解码"拆开，判定损失来自哪一端。

arms
  sched_carry : R28 最优点（P3 rr, ols 序, carry 解码）——用于验证本管线与 R28 同口径
  voi_carry   : VoI 分配 + carry（只换分配）
  voi_kf      : VoI 分配 + Kalman（全换）
  voi_hyb     : VoI 分配 + 混合（读到的区直接采信，未读区用后验）
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import r26_lib as X
import r24_lib as R
import r28_lib as E28
import r29_lib as V

HERE = __import__("pathlib").Path(__file__).resolve().parent


def run_sched(recs, ds, pr, B, P=3, mode="rr"):
    banks = pr["banks"]
    order = [int(r) for r in np.argsort(-pr["prior_m"])]
    rank = {r: i for i, r in enumerate(order)}
    pol, depth = E28.make_sched(ds, banks, order, P, B, mode, rank, seed=11,
                                weight=pr["prior_m"])
    ab = E28.ab_of(banks, depth, ds.nreg)
    dec = E28.DECS["carry"](pr["prior_m"])
    return E28.run(recs, pol, dec, ds.nreg, ab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--budget", type=int, default=18)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--order", default="ols_cv")
    ap.add_argument("--arms", default="sched_carry,voi_carry,voi_cvar")
    ap.add_argument("--risk", default="trace")
    ap.add_argument("--beta", type=float, default=2.0)
    args = ap.parse_args()
    ds, tag = X.load(args.db)
    get = R.get(ds)
    keys = sorted(ds.folds)[: args.folds]
    B = args.budget
    out = {}
    for g in keys:
        pr = V.prep_fold(ds, g, kmax=min(18, B), order_kind=args.order)
        recs = get(g)
        row = {}
        for arm in args.arms.split(","):
            if arm == "sched_carry":
                o = run_sched(recs, ds, pr, B)
                o.pop("per_region", None)
            else:
                dec = {"voi_carry": "carry", "voi_kf": "kf", "voi_hyb": "hyb",
                       "voi_cond": "cond", "voi_cvar": "carry"}[arm]
                risk = "cvar" if arm == "voi_cvar" else args.risk
                voi = V.VOI(mu0=pr["prior_m"], C=pr["C"], q=pr["q"], V=pr["V"],
                            A=pr["A"], B=pr["B"], banks=pr["banks"],
                            order=pr["order"], sizes=pr["sizes"], budget=B,
                            dec=dec, prior_m=pr["prior_m"], S2=pr["S2"],
                            VM=pr["VM"], ybar=pr["ybar"], risk=risk,
                            beta=args.beta)
                o = V.run_voi(recs, voi, ds.nreg)
                o.pop("per_region", None)
            row[arm] = round(o["M4a"], 4)
        out[str(g)] = row
        print(g, row, flush=True)
    (HERE / f"R29DIAG_{tag}_b{B}_{args.order}.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    # 均值
    arms = list(next(iter(out.values())).keys())
    print("MEAN", {a: round(float(np.mean([out[k][a] for k in out])), 4) for a in arms})


if __name__ == "__main__":
    main()

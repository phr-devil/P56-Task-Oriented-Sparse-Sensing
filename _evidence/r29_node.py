# -*- coding: utf-8 -*-
"""R29-C1：选点准则的三方对照（同一调度、同一解码、同一预算）。

准则
  mean   : 训练侧区均值降序（R24–R27）
  ols    : 样本内 SSE 贪心（R28）
  ols_cv : **留出残差**贪心（R29；直接最小化 VoI 分母 v_r(s) 的泛化值）

预测（可证伪）：ols_cv 在三个库上都不劣于二者。若 EGO/D1 上 ols 的负收益
来自"选点对噪声过拟合"，则 ols_cv 应同时修复这两个库，而 STAG 保留优势。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import r26_lib as X
import r24_lib as R
import r28_lib as E28
import r29_lib as V

HERE = Path(__file__).resolve().parent


def run_arm(recs, ds, pr, B, P=3, mode="rr"):
    banks = pr["banks"]
    order = [int(r) for r in np.argsort(-pr["prior_m"])]
    rank = {r: i for i, r in enumerate(order)}
    pol, depth = E28.make_sched(ds, banks, order, P, B, mode, rank, seed=11,
                                weight=pr["prior_m"])
    ab = E28.ab_of(banks, depth, ds.nreg)
    dec = E28.DECS["carry"](pr["prior_m"])
    o = E28.run(recs, pol, dec, ds.nreg, ab)
    o.pop("per_region", None)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--budget", type=int, default=18)
    ap.add_argument("--P", type=int, default=3)
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--orders", default="mean,ols,ols_cv")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    get = R.get(ds)
    keys = sorted(ds.folds)
    if args.folds:
        keys = keys[: args.folds]
    B = args.budget
    res = {o: {} for o in args.orders.split(",")}
    for g in keys:
        cache = {}
        for o in res:
            if o in ("mean", "ols"):
                pr = V.prep_fold(ds, g, kmax=B, order_kind="ols_cv") if not cache else cache["base"]
            pr = cache.get("base")
            if pr is None:
                pr = V.prep_fold(ds, g, kmax=B, order_kind="ols_cv")
                cache["base"] = pr
            if o == "mean":
                order = V.order_mean(pr["tot"], ds)
            elif o == "ols":
                order = V.order_sse(pr["tot"], ds, B)
            else:
                order = V.order_cv(pr["tot_a"], pr["tot_b"], ds, B)
            A, Bb = V.ab_by_k(pr["tot"], order, ds, B)
            banks = {k: ({r: np.asarray(order[r][:min(k, len(order[r]))], int)
                          for r in range(ds.nreg)}, A[k].copy(), Bb[k].copy())
                     for k in range(1, B + 1)}
            pr2 = dict(pr, order=order, A=A, B=Bb, banks=banks)
            o1 = run_arm(get(g), ds, pr2, B, P=args.P)
            res[o][str(g)] = round(o1["M4a"], 5)
        print(tag, g, {o: res[o][str(g)] for o in res}, flush=True)
    base = json.load(open(HERE / "R28_BASE_PERFOLD.json", encoding="utf-8"))[tag]
    bm = {str(k): min(a, b) for k, a, b in
          zip(base["folds"], base["half2_mean"], base["half2_ucb"])}
    summ = {"db": tag, "budget": B, "P": args.P, "folds": [str(k) for k in keys],
            "arms": res, "wall_s": round(time.time() - t0, 1)}
    for o in res:
        v = np.array([res[o][str(k)] for k in keys])
        b = np.array([bm[str(k)] for k in keys if str(k) in bm])
        if len(b) == len(v):
            d = v - b
            summ[o] = {"mean": round(float(v.mean()), 5),
                       "rel": round(float(d.mean() / b.mean()), 4),
                       "win": f"{int((d<0).sum())}/{len(d)}"}
    print(json.dumps({k: v for k, v in summ.items() if k != "arms"},
                     ensure_ascii=False, indent=1))
    name = args.out or f"R29N_{tag}_b{B}_P{args.P}.json"
    (HERE / name).write_text(json.dumps(summ, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    print("saved", name)


if __name__ == "__main__":
    main()

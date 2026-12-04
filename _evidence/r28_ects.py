# -*- coding: utf-8 -*-
"""R28 主实验：ECTS 调度—解码联合选择（预算紧致 + 份额空间解码 + 内层 CV 选择）。

对每个外层折 g：
  1. 训练侧建 bank（深度 1..B 的 top-k 子集与 (a,b)），只用 g 之外的折；
  2. 内层：从训练折抽 n_inner 条记录的**前 cap 帧**，把候选 (P, 分配方式, 解码器)
     全部跑一遍，取 M4a 最小者 —— 目标函数与实际指标逐字一致（不是风险表代理）；
  3. 外层：把选中配置在测试折上跑，记 M4a / 实际 sensel；
  4. 同时把整个候选网格在外层也跑一遍（事后最优参考 + 选择准确度 ρ）。

候选网格：P ∈ {1,2,3,4,6,9,18}∩[1,B]，分配 ∈ {block, rr, rev, rand}，
解码 ∈ {carry, srd, srd_age, prior}。基线：R26 的 half2|mean / half2|ucb（同折同口径）。
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

import r26_lib as X
import r24_lib as R
import r25_lib as Q
import r28_lib as E


def slice_recs(recs, cap):
    out = []
    for j, Rt, Xm in recs:
        W = min(cap, Rt.shape[1])
        out.append((j, Rt[:, :W], Xm[:, :W]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--budget", type=int, default=18)
    ap.add_argument("--ps", default="")           # 空 = 自动
    ap.add_argument("--modes", default="block,rr,rev,rand")
    ap.add_argument("--decs", default="carry,srd")
    ap.add_argument("--subsets", default="mean,ols")
    ap.add_argument("--n_inner", type=int, default=4)
    ap.add_argument("--cap", type=int, default=1200)
    ap.add_argument("--grid_outer", type=int, default=1)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)
    if args.folds:
        keys = keys[: args.folds]
    B = int(args.budget)
    nreg = ds.nreg
    get = R.get(ds)
    modes = args.modes.split(",")
    decs = args.decs.split(",")
    subs = args.subsets.split(",")
    Ps = [int(x) for x in args.ps.split(",")] if args.ps else \
        [p for p in (1, 2, 3, 4, 6, 9, 18) if p <= min(B, nreg)]

    cands = [(p, m, d, u) for u in subs for p in Ps for m in modes for d in decs]
    per = {c: [] for c in cands}
    sens = {c: [] for c in cands}
    base_m, base_u = [], []
    sel_log = []
    full = float("nan")

    for gi, g in enumerate(keys):
        ctx = X.fold_ctx(ds, g)
        tot, sd, b2 = ctx["tot"], ctx["sd"], ctx["b2"]
        bank_cache = {}
        ks_all = tuple(range(1, B + 1))
        bank_cache["mean"] = R.bank(tot, ds, ks=ks_all)
        if "ols" in subs:
            bank_cache["ols"] = E.bank_ols(tot, ds, ks_all)
        order = [int(r) for r in np.argsort(-b2)]
        rank = {r: i for i, r in enumerate(order)}
        recs = get(g)
        # 内层记录：训练折里抽 n_inner 条（帧截断），固定种子保证可复现
        tr_keys = [k for k in sorted(ds.folds) if k != g]
        rng = np.random.default_rng(2800 + gi)
        inner = []
        if args.n_inner > 0 and tr_keys:
            pick = list(rng.choice(len(tr_keys), min(args.n_inner, len(tr_keys)), replace=False))
            for k in pick:
                rr = get(tr_keys[k])
                inner.append(rr[int(rng.integers(len(rr)))])
        inner = slice_recs(inner, args.cap)

        def go(c, rec_list, collect=False):
            p, m, dname, u = c
            pol, depth = E.make_sched(ds, bank_cache[u], order, p, B, m, rank,
                                      seed=11, weight=b2)
            ab = E.ab_of(bank_cache[u], depth, nreg)
            dec = E.DECS[dname](ctx["prior_m"])
            return E.run(rec_list, pol, dec, nreg, ab, collect=collect)

        # 内层打分（只用训练折）
        inner_score = {}
        for c in cands:
            if not inner:
                inner_score[c] = float("nan")
                continue
            inner_score[c] = go(c, inner)["M4a"]
        best = min(cands, key=lambda c: inner_score[c] if np.isfinite(inner_score[c]) else 9e9)

        # 外层：选中配置
        out_sel = go(best, recs)
        sel_log.append({"fold": int(g) if not isinstance(g, str) else g,
                        "sel": list(best), "inner": round(inner_score[best], 4),
                        "outer": round(out_sel["M4a"], 4),
                        "sensel": round(out_sel["sensel"], 2)})

        # 外层：全网格（事后最优 + 选择准确度）
        if args.grid_outer:
            for c in cands:
                o = go(c, recs)
                per[c].append(o["M4a"])
                sens[c].append(o["sensel"])
        else:
            for c in cands:
                per[c].append(float("nan"))
                sens[c].append(float("nan"))

        # 基线 half2|mean / half2|ucb（走 R26 同一条代码路径，保证与 R26/R27 数值可比）
        sub2, a2, b2v = ctx["sub"], ctx["a2"], ctx["b2"]
        regs9 = Q.static_regions(b2v)
        o1 = X.run_seq(recs, Q.StaticPolicy(regs9, sub2), X.SeqMean(ctx["prior_m"]),
                       nreg, a2, b2v)
        o2 = X.run_seq(recs, Q.UCBPolicy(sub2, b2v, sd, m=Q.M_REG, beta=0.5),
                       X.WrapR25(Q.InterceptPrior(b2v)), nreg, a2, b2v)
        base_m.append(o1["M4a"]); base_u.append(o2["M4a"])
        print(f"  {tag} f{gi} sel={best} inner={inner_score[best]:.4f} "
              f"outer={out_sel['M4a']:.4f} sens={out_sel['sensel']:.1f} "
              f"| base {o1['M4a']:.4f}/{o2['M4a']:.4f}", flush=True)

    base_m = np.array(base_m); base_u = np.array(base_u)
    strong = np.minimum(base_m, base_u)

    def agg(v):
        v = np.asarray(v, float)
        ok = np.isfinite(v) & np.isfinite(strong)
        if not ok.any():
            return {}
        d = v[ok] - strong[ok]
        se = float(d.std(ddof=1) / math.sqrt(d.size)) if d.size > 1 else float("nan")
        return {"M4a": float(np.nanmean(v)), "rel": float(d.mean() / strong[ok].mean()),
                "t": float(d.mean() / se) if se and se > 0 else float("nan"),
                "win": int((d < 0).sum()), "n": int(d.size)}

    res = {}
    for c in cands:
        a = agg(per[c])
        a["sensel"] = float(np.nanmean(sens[c])) if np.isfinite(sens[c]).any() else float("nan")
        res[f"P{c[0]}|{c[1]}|{c[2]}|{c[3]}"] = a
    sel_M = np.array([x["outer"] for x in sel_log], float)
    sel_v = np.array([x["sensel"] for x in sel_log], float)
    d = sel_M - strong
    se = float(d.std(ddof=1) / math.sqrt(d.size)) if d.size > 1 else float("nan")
    # 选择准确度：内层 vs 外层 的秩相关（逐折，跨候选）
    rho = []
    if args.grid_outer:
        for gi in range(len(keys)):
            iv = np.array([inner_score.get(c, np.nan) for c in cands], float)
            ov = np.array([per[c][gi] for c in cands], float)
            ok = np.isfinite(iv) & np.isfinite(ov)
            if ok.sum() > 2:
                rho.append(float(np.corrcoef(np.argsort(np.argsort(iv[ok])),
                                             np.argsort(np.argsort(ov[ok])))[0, 1]))
    out = {"db": tag, "budget": B, "n_folds": len(keys), "nreg": nreg,
           "cands": [list(c) for c in cands], "results": res,
           "baseline": {"half2_mean": float(np.nanmean(base_m)),
                        "half2_ucb": float(np.nanmean(base_u)),
                        "strong": float(np.nanmean(strong)),
                        "sensel_mean": 15.0, "sensel_ucb": 13.77},
           "selected": {"M4a": float(np.nanmean(sel_M)),
                        "rel": float(d.mean() / strong.mean()),
                        "t": float(d.mean() / se) if se and se > 0 else float("nan"),
                        "win": int((d < 0).sum()), "n": int(d.size),
                        "sensel": float(np.nanmean(sel_v)),
                        "log": sel_log},
           "sel_rank_rho": {"mean": float(np.nanmean(rho)) if rho else float("nan"),
                            "frac_gt_6": float(np.mean(np.array(rho) > 0.6)) if rho else float("nan"),
                            "n": len(rho)},
           "runtime_s": round(time.time() - t0, 1)}
    fn = args.out or f"R28E_{tag}_b{B}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[{tag} b{B}] sel {out['selected']['rel']*100:+.1f}% "
          f"(t={out['selected']['t']:+.1f}, win {out['selected']['win']}/{out['selected']['n']}, "
          f"sensel {out['selected']['sensel']:.1f}) "
          f"vs strong {strong.mean():.4f}; rho={out['sel_rank_rho']['mean']:.2f} "
          f"| {out['runtime_s']}s -> {fn}", flush=True)
    # 便于对照：事后最优
    if args.grid_outer:
        best_c = min(res, key=lambda k: res[k]["M4a"])
        print(f"    post-hoc best {best_c}: {res[best_c]['M4a']:.4f} "
              f"({res[best_c]['rel']*100:+.1f}%, sensel {res[best_c]['sensel']:.1f})", flush=True)


if __name__ == "__main__":
    main()

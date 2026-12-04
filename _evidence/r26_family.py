# -*- coding: utf-8 -*-
"""R26 主算法：预算守恒的 s-冗余全扫描族（coverage-constrained redundancy rotation）。

族定义（唯一参数 s = 每次访问某区时读几个 sensel）
----------------------------------------------------
每帧读 n_cov = min(nreg, 18 // s) 个区，每区 s 个 sensel ⇒ 每帧恰 18 个 sensel（预算守恒）；
相位 P = ceil(nreg / n_cov)，逐帧轮转 ⇒ 每个区在任意 P 个连续帧内必被访问一次。
s=1 即 R26 的 rot18（每帧全覆盖、每区 1 点）；
s=2 即 ph2（每帧半覆盖、每区 2 点，2 帧覆盖完）；
s→∞ 即 half2（每帧 9 区 2 点，但永久 9 区盲——**不满足全扫描约束**，只作对照）。

因此 s 是一个纯粹的「频率—精度」兑换率：staleness 上界 s-1 帧，测量冗余 s 点/次，
两者在同一 18 sensel/帧 预算下互相挤压。最优 s 由份额的帧间自相关 ρ 与单点测量信噪比共同决定。

解码器
------
pass   : 未读区用折内先验均值（无学习）
carry  : 未读区沿用上次实读值（零学习、纯时序基线）
cs     : 份额纠正网络（TemporalMLP, share 模式，只预测未读区）
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

import r26_lib as X
import r26_mlp as M
import r24_lib as R
import r25_lib as Q


def cfg_name(s, dec):
    return f"s{s}|{dec}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--ss", default="1,2,3,6")
    ap.add_argument("--decs", default="pass,carry")
    ap.add_argument("--cs", action="store_true", help="额外跑 cs（需要训练网络，慢）")
    ap.add_argument("--n_train_folds", type=int, default=5)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--budget", type=int, default=18, help="每帧 sensel 预算")
    ap.add_argument("--replace_all", action="store_true",
                    help="cs 网络整帧重写（R26 阶梯里 EGO 的强配置），否则只补未读区")
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)
    if args.folds:
        keys = keys[: args.folds]
    nreg = ds.nreg
    get = R.get(ds)
    ss = [int(x) for x in args.ss.split(",")]
    decs = args.decs.split(",")
    if args.cs and "cs" not in decs:
        decs.append("cs")

    cfgs = ["half2|mean", "half2|ucb"]
    for s in ss:
        for d in decs:
            cfgs.append(cfg_name(s, d))
    per = {c: [] for c in cfgs}
    sens = {c: [] for c in cfgs}
    m2 = {c: [] for c in cfgs}
    meta = {}

    for fi, g in enumerate(keys):
        ctx = X.fold_ctx(ds, g)
        tot, sd, prior = ctx["tot"], ctx["sd"], ctx["prior_m"]
        need_k = sorted({1, 2} | set(ss))
        banks = R.bank(tot, ds, ks=tuple(need_k))
        sub2, a2, b2 = banks[2]
        sub1, a1, b1 = banks[1]
        order = [int(r) for r in np.argsort(-b2)]
        recs = get(g)
        regs9 = Q.static_regions(b2)

        def run(pol, dec, aa, bb):
            o = X.run_seq(recs, pol, dec, nreg, aa, bb)
            return float(o["M4a"]), float(o["mean_nodes_per_frame"]), float(o["M2"])

        def put(c, trip):
            per[c].append(trip[0]); sens[c].append(trip[1]); m2[c].append(trip[2])

        put("half2|mean", run(Q.StaticPolicy(regs9, ctx["sub"]), X.SeqMean(prior), a2, b2))
        put("half2|ucb", run(Q.UCBPolicy(ctx["sub"], b2, sd, m=Q.M_REG, beta=0.5),
                   X.WrapR25(Q.InterceptPrior(b2)), a2, b2))

        seqs = None
        for s in ss:
            sub_s, a_s, b_s = banks[s]
            subn = [list(sub_s[r]) for r in range(nreg)]
            n_cov = max(1, min(nreg, args.budget // s))
            P = int(math.ceil(nreg / n_cov))
            phases = X.phases_balanced(nreg, P, order)
            pol = X.PhasePolicy(subn, phases)
            meta[s] = {"n_cov": n_cov, "P": P, "phase_sizes": [len(p) for p in phases],
                       "k": s, "sensel_target": n_cov * s}
            if "pass" in decs:
                put(cfg_name(s, "pass"), run(pol, X.SeqMean(prior), a_s, b_s))
            if "carry" in decs:
                put(cfg_name(s, "carry"), run(pol, X.CarryDec(prior), a_s, b_s))
            if "cs" in decs:
                if seqs is None:
                    tr = [k for k in sorted(ds.folds) if k != g][: args.n_train_folds]
                    seqs = [(r[1], r[2]) for k in tr for r in get(k)[:2]]
                net = M.TemporalMLP(prior, sd, a_s, b_s, mode="share", epochs=args.epochs,
                                    h=128, seed=700 + 10 * fi + s, use_ctx=True,
                                    replace_all=bool(args.replace_all))
                net.fit(seqs, subn, a_s, b_s, P_list=(1, 2, 3), seed=700 + 10 * fi + s,
                        max_frames=args.frames)
                put(cfg_name(s, "cs"), run(pol, net, a_s, b_s))
        print(f"  {tag} fold {g} " + " ".join(f"{c}={per[c][-1]:.4f}" for c in cfgs), flush=True)

    base = np.array(per["half2|mean"], float)
    ucb = np.array(per["half2|ucb"], float)
    res = {}
    for c in cfgs:
        v = np.array(per[c], float)
        ok = np.isfinite(v) & np.isfinite(base)
        d = v[ok] - base[ok]
        n = int(ok.sum())
        se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        ok2 = np.isfinite(v) & np.isfinite(ucb)
        d2 = v[ok2] - ucb[ok2]
        se2 = float(d2.std(ddof=1) / np.sqrt(d2.size)) if d2.size > 1 else float("nan")
        strong = np.minimum(base[ok], ucb[ok]) if ok.sum() == ok2.sum() else None
        res[c] = {"M4a": float(np.nanmean(v)),
                  "delta_vs_mean": float(d.mean()) if n else float("nan"),
                  "rel_vs_mean": float(d.mean() / base[ok].mean()) if n else float("nan"),
                  "t_vs_mean": float(d.mean() / se) if se and se > 0 else float("nan"),
                  "win_vs_mean": int((d < 0).sum()),
                  "delta_vs_ucb": float(d2.mean()) if d2.size else float("nan"),
                  "rel_vs_ucb": float(d2.mean() / ucb[ok2].mean()) if d2.size else float("nan"),
                  "t_vs_ucb": float(d2.mean() / se2) if se2 and se2 > 0 else float("nan"),
                  "win_vs_ucb": int((d2 < 0).sum()),
                  "n": n, "sensel": float(np.mean(sens[c])),
                  "M2": float(np.nanmean(m2[c])),
                  "saving_vs_18": float(1.0 - np.mean(sens[c]) / 18.0)
                  , "budget": int(args.budget)}
    # 逐折配对：相对「两条基线取逐折最小」的强基线
    strong = np.minimum(base, ucb)
    for c in cfgs:
        v = np.array(per[c], float)
        ok = np.isfinite(v) & np.isfinite(strong)
        d3 = v[ok] - strong[ok]
        se3 = float(d3.std(ddof=1) / np.sqrt(d3.size)) if d3.size > 1 else float("nan")
        res[c]["rel_vs_strong"] = float(d3.mean() / strong[ok].mean()) if d3.size else float("nan")
        res[c]["delta_vs_strong"] = float(d3.mean()) if d3.size else float("nan")
        res[c]["t_vs_strong"] = float(d3.mean() / se3) if se3 and se3 > 0 else float("nan")
        res[c]["win_vs_strong"] = int((d3 < 0).sum())
        m2a = np.array(m2[c], float)
        okm = np.isfinite(m2a) & np.isfinite(np.array(m2["half2|mean"], float))
        res[c]["rel_M2_vs_mean"] = (float((m2a[okm] - np.array(m2["half2|mean"])[okm]).mean()
                                        / np.array(m2["half2|mean"])[okm].mean())
                                    if okm.any() else float("nan"))

    out = {"db": tag, "n_folds": len(keys), "nreg": nreg, "ss": ss, "decs": decs,
           "family_meta": meta, "configs": cfgs, "results": res,
           "note": ("s-冗余全扫描族：每帧恰 18 sensel；n_cov=18//s 区/帧，每区 s 点，"
                    "P=ceil(nreg/n_cov) 帧覆盖完。M4a 越低越好；强基线=逐折 min(half2|mean, half2|ucb)。"),
           "runtime_s": round(time.time() - t0, 1)}
    fn = f"R26I_FAMILY_{tag}{'_RW' if args.replace_all else ''}{'' if args.budget==18 else f'_b{args.budget}'}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for c in cfgs:
        r = res[c]
        print(f"  {c:12s} M4a={r['M4a']:.4f} vs_mean {r['rel_vs_mean']*100:+6.1f}% "
              f"vs_strong {r['rel_vs_strong']*100:+6.1f}% (t={r['t_vs_strong']:+.1f}, "
              f"win {r['win_vs_strong']}/{r['n']}) sensel={r['sensel']:.1f} "
              f"M2={r['M2']:.4f} ({r['rel_M2_vs_mean']*100:+.1f}%)", flush=True)
    print(f"[{tag}] {out['runtime_s']}s -> {fn}", flush=True)


if __name__ == "__main__":
    main()

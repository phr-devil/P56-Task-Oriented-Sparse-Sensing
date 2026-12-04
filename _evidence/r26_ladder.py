# -*- coding: utf-8 -*-
"""R26 读出量阶梯：覆盖轮转 + 份额纠正网络。

每帧 sensel 数 S ∈ {18, 12, 9, 6}：
  S=18  每帧全覆盖（每区 1 点）
  S=12  3 相位轮转（每区每 3 帧覆盖 2 次，18*2/3 = 12）
  S=9   2 相位轮转（每区每 2 帧 1 次）
  S=6   3 相位轮转（每区每 3 帧 1 次）
每种 S 有两个解码器：pass（未读区用按区均值）与 cs（份额纠正网络，replace_all）。
网络训练用与部署相同的年龄分布 P_list=(1,2,3)。
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import r26_lib as X
import r26_mlp as M
import r24_lib as R
import r25_lib as Q
import r26_main as MAIN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--n_train_folds", type=int, default=5)
    ap.add_argument("--frames", type=int, default=80)
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--levels", default="18,12,9,6")
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)
    if args.folds:
        keys = keys[: args.folds]
    nreg = ds.nreg
    get = R.get(ds)
    levels = [int(x) for x in args.levels.split(",")]

    cfgs = ["half2|mean", "half2|ucb"]
    for S in levels:
        cfgs += [f"rot{S}|pass", f"rot{S}|cs"]
    per = {c: [] for c in cfgs}
    nodes = {c: [] for c in cfgs}

    for fi, g in enumerate(keys):
        ctx = X.fold_ctx(ds, g)
        tot, sd, prior = ctx["tot"], ctx["sd"], ctx["prior_m"]
        banks = {k: R.bank(tot, ds, ks=(k,))[k] for k in (1, 2, 3)}
        sub2, a2, b2 = banks[2]
        sub1, a1, b1 = banks[1]
        order = [int(r) for r in np.argsort(-b2)]
        recs = get(g)
        regs9 = Q.static_regions(b2)

        def run(pol, dec, aa, bb):
            o = X.run_seq(recs, pol, dec, nreg, aa, bb)
            return float(o["M4a"]), float(o["mean_nodes_per_frame"])

        v, n = run(Q.StaticPolicy(regs9, ctx["sub"]), X.SeqMean(prior), a2, b2)
        per["half2|mean"].append(v); nodes["half2|mean"].append(n)
        v, n = run(Q.UCBPolicy(ctx["sub"], b2, sd, m=Q.M_REG, beta=0.5),
                   X.WrapR25(Q.InterceptPrior(b2)), a2, b2)
        per["half2|ucb"].append(v); nodes["half2|ucb"].append(n)

        tr = [k for k in sorted(ds.folds) if k != g][: args.n_train_folds]
        seqs = [(r[1], r[2]) for k in tr for r in get(k)[:2]]

        for S in levels:
            if S >= nreg:
                k = MAIN.alloc_cover_first(nreg, 18, order)
                subS, aS, bS = MAIN.setup_read(k, banks, order, None)
                polS = MAIN.AllocPolicy(subS, k)
            else:
                P = int(np.ceil(nreg / S))
                # 取最小 P 使 S*P 为 nreg 的整数倍（均衡轮转）
                P0 = P
                while (S * P) % nreg != 0 and P < 3 * nreg:
                    P += 1
                subS = [list(sub1[r])[:1] for r in range(nreg)]
                aS, bS = a1, b1
                polS = X.RotatePolicy(subS, nreg, S, P)
            v, n = run(polS, X.SeqMean(prior), aS, bS)
            per[f"rot{S}|pass"].append(v); nodes[f"rot{S}|pass"].append(n)
            d = M.TemporalMLP(prior, sd, aS, bS, mode="share", epochs=args.epochs,
                              h=128, seed=700 + 10 * fi + S, use_ctx=True, replace_all=True)
            d.fit(seqs, subS, aS, bS, P_list=(1, 2, 3), seed=700 + 10 * fi + S,
                  max_frames=args.frames)
            v, n = run(polS, d, aS, bS)
            per[f"rot{S}|cs"].append(v); nodes[f"rot{S}|cs"].append(n)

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
        res[c] = {"M4a": float(np.nanmean(v)),
                  "delta_vs_mean": float(d.mean()) if n else float("nan"),
                  "rel_vs_mean": float(d.mean() / base[ok].mean()) if n else float("nan"),
                  "t_vs_mean": float(d.mean() / se) if se and se > 0 else float("nan"),
                  "win_vs_mean": int((d < 0).sum()),
                  "delta_vs_ucb": float(d2.mean()) if d2.size else float("nan"),
                  "rel_vs_ucb": float(d2.mean() / ucb[ok2].mean()) if d2.size else float("nan"),
                  "t_vs_ucb": float(d2.mean() / se2) if se2 and se2 > 0 else float("nan"),
                  "win_vs_ucb": int((d2 < 0).sum()),
                  "n": n, "sensel": float(np.mean(nodes[c])),
                  "saving": float(1.0 - np.mean(nodes[c]) / 18.0)}
    out = {"db": tag, "n_folds": len(keys), "nreg": nreg, "levels": levels,
           "configs": cfgs, "results": res, "runtime_s": round(time.time() - t0, 1)}
    fn = f"R26E_LADDER_{tag}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for c in cfgs:
        r = res[c]
        print(f"  {c:14s} M4a={r['M4a']:.4f} vs_mean {r['rel_vs_mean']*100:+6.1f}% "
              f"(t={r['t_vs_mean']:+.1f}) vs_ucb {r['rel_vs_ucb']*100:+6.1f}% "
              f"(t={r['t_vs_ucb']:+.1f}, win {r['win_vs_ucb']}/{r['n']}) sensel={r['sensel']:.0f} "
              f"({r['saving']*100:.0f}%)", flush=True)
    print(f"[{tag}] {out['runtime_s']}s -> {fn}", flush=True)


if __name__ == "__main__":
    main()

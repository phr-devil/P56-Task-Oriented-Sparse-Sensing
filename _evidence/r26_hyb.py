# -*- coding: utf-8 -*-
"""R26 混合分配：热区常驻 + 冷区轮转（"扫描"式读出）。

动机：D1 有 79% 的区在多数帧为零，给每个区都常驻 1 个 sensel 是浪费；
但完全按价值分配又会拉大年龄（R26G 已证 wgt 比均匀轮转差）。
折中：K 个区每帧常驻，其余 (nreg-K) 个按 P 相位轮转。
每帧 sensel 数 = K + ceil((nreg-K)/P)，每区年龄 <= P-1（常驻区为 0）。

对照：half2|mean（R19–R25 默认）、half2|ucb（R25 最强基线）、rot18（全覆盖）。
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


class HybridPolicy:
    """常驻集 A（每帧读）+ 轮转集 B 按 P 相位读。"""

    def __init__(self, sub, nreg, K, P, order):
        self.sub = sub
        o = [int(r) for r in order]
        self.A = o[:K]
        rest = o[K:]
        self.sets = [rest[i::P] for i in range(P)]
        self.P = P

    def init(self, nreg, W):
        return {}

    def select(self, st, t):
        S = self.A + self.sets[t % self.P]
        return [(int(r), self.sub[int(r)]) for r in S if len(self.sub[int(r)])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--hybs", default="12:3,15:3")
    ap.add_argument("--n_train_folds", type=int, default=8)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)
    if args.folds:
        keys = keys[: args.folds]
    nreg = ds.nreg
    get = R.get(ds)
    hybs = []
    for tok in args.hybs.split(","):
        k, p = tok.split(":")
        hybs.append((int(k), int(p)))

    cfgs = ["half2|mean", "half2|ucb", "rot18|pass", "rot18|cs"]
    for (K, P) in hybs:
        cfgs += [f"hyb{K}p{P}|pass", f"hyb{K}p{P}|cs"]
    per = {c: [] for c in cfgs}
    sens = {c: [] for c in cfgs}

    for fi, g in enumerate(keys):
        ctx = X.fold_ctx(ds, g)
        tot, sd, prior = ctx["tot"], ctx["sd"], ctx["prior_m"]
        banks = {k: R.bank(tot, ds, ks=(k,))[k] for k in (1, 2, 3)}
        sub2, a2, b2 = banks[2]
        sub1, a1, b1 = banks[1]
        order = [int(r) for r in np.argsort(-b2)]
        recs = get(g)
        regs9 = Q.static_regions(b2)
        sub1n = [list(sub1[r])[:1] for r in range(nreg)]

        def run(pol, dec, aa=None, bb=None):
            o = X.run_seq(recs, pol, dec, nreg, a1 if aa is None else aa,
                          b1 if bb is None else bb)
            return float(o["M4a"]), float(o["mean_nodes_per_frame"])

        v, n = run(Q.StaticPolicy(regs9, ctx["sub"]), X.SeqMean(prior), a2, b2)
        per["half2|mean"].append(v); sens["half2|mean"].append(n)
        v, n = run(Q.UCBPolicy(ctx["sub"], b2, sd, m=Q.M_REG, beta=0.5),
                   X.WrapR25(Q.InterceptPrior(b2)), a2, b2)
        per["half2|ucb"].append(v); sens["half2|ucb"].append(n)

        polR = MAIN.AllocPolicy(sub1n, np.ones(nreg, int))
        v, n = run(polR, X.SeqMean(prior))
        per["rot18|pass"].append(v); sens["rot18|pass"].append(n)

        tr = [k for k in sorted(ds.folds) if k != g][: args.n_train_folds]
        seqs = [(r[1], r[2]) for k in tr for r in get(k)[:2]]
        net = M.TemporalMLP(prior, sd, a1, b1, mode="share", epochs=args.epochs,
                            h=128, seed=900 + fi, use_ctx=True, replace_all=True)
        net.fit(seqs, sub1n, a1, b1, P_list=(1, 2, 3), seed=900 + fi, max_frames=args.frames)
        v, n = run(polR, net)
        per["rot18|cs"].append(v); sens["rot18|cs"].append(n)

        for (K, P) in hybs:
            polH = HybridPolicy(sub1n, nreg, K, P, order)
            v, n = run(polH, X.SeqMean(prior))
            per[f"hyb{K}p{P}|pass"].append(v); sens[f"hyb{K}p{P}|pass"].append(n)
            v, n = run(polH, net)
            per[f"hyb{K}p{P}|cs"].append(v); sens[f"hyb{K}p{P}|cs"].append(n)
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
                  "rel_vs_mean": float(d.mean() / base[ok].mean()),
                  "t_vs_mean": float(d.mean() / se) if se and se > 0 else float("nan"),
                  "win_vs_mean": int((d < 0).sum()),
                  "delta_vs_ucb": float(d2.mean()),
                  "rel_vs_ucb": float(d2.mean() / ucb[ok2].mean()) if d2.size else float("nan"),
                  "t_vs_ucb": float(d2.mean() / se2) if se2 and se2 > 0 else float("nan"),
                  "win_vs_ucb": int((d2 < 0).sum()),
                  "n": n, "sensel": float(np.mean(sens[c])),
                  "saving": float(1.0 - np.mean(sens[c]) / 18.0)}
    out = {"db": tag, "n_folds": len(keys), "nreg": nreg, "hybs": hybs,
           "configs": cfgs, "results": res, "runtime_s": round(time.time() - t0, 1)}
    fn = f"R26H_HYB_{tag}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for c in cfgs:
        r = res[c]
        print(f"  {c:14s} M4a={r['M4a']:.4f} vs_mean {r['rel_vs_mean']*100:+6.1f}% "
              f"vs_ucb {r['rel_vs_ucb']*100:+6.1f}% (t={r['t_vs_ucb']:+.1f}, win {r['win_vs_ucb']}/{r['n']}) "
              f"sensel={r['sensel']:.0f} ({r['saving']*100:.0f}%)", flush=True)
    print(f"[{tag}] {out['runtime_s']}s -> {fn}", flush=True)


if __name__ == "__main__":
    main()

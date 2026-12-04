# -*- coding: utf-8 -*-
"""R26 最终实验：覆盖优先分配 + 全覆盖份额纠正网络（Branch A 主结果）。

对照（同折配对）
----------------
half2|mean        9 区 x 2 点 + 按区均值（R19–R25 的默认配置）
half2|ucb         UCB 选点 + b2（R25 最强基线）
cover1|pass       18 区各 1 点（裸配置，无学习）
cover1|cs_all     18 区各 1 点 + 份额纠正网络（整帧上下文）
b12|pass          12 sensel（-33%）：12 区各 1 点 + 6 区均值
b12|cs_pred       12 sensel + 网络只补未读区
b12|cs_all        12 sensel + 网络重写全部 18 区
b6|cs_all         6 sensel（-67%）：极端压缩检验

指标一律 M4a（r24_lib.score）。网络只用训练折（4–6 个训练 fold）的密集真值训练。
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
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)
    if args.folds:
        keys = keys[: args.folds]
    nreg = ds.nreg
    get = R.get(ds)

    cfgs = ["half2|mean", "half2|ucb", "cover1|pass", "cover1|cs_all",
            "b12|pass", "b12|cs_pred", "b12|cs_all", "b6|cs_all"]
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

        kF = MAIN.alloc_cover_first(nreg, 18, order)
        subF, aF, bF = MAIN.setup_read(kF, banks, order, None)
        polF = MAIN.AllocPolicy(subF, kF)

        k12 = MAIN.alloc_fixed(nreg, min(12, nreg), 12, order)
        sub12, a12, b12 = MAIN.setup_read(k12, banks, order, None)
        pol12 = MAIN.AllocPolicy(sub12, k12)

        k6 = MAIN.alloc_fixed(nreg, min(6, nreg), 6, order)
        sub6, a6, b6 = MAIN.setup_read(k6, banks, order, None)
        pol6 = MAIN.AllocPolicy(sub6, k6)

        def run(pol, dec, aa, bb):
            o = X.run_seq(recs, pol, dec, nreg, aa, bb)
            return float(o["M4a"]), float(o["mean_nodes_per_frame"])

        v, n = run(Q.StaticPolicy(regs9, ctx["sub"]), X.SeqMean(prior), a2, b2)
        per["half2|mean"].append(v); nodes["half2|mean"].append(n)
        v, n = run(Q.UCBPolicy(ctx["sub"], b2, sd, m=Q.M_REG, beta=0.5),
                   X.WrapR25(Q.InterceptPrior(b2)), a2, b2)
        per["half2|ucb"].append(v); nodes["half2|ucb"].append(n)
        v, n = run(polF, X.SeqMean(prior), aF, bF)
        per["cover1|pass"].append(v); nodes["cover1|pass"].append(n)
        v, n = run(pol12, X.SeqMean(prior), a12, b12)
        per["b12|pass"].append(v); nodes["b12|pass"].append(n)

        # 训练序列（只用训练折）
        tr = [k for k in sorted(ds.folds) if k != g][: args.n_train_folds]
        seqs = [(r[1], r[2]) for k in tr for r in get(k)[:2]]

        def fit_net(sub, a, b, replace_all, seed):
            d = M.TemporalMLP(prior, sd, a, b, mode="share", epochs=args.epochs,
                              h=128, seed=seed, use_ctx=True, replace_all=replace_all)
            d.fit(seqs, sub, a, b, P_list=(1, 2, 3, 8), seed=seed, max_frames=args.frames)
            return d

        dF = fit_net(subF, aF, bF, True, 300 + fi)
        v, n = run(polF, dF, aF, bF)
        per["cover1|cs_all"].append(v); nodes["cover1|cs_all"].append(n)

        d12p = fit_net(sub12, a12, b12, False, 400 + fi)
        v, n = run(pol12, d12p, a12, b12)
        per["b12|cs_pred"].append(v); nodes["b12|cs_pred"].append(n)

        d12a = fit_net(sub12, a12, b12, True, 500 + fi)
        v, n = run(pol12, d12a, a12, b12)
        per["b12|cs_all"].append(v); nodes["b12|cs_all"].append(n)

        d6 = fit_net(sub6, a6, b6, True, 600 + fi)
        v, n = run(pol6, d6, a6, b6)
        per["b6|cs_all"].append(v); nodes["b6|cs_all"].append(n)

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
                  "delta_vs_half2mean": float(d.mean()) if n else float("nan"),
                  "rel_vs_half2mean": float(d.mean() / base[ok].mean()) if n else float("nan"),
                  "t_vs_half2mean": float(d.mean() / se) if se and se > 0 else float("nan"),
                  "win_vs_half2mean": int((d < 0).sum()),
                  "delta_vs_ucb": float(d2.mean()) if d2.size else float("nan"),
                  "rel_vs_ucb": float(d2.mean() / ucb[ok2].mean()) if d2.size else float("nan"),
                  "t_vs_ucb": float(d2.mean() / se2) if se2 and se2 > 0 else float("nan"),
                  "win_vs_ucb": int((d2 < 0).sum()),
                  "n": n, "nodes": float(np.mean(nodes[c])),
                  "sensel_saving_vs_18": float(1.0 - np.mean(nodes[c]) / 18.0)}
    out = {"db": tag, "n_folds": len(keys), "nreg": nreg, "configs": cfgs,
           "results": res, "runtime_s": round(time.time() - t0, 1)}
    fn = f"R26D_FINAL_{tag}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for c in cfgs:
        r = res[c]
        print(f"  {c:16s} M4a={r['M4a']:.4f} vs_mean {r['delta_vs_half2mean']:+.4f} "
              f"({r['rel_vs_half2mean']*100:+.1f}%) vs_ucb {r['delta_vs_ucb']:+.4f} "
              f"({r['rel_vs_ucb']*100:+.1f}%) sensel={r['nodes']:.0f}", flush=True)
    print(f"[{tag}] {out['runtime_s']}s -> {fn}", flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""R26 主实验：覆盖优先的 sensel 分配 + 时序补全。

预算口径（R22 taxonomy，R1 = 每帧 ≤18 个 sensel，可自由选点）：
    sum_r k_r <= budget,  k_r in {0,1,2}
R19–R25 一直用 k=(2 x 9 区)，即 18 区里有 9 个区 k_r=0（完全盲区）。
本实验的核心对照：same budget 下「全覆盖 k=1」vs「半覆盖 k=2」。

配置
----
half2|mean      9 区 x 2 点 + 按区均值先验（R25 基线，口径回归用）
half2|ucb       UCB 选点 + b2 先验（R25 最强基线）
cover1|pass     18 区各 1 点，无解码（裸配置）
cover1|smooth   上一行 + 指数平滑（alpha 由训练折内层选）
cover1|tmlp     上一行 + 时序 MLP（训练侧密集真值）
drop2|pass      16 区各 1 点 + 2 区各 2 点（同预算下牺牲 2 个区换精度）
b12cover1|pass  只有 12 个 sensel：12 区各 1 点 + 6 区时序补全（读出量 -33%）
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


# --------------------------------------------------------------- 分配
def alloc_cover_first(nreg, budget, order):
    """先给每个区 1 个 sensel，剩余按 order 依次加到 k=2。返回 k 数组。"""
    k = np.ones(nreg, int)
    used = nreg
    for r in order:
        if used >= budget:
            break
        if k[r] < 2:
            k[r] += 1
            used += 1
    return k


def alloc_fixed(nreg, covered, budget, order):
    """只覆盖前 covered 个区：先各 1，再把剩余加到这些区上（k<=2）。"""
    k = np.zeros(nreg, int)
    cov = [int(r) for r in list(order)[:covered]]
    for r in cov:
        k[r] = 1
    used = len(cov)
    for r in cov:
        if used >= budget:
            break
        if k[r] < 2:
            k[r] += 1
            used += 1
    return k


def setup_read(k, banks, order, sub_all):
    """按 k 组装 (sub, a, b)。banks: {1:(sub1,a1,b1),2:...}"""
    nreg = k.size
    sub, a, b = [], np.zeros(nreg), np.zeros(nreg)
    for r in range(nreg):
        if k[r] == 0:
            sub.append([])
            a[r], b[r] = 0.0, 0.0
            continue
        kk = min(int(k[r]), 3)
        s3, a3, b3 = banks[kk]
        sub.append(list(s3[r])[: k[r]])
        a[r], b[r] = a3[r], b3[r]
    return sub, a, b


class AllocPolicy:
    """按 k_r 选点（k=0 的区不读）。"""

    def __init__(self, sub, k):
        self.sub, self.k = sub, np.asarray(k, int)

    def init(self, nreg, W):
        return {}

    def select(self, st, t):
        return [(int(r), self.sub[r]) for r in range(len(self.k)) if self.k[r] > 0 and len(self.sub[r])]


class SmoothDec(X.SeqDecoder):
    """在全覆盖读数上做指数平滑：yhat = (1-a)*meas + a*yhat_prev（未读区直接用 yhat）。"""

    name = "smooth"

    def __init__(self, prior, sd=None, a=None, b=None, alpha=0.5):
        super().__init__(prior, sd, a, b)
        self.alpha = float(alpha)
        self.sm = None

    def reset(self):
        super().reset()
        self.sm = self.prior.copy()

    def decode(self, rd, mask, st=None):
        mf = np.asarray(mask, float)
        out = self.prior.copy()
        for r, v in rd.items():
            out[r] = v
        out = np.maximum(out, 0.0)
        sm = (1.0 - self.alpha) * out + self.alpha * self.sm
        sm[mf == 0] = self.sm[mf == 0]
        self.sm = sm.copy()
        self.last = sm.copy()
        self.last_tot = float(np.maximum(sm, 0).sum())
        self.age += 1.0
        for r in rd:
            self.age[r] = 0.0
        self.t += 1
        return sm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--tmlp", type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)
    if args.folds:
        keys = keys[: args.folds]
    nreg = ds.nreg
    get = R.get(ds)

    alphas = [0.3, 0.5, 0.7]
    cfgs = ["half2|mean", "half2|ucb", "cover1|pass", "cover1|smooth0.3",
            "cover1|smooth0.5", "cover1|smooth0.7", "drop2|pass", "b12cover1|pass"]
    if args.tmlp:
        cfgs += ["cover1|tmlp", "b12cover1|tmlp"]
    per = {c: [] for c in cfgs}
    nodes = {c: [] for c in cfgs}

    for fi, g in enumerate(keys):
        ctx = X.fold_ctx(ds, g)
        tot, sd, prior = ctx["tot"], ctx["sd"], ctx["prior_m"]
        banks = {}
        for kk in (1, 2, 3):
            banks[kk] = R.bank(tot, ds, ks=(kk,))[kk]
        sub2, a2, b2 = banks[2]
        sub1, a1, b1 = banks[1]
        order = [int(r) for r in np.argsort(-b2)]
        recs = get(g)
        regs9 = Q.static_regions(b2)

        def run(pol, dec, aa, bb):
            o = X.run_seq(recs, pol, dec, nreg, aa, bb)
            return float(o["M4a"]), float(o["mean_nodes_per_frame"])

        # --- 基线
        v, n = run(Q.StaticPolicy(regs9, ctx["sub"]), X.SeqMean(prior), a2, b2)
        per["half2|mean"].append(v); nodes["half2|mean"].append(n)
        v, n = run(Q.UCBPolicy(ctx["sub"], b2, sd, m=Q.M_REG, beta=0.5),
                   X.WrapR25(Q.InterceptPrior(b2)), a2, b2)
        per["half2|ucb"].append(v); nodes["half2|ucb"].append(n)

        # --- 全覆盖
        k_full = alloc_cover_first(nreg, 18, order)
        subF, aF, bF = setup_read(k_full, banks, order, None)
        polF = AllocPolicy(subF, k_full)
        v, n = run(polF, X.SeqMean(prior), aF, bF)
        per["cover1|pass"].append(v); nodes["cover1|pass"].append(n)
        for al in alphas:
            v, n = run(polF, SmoothDec(prior, alpha=al), aF, bF)
            per[f"cover1|smooth{al}"].append(v); nodes[f"cover1|smooth{al}"].append(n)

        # --- 牺牲 2 区换精度：16 区 x1 + 2 区 x2 = 18
        k_drop = alloc_fixed(nreg, max(nreg - 2, 3), 18, order)
        subD, aD, bD = setup_read(k_drop, banks, order, None)
        v, n = run(AllocPolicy(subD, k_drop), X.SeqMean(prior), aD, bD)
        per["drop2|pass"].append(v); nodes["drop2|pass"].append(n)

        # --- 读出量 -33%：12 sensel
        k12 = alloc_fixed(nreg, min(12, nreg), 12, order)
        sub12, a12, b12 = setup_read(k12, banks, order, None)
        pol12 = AllocPolicy(sub12, k12)
        v, n = run(pol12, X.SeqMean(prior), a12, b12)
        per["b12cover1|pass"].append(v); nodes["b12cover1|pass"].append(n)

        # --- 时序 MLP：每折训练一次（只用**训练折**序列），供两个覆盖配置共用
        if args.tmlp:
            tr_keys = [k for k in sorted(ds.folds) if k != g][:4]
            seqs = []
            for k in tr_keys:
                for rec in get(k)[:2]:
                    seqs.append((rec[1], rec[2]))
            if seqs:
                mlp = M.TemporalMLP(prior, sd, aF, bF, mode="joint", lam=1.0,
                                    epochs=18, h=96, seed=100 + fi)
                mlp.fit(seqs, subF, aF, bF, P_list=(1, 2, 3), seed=100 + fi, max_frames=45)
                v, n = run(polF, mlp, aF, bF)
                per["cover1|tmlp"].append(v); nodes["cover1|tmlp"].append(n)
                mlp2 = M.TemporalMLP(prior, sd, a12, b12, mode="joint", lam=1.0,
                                     epochs=18, h=96, seed=200 + fi)
                mlp2.net = mlp.net          # 同 nreg、同特征维度 => 权重可迁移
                v, n = run(pol12, mlp2, a12, b12)
                per["b12cover1|tmlp"].append(v); nodes["b12cover1|tmlp"].append(n)
            else:
                per["cover1|tmlp"].append(float("nan")); nodes["cover1|tmlp"].append(float("nan"))
                per["b12cover1|tmlp"].append(float("nan")); nodes["b12cover1|tmlp"].append(float("nan"))

        print(f"  {tag} fold {g} " + " ".join(f"{c}={per[c][-1]:.4f}" for c in cfgs), flush=True)

    base = np.array(per["half2|mean"], float)
    ref_ucb = np.array(per["half2|ucb"], float)
    res = {}
    for c in cfgs:
        v = np.array(per[c], float)
        ok = np.isfinite(v) & np.isfinite(base)
        d = v[ok] - base[ok]
        n = int(ok.sum())
        se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        ok2 = np.isfinite(v) & np.isfinite(ref_ucb)
        d2 = v[ok2] - ref_ucb[ok2]
        se2 = float(d2.std(ddof=1) / np.sqrt(max(d2.size, 1))) if d2.size > 1 else float("nan")
        res[c] = {"M4a": float(np.nanmean(v)),
                  "delta_vs_half2mean": float(d.mean()) if n else float("nan"),
                  "t_vs_half2mean": float(d.mean() / se) if se and se > 0 else float("nan"),
                  "win_vs_half2mean": int((d < 0).sum()),
                  "delta_vs_ucb": float(d2.mean()) if d2.size else float("nan"),
                  "t_vs_ucb": float(d2.mean() / se2) if se2 and se2 > 0 else float("nan"),
                  "win_vs_ucb": int((d2 < 0).sum()),
                  "n": n, "nodes": float(np.mean(nodes[c])),
                  "rel_vs_half2mean": float(d.mean() / base[ok].mean()) if n else float("nan")}
    out = {"db": tag, "n_folds": len(keys), "nreg": nreg, "budget": 18,
           "configs": cfgs, "results": res, "runtime_s": round(time.time() - t0, 1),
           "note": "M4a 越低越好；delta 为同折配对差；nodes = 每帧平均 sensel 数"}
    fn = f"R26C_MAIN_{tag}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[{tag}] " + " ".join(f"{c}:{res[c]['M4a']:.4f}" for c in cfgs), flush=True)
    print(f"[{tag}] d-vs-mean " + " ".join(f"{c}:{res[c]['delta_vs_half2mean']:+.4f}" for c in cfgs), flush=True)
    print(f"[{tag}] nodes " + " ".join(f"{c}:{res[c]['nodes']:.0f}" for c in cfgs), flush=True)
    print(f"[{tag}] {out['runtime_s']}s -> {fn}", flush=True)


if __name__ == "__main__":
    main()

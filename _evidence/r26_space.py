# -*- coding: utf-8 -*-
"""R26 空间预算探针：把 18 个读出通道在「覆盖区数 c」与「每区节点数 k」之间分配。

c*k <= 18。已有配置是 c=9,k=2（R19–R25 全部在此基础上）。
本探针检验：在固定通道预算下，**覆盖**与**精度**哪个更值钱，
以及「全覆盖 + 时序融合」是否优于「半覆盖 + 高精度」。

  c=6,k=3   6 区 x 3 节点（半覆盖、高精度）
  c=9,k=2   现状
  c=12,k=1.5 12 区（6 区 2 节点 + 6 区 1 节点）
  c=18,k=1  全覆盖、每区 1 通道（最贴近 P + 18 通道、每区 1 路的硬件模型）
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import r26_lib as X
import r24_lib as R
import r25_lib as Q


class FullPolicy:
    """每帧读给定 region->node 子集（静态全覆盖）。"""

    def __init__(self, sub, regions):
        self.sub = sub
        self.regions = list(regions)

    def init(self, nreg, W):
        return {}

    def select(self, st, t):
        return [(int(r), self.sub[int(r)]) for r in self.regions]


class PassDec(X.SeqDecoder):
    """全覆盖：未读区回落先验（正常情况没有未读区）。"""

    name = "pass"

    def decode(self, rd, mask, st=None):
        out = self.prior.copy()
        for r, v in rd.items():
            out[r] = v
        self.last = out.copy()
        self.last_tot = float(np.maximum(out, 0).sum())
        self.age += 1.0
        for r in rd:
            self.age[r] = 0.0
        self.t += 1
        return out


def mix_sub(sub2, sub1, n_two, order, nreg):
    """前 n_two 个区用 2 节点，其余用 1 节点；返回 (subsets, mask_of_k)。"""
    sub = []
    kk = np.zeros(nreg, int)
    for r in range(nreg):
        if r in set(order[:n_two]) and len(sub2[r]):
            sub.append(list(sub2[r])[:2])
            kk[r] = 2
        else:
            sub.append(list(sub1[r])[:1])
            kk[r] = 1
    return sub, kk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--folds", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)
    if args.folds:
        keys = keys[: args.folds]
    nreg = ds.nreg
    get = R.get(ds)

    cfgs = ["c6k3|mean", "c6k3|zero", "c9k2|mean", "c18k1|pass",
            "c12k15|mean", "c12k15|zero"]
    per = {c: [] for c in cfgs}
    nodes = {c: [] for c in cfgs}

    for g in keys:
        ctx = X.fold_ctx(ds, g)
        tot, sd = ctx["tot"], ctx["sd"]
        sub3, a3, b3 = R.bank(tot, ds, ks=(3,))[3]
        sub2, a2, b2 = R.bank(tot, ds, ks=(2,))[2]
        sub1, a1, b1 = R.bank(tot, ds, ks=(1,))[1]
        prior = ctx["prior_m"]
        order = np.argsort(-b2)
        recs = get(g)
        top6 = [int(r) for r in order[:6]]
        top9 = [int(r) for r in order[:9]]

        def run(pol, dec, aa, bb):
            o = X.run_seq(recs, pol, dec, nreg, aa, bb)
            return float(o["M4a"]), float(o["mean_nodes_per_frame"])

        v, n = run(FullPolicy(sub3, top6), X.SeqMean(prior), a3, b3)
        per["c6k3|mean"].append(v); nodes["c6k3|mean"].append(n)
        v, n = run(FullPolicy(sub3, top6), X.SeqZero(prior), a3, b3)
        per["c6k3|zero"].append(v); nodes["c6k3|zero"].append(n)

        v, n = run(FullPolicy(sub2, top9), X.SeqMean(prior), a2, b2)
        per["c9k2|mean"].append(v); nodes["c9k2|mean"].append(n)

        v, n = run(FullPolicy(sub1, list(range(nreg))), PassDec(prior), a1, b1)
        per["c18k1|pass"].append(v); nodes["c18k1|pass"].append(n)

        # c=12：6 个 2 节点 + 6 个 1 节点 = 18
        subM, kk = mix_sub(sub2, sub1, 6, order, nreg)
        aM = np.where(kk == 2, a2, a1)
        bM = np.where(kk == 2, b2, b1)
        regs12 = [int(r) for r in order[:12]]
        v, n = run(FullPolicy(subM, regs12), X.SeqMean(prior), aM, bM)
        per["c12k15|mean"].append(v); nodes["c12k15|mean"].append(n)
        v, n = run(FullPolicy(subM, regs12), X.SeqZero(prior), aM, bM)
        per["c12k15|zero"].append(v); nodes["c12k15|zero"].append(n)
        print(f"  {tag} fold {g} " + " ".join(f"{c}={per[c][-1]:.4f}" for c in cfgs), flush=True)

    base = np.array(per["c9k2|mean"], float)
    res = {}
    for c in cfgs:
        v = np.array(per[c], float)
        ok = np.isfinite(v) & np.isfinite(base)
        d = v[ok] - base[ok]
        n = int(ok.sum())
        se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        res[c] = {"M4a": float(np.nanmean(v)), "delta": float(d.mean()) if n else float("nan"),
                  "t": float(d.mean() / se) if se and se > 0 else float("nan"),
                  "win": int((d < 0).sum()), "n": n,
                  "nodes": float(np.mean(nodes[c]))}
    out = {"db": tag, "n_folds": len(keys), "results": res,
           "runtime_s": round(time.time() - t0, 1)}
    fn = f"R26B_SPACE_{tag}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[{tag}] " + " ".join(f"{c}:{res[c]['M4a']:.4f}({res[c]['delta']:+.4f})" for c in cfgs), flush=True)
    print(f"[{tag}] nodes " + " ".join(f"{c}:{res[c]['nodes']:.1f}" for c in cfgs), flush=True)
    print(f"[{tag}] {out['runtime_s']}s -> {fn}", flush=True)


if __name__ == "__main__":
    main()

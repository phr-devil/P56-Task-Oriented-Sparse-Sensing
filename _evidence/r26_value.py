# -*- coding: utf-8 -*-
"""R26 Branch B：反事实功能信息价值（模型式，非 bandit）。

价值定义（与指令一致）
    V(H, a=r) = E[ L_baseline − L_action | H, a=r ]
其中 L 取 M4a 同口径的份额 L1。用**训练侧**估计两项：
    L_baseline(r) = E| s_r(t) − s_r(t−gap_r) |      （若不读 r，沿用上次观测）
    L_action(r)   = 0                                （读了 r，该区误差归零）
=> V(H, a=r) ≈ 陈旧代价表 tab[r, gap_r]（按区、按 gap 的份额变化幅度，训练折统计）。
决策：每帧按 V 降序读 B 个区（B 可等于预算上限），其余区 carry。

这是"预测陈旧代价"而非 σ 排序，也不含 UCB 的奖励历史；但仍是**逐帧贪心**，
因此必须与「固定轮转」和「全覆盖」做对照——R25 已证明 σ 排序的逐帧贪心有害，
本轮检验"换成有物理含义的陈旧代价"是否改变结论。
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


def stale_table(seqs, nreg, gaps=(1, 2, 3, 4, 6, 8)):
    """tab[r, g] = 训练折上 |s_r(t) − s_r(t−g)| 的均值（份额空间）。"""
    acc = {g: np.zeros(nreg) for g in gaps}
    cnt = {g: 0 for g in gaps}
    for Rt, _X in seqs:
        y = np.asarray(Rt, float)
        M_ = y.sum(axis=0)
        ok = M_ > 0
        if ok.sum() < 10:
            continue
        s = y[:, ok] / M_[ok]
        W = s.shape[1]
        for g in gaps:
            if W <= g + 2:
                continue
            d = np.abs(s[:, g:] - s[:, :-g]).mean(axis=1)
            acc[g] += d
            cnt[g] += 1
    out = np.zeros((nreg, len(gaps)))
    for i, g in enumerate(gaps):
        if cnt[g]:
            out[:, i] = acc[g] / cnt[g]
    return out, list(gaps)


class ValuePolicy:
    """按预测陈旧代价排序，每帧读前 B 个区（B 固定），其余 carry。"""

    def __init__(self, sub, tab, gaps, B, min_read=None):
        self.sub = sub
        self.tab = tab
        self.gaps = list(gaps)
        self.B = int(B)
        self.min_read = int(min_read if min_read is not None else B)
        self.nreg = tab.shape[0]

    def init(self, nreg, W):
        return {"gap": np.full(nreg, float(max(self.gaps)))}

    def value(self, gap):
        gi = [int(np.argmin(np.abs(np.asarray(self.gaps) - g))) for g in gap]
        return self.tab[np.arange(self.nreg), gi]

    def select(self, st, t):
        v = self.value(np.minimum(st["gap"], max(self.gaps)))
        A = list(np.argsort(-v)[: self.B])
        return [(int(r), self.sub[int(r)]) for r in A if len(self.sub[int(r)])]

    def observe(self, st, rd):
        st["gap"] += 1.0
        for r in rd:
            st["gap"][r] = 0.0


class StaleDec(X.SeqDecoder):
    """未读区沿用上次观测（carry），读区用精确值。"""

    name = "carry"

    def decode(self, rd, mask, st=None):
        prev = self.last.copy()
        out = prev.copy()
        for r, v in rd.items():
            out[r] = v
        out = np.maximum(out, 0.0)
        self.last = out.copy()
        self.last_tot = float(np.maximum(out, 0).sum())
        self.age += 1.0
        for r in rd:
            self.age[r] = 0.0
        self.t += 1
        return out




def weighted_phases(tab, gaps, nreg, n_cov, P, alpha=1.0):
    """按训练侧波动性分配覆盖频次（集合级、非短视的"排班"决策）。

    波动性 v_r = tab[r, gap=1]（相邻帧份额变化幅度）。覆盖次数 m_r ∝ v_r^alpha，
    归一化到总槽位 n_cov*P；再用最大余数法取整并构造相位集合。
    """
    v = tab[:, 0].copy()
    if v.sum() <= 0:
        v = np.ones(nreg)
    w = np.power(np.maximum(v, 1e-9), alpha)
    slots = n_cov * P
    m = w / w.sum() * slots
    base = np.floor(m).astype(int)
    rem = slots - base.sum()
    if rem > 0:
        order = np.argsort(-(m - base))
        for i in range(rem):
            base[order[i % nreg]] += 1
    base = np.maximum(base, 0)
    # 逐相位填充：每次取"当前欠额最大"的区
    sets = [[] for _ in range(P)]
    deficit = base.copy()
    for p in range(P):
        for _ in range(n_cov):
            cand = np.argsort(-(deficit - 0.001 * np.array([len(sets[q]) for q in range(P)]).sum()))
            pick = None
            for r in cand:
                if deficit[r] > 0 and r not in sets[p]:
                    pick = r
                    break
            if pick is None:
                for r in np.argsort(-base):
                    if r not in sets[p]:
                        pick = r
                        break
            if pick is None:
                break
            sets[p].append(int(pick))
            deficit[pick] -= 1
        sets[p] = sorted(sets[p])
    return sets

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--budgets", default="18,12,9")
    ap.add_argument("--n_train_folds", type=int, default=5)
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)
    if args.folds:
        keys = keys[: args.folds]
    nreg = ds.nreg
    get = R.get(ds)
    budgets = [int(x) for x in args.budgets.split(",")]

    cfgs = ["half2|mean", "cover1|pass"]
    for B in budgets:
        cfgs += [f"val{B}|carry", f"rot{B}|carry", f"wgt{B}|carry"]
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

        kF = MAIN.alloc_cover_first(nreg, 18, order)
        subF, aF, bF = MAIN.setup_read(kF, banks, order, None)

        tr = [k for k in sorted(ds.folds) if k != g][: args.n_train_folds]
        seqs = [(r[1], r[2]) for k in tr for r in get(k)[:2]]
        tab, gaps = stale_table(seqs, nreg)

        def run(pol, dec, aa, bb):
            o = X.run_seq(recs, pol, dec, nreg, aa, bb)
            return float(o["M4a"]), float(o["mean_nodes_per_frame"])

        v, n = run(Q.StaticPolicy(regs9, ctx["sub"]), X.SeqMean(prior), a2, b2)
        per["half2|mean"].append(v); sens["half2|mean"].append(n)
        v, n = run(MAIN.AllocPolicy(subF, kF), X.SeqMean(prior), aF, bF)
        per["cover1|pass"].append(v); sens["cover1|pass"].append(n)

        for B in budgets:
            if B >= nreg:
                continue
            v, n = run(ValuePolicy([list(sub1[r])[:1] for r in range(nreg)], tab, gaps, B),
                       StaleDec(prior), a1, b1)
            per[f"val{B}|carry"].append(v); sens[f"val{B}|carry"].append(n)
            P = int(np.ceil(nreg / B))
            while (B * P) % nreg != 0 and P < 3 * nreg:
                P += 1
            sub1n = [list(sub1[r])[:1] for r in range(nreg)]
            v, n = run(X.RotatePolicy(sub1n, nreg, B, P), StaleDec(prior), a1, b1)
            per[f"rot{B}|carry"].append(v); sens[f"rot{B}|carry"].append(n)
            S = weighted_phases(tab, gaps, nreg, B, P)
            kk = np.zeros(nreg, int)
            for st_ in S:
                for r_ in st_:
                    kk[r_] += 1
            Ppol = X.RotatePolicy(sub1n, nreg, B, P)
            Ppol.sets = S
            v, n = run(Ppol, StaleDec(prior), a1, b1)
            per[f"wgt{B}|carry"].append(v); sens[f"wgt{B}|carry"].append(n)
        print(f"  {tag} fold {g} " + " ".join(
            f"{c}={per[c][-1]:.4f}" for c in cfgs if per[c]), flush=True)

    base = np.array(per["half2|mean"], float)
    res = {}
    for c in cfgs:
        if not per[c]:
            continue
        v = np.array(per[c], float)
        ok = np.isfinite(v) & np.isfinite(base)
        d = v[ok] - base[ok]
        n = int(ok.sum())
        se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        res[c] = {"M4a": float(np.nanmean(v)),
                  "delta_vs_mean": float(d.mean()) if n else float("nan"),
                  "rel_vs_mean": float(d.mean() / base[ok].mean()) if n else float("nan"),
                  "t": float(d.mean() / se) if se and se > 0 else float("nan"),
                  "win": int((d < 0).sum()), "n": n,
                  "sensel": float(np.mean(sens[c]))}
    out = {"db": tag, "n_folds": len(keys), "budgets": budgets, "configs": list(res),
           "results": res, "runtime_s": round(time.time() - t0, 1)}
    fn = f"R26G_VALUE_{tag}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for c in res:
        r = res[c]
        print(f"  {c:14s} M4a={r['M4a']:.4f} vs_mean {r['rel_vs_mean']*100:+6.1f}% "
              f"(t={r['t']:+.1f}) sensel={r['sensel']:.0f}", flush=True)
    print(f"[{tag}] {out['runtime_s']}s -> {fn}", flush=True)


if __name__ == "__main__":
    main()

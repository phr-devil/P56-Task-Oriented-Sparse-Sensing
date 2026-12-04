# -*- coding: utf-8 -*-
"""R27：TCSA（Task-Conditioned Spatiotemporal Allocation）。

统一问题
--------
每区 r 选 (s_r, P_r)：深度（每次读几个 sensel）与更新周期（每几帧读一次）。
约束：Σ_r s_r/P_r ≤ B（每帧平均 sensel 数）；s_r ≤ |region_r|（节点容量）。
目标：min Σ_r risk_r(s_r, P_r)，risk 由**训练侧**稠密真值估出的二维表给出：

    A_r(s, L) = E_t[ ( m̂_r^{(s)}(t-L) - m_r(t) ) / M_t ]   ← 空间残差 × 时间漂移的耦合
    risk_r(s, P) = (1/P) Σ_{L=0}^{P-1} A_r(s, L)

两种目标函数：`mse`（平方）与 `cvar`（逐区 alpha 尾部均值，对齐 M4a 的 CVaR 口径）。

可分解对照
----------
uni{s}|carry    : R26 的等深度全扫描（n_cov=18//s, P=ceil(R/n_cov)），post-hoc 最优
dce_sel|carry   : 同族但 (s,P) 由训练侧规则选出（可部署，无需试跑）
tcsa|carry      : (s_r,P_r) 全异质，DP 精确解
freq|carry      : s_r≡1，仅 P_r 异质（隔离频率轴）
dep|carry       : P_r 固定为 dce_sel 的 P，仅 s_r 异质（隔离深度轴）
urg|carry       : 等深度 s，但每帧由"预测陈旧代价"选 n_cov 个区（P2：DCE×紧迫度而非相位）

调度可实现性：周期取自 {1,2,3,4,6,12}（lcm=12），相位贪心均衡，报告峰值/均值。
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

S_ALL = (1, 2, 3, 4, 6, 9, 12)
P_ALL = (1, 2, 3, 4, 6, 9, 12)
LCM = 36


# ------------------------------------------------------------------ 风险表
def build_risk(recs, banks, nreg, Lmax=12, alpha=0.25, per_region_scale=True):
    """返回 {(kind,s): (Lmax+1, nreg)}，kind ∈ {mse, cvar}。

    只用训练折稠密真值；m̂ 用的 (a,b) 与部署时同一套（来自 tot）。
    """
    Ms = {}
    for s in S_ALL:
        if s not in banks:
            continue
        sub, a, b = banks[s]
        mhat, truth, tot = [], [], []
        for j, Rt, Xm in recs:
            y = np.asarray(Rt, float)
            Sm = np.stack([Xm[np.asarray(sub[r], int), :].sum(0) for r in range(nreg)], 1)
            mh = np.maximum(Sm * a[None, :] + b[None, :], 0.0)
            mhat.append(mh); truth.append(y.T); tot.append(y.sum(0))
        mhat = np.vstack(mhat); truth = np.vstack(truth); Mt = np.concatenate(tot)
        Mt = np.maximum(Mt, 0.05 * float(np.median(Mt)))   # 空帧不放大尾风险
        T = mhat.shape[0]
        for L in range(Lmax + 1):
            if T <= L + 8:
                continue
            e = np.abs(mhat[: T - L] - truth[L:]) / Mt[L:, None]     # (T-L, nreg)
            key = ("mse", s)
            Ms.setdefault(key, np.full((Lmax + 1, nreg), np.nan))
            Ms[key][L] = (e ** 2).mean(0)
            key2 = ("cvar", s)
            Ms.setdefault(key2, np.full((Lmax + 1, nreg), np.nan))
            k = max(1, int(math.ceil(alpha * e.shape[0])))
            part = -np.sort(-e, axis=0)[:k]                          # 每列最大的 k 个
            Ms[key2][L] = part.mean(0)
    if per_region_scale:
        pass  # 已除以 M_t，逐区可比；不再做区级归一（区等权由 DP 的等权求和保证）
    return Ms


def risk_of(Ms, kind, s, P, nreg):
    A = Ms.get((kind, s))
    if A is None:
        return None
    Ls = [L for L in range(P) if L < A.shape[0] and np.isfinite(A[L]).all()]
    if not Ls:
        Ls = [0]
    return np.nanmean(A[Ls], axis=0)


# ------------------------------------------------------------------ 求解
def _table(Ms, kind):
    """{(s,P): risk 向量(nreg)}；一次性算好，避免逐区重复。"""
    tab = {}
    for s in S_ALL:
        if ("cvar", s) not in Ms and ("mse", s) not in Ms:
            continue
        for P in P_ALL:
            v = risk_of(Ms, kind, s, P, 1)
            if v is not None and np.isfinite(v).all():
                tab[(s, P)] = np.asarray(v, float)
    return tab


def solve_dp(sizes, Ms, kind, budget, p_fix=None, s_fix=None):
    """多选择背包（逐区选项表）：Σ_r s_r/P_r ≤ B，s_r ≤ |R_r|。

    修正（R27）：选项必须逐区取值。此前用 rk[0] 去去重，等于按 0 号区的偏好
    给所有区定序，把 (9,9) 等更优选项整体丢掉 ⇒ DP 伪塌缩到均匀角点。
    """
    Bint = int(round(budget * LCM))
    tab = _table(Ms, kind)
    if not tab:
        return None
    INF = 1e18
    n = len(sizes)
    dp = np.full(Bint + 1, INF); dp[0] = 0.0
    picks = []
    for r in range(n):
        opts = {}
        for (s, P), v in tab.items():
            if s > sizes[r]:
                continue
            if p_fix is not None and P != p_fix:
                continue
            if s_fix is not None and s != s_fix:
                continue
            c = s * LCM // P
            if c > Bint:
                continue
            if c not in opts or v[r] < opts[c][0]:
                opts[c] = (float(v[r]), s, P)
        if not opts:
            return None
        ol = [(c, opts[c][0], opts[c][1], opts[c][2]) for c in sorted(opts)]
        nd = np.full(Bint + 1, INF); ch = np.zeros(Bint + 1, int)
        for i, (c, v, s0, P0) in enumerate(ol):
            cand = dp[: Bint + 1 - c] + v
            sl = nd[c:]
            better = cand < sl
            sl[better] = cand[better]
            ch[c:] = np.where(better, i, ch[c:])
            nd[c:] = sl
        picks.append((ol, ch))
        dp = nd
    if not np.isfinite(dp).any():
        return None
    b = int(np.argmin(dp))
    out = []
    for r in range(n - 1, -1, -1):
        ol, ch = picks[r]
        i = ch[b]
        c, v, s0, P0 = ol[i]
        out.append((s0, P0))
        b -= c
    return out[::-1]


def solve_dce(sizes, Ms, kind, budget):
    """可部署 DCE：训练侧规则选 s*（s 取预算的除子，n_cov=B//s，P=ceil(R/n_cov)）。

    与 R26 的 post-hoc 扫描不同：这里不允许看测试折表现。
    """
    best = None
    for s in S_ALL:
        if budget % s:
            continue
        n_cov = max(1, min(len(sizes), budget // s))
        P = int(math.ceil(len(sizes) / n_cov))
        if P > max(P_ALL):
            continue
        rk = np.empty(len(sizes)); ok = True
        for r, z in enumerate(sizes):
            v = risk_of(Ms, kind, min(s, z), P, 1)
            if v is None or not np.isfinite(v[r]):
                ok = False; break
            rk[r] = v[r]
        if not ok:
            continue
        tot = float(rk.sum())
        if best is None or tot < best[0]:
            best = (tot, s, P, n_cov)
    return best


# ------------------------------------------------------------------ 调度
def assign_phases(periods, depths, weight=None, nslots=LCM):
    """按帧槽做字典序均衡：先保证 sensel 负载峰值最小（硬预算），再均衡陈旧权重。

    加性风险模型里 φ 无关；但 M4a 对帧内同时陈旧的区做归一化 ⇒ 存在耦合。
    用 weight（预测陈旧代价）作次级目标把高代价区摊开。
    """
    w = np.asarray(weight if weight is not None else np.ones(len(periods)), float)
    w = w / max(w.sum(), 1e-12)
    ld = np.zeros(nslots)   # sensel
    lw = np.zeros(nslots)   # weight
    ph = [0] * len(periods)
    for r in sorted(range(len(periods)), key=lambda i: (-depths[i], -w[i])):
        P = int(periods[r])
        best = None
        for p in range(P):
            idx = [t for t in range(nslots) if t % P == p]
            D = ld.copy(); D[idx] += depths[r]
            W = lw.copy(); W[idx] += w[r]
            key = (float(D.max()), float((D ** 2).sum()),
                   float(W.max()), float((W ** 2).sum()))
            if best is None or key < best[0]:
                best = (key, p, idx)
        ph[r] = best[1]
        ld[best[2]] += depths[r]
        lw[best[2]] += w[r]
    return ph, ld


class TCSAPolicy:
    """逐区周期调度：第 t 帧读所有满足 t%P_r == φ_r 的区，每区 s_r 个 sensel。"""

    def __init__(self, sub, periods, phases, nreg):
        self.sub = [list(map(int, x)) for x in sub]
        self.periods = [int(x) for x in periods]
        self.phases = [int(x) for x in phases]
        self.nreg = int(nreg)

    def init(self, nreg, W):
        return {}

    def select(self, st, t):
        return [(r, self.sub[r]) for r in range(self.nreg)
                if len(self.sub[r]) and t % self.periods[r] == self.phases[r]]

    def observe(self, st, rd):
        pass


class UrgencyPolicy:
    """等深度 s，每帧选 n_cov 个"预测陈旧代价"最大的区（P2：不用相位）。"""

    def __init__(self, sub, n_cov, drift, nreg, warm=None):
        self.sub = [list(map(int, x)) for x in sub]
        self.n_cov = int(n_cov)
        self.drift = np.asarray(drift, float)
        self.nreg = int(nreg)
        self.warm = int(warm) if warm else 0

    def init(self, nreg, W):
        return {"age": np.full(nreg, float(self.warm)), "seen": np.zeros(nreg, bool)}

    def select(self, st, t):
        score = self.drift * (st["age"] + 1.0)
        if st["seen"].any():
            score = np.where(st["seen"], score, score + 1e6)   # 冷启动优先
        idx = np.argsort(-score)[: self.n_cov]
        return [(int(r), self.sub[int(r)]) for r in idx if len(self.sub[int(r)])]

    def observe(self, st, rd):
        st["age"] += 1.0
        for r in rd:
            st["age"][r] = 0.0
            st["seen"][r] = True


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--budget", type=int, default=18)
    ap.add_argument("--kinds", default="cvar,mse")
    ap.add_argument("--smax", type=int, default=6)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--lite", action="store_true", help="只跑 cvar 主链，省时")
    ap.add_argument("--oracle", action="store_true",
                    help="诊断用：用测试折自己的稠密真值建风险表（永不部署）")
    ap.add_argument("--n_train_folds", type=int, default=2)
    args = ap.parse_args()
    global S_ALL
    S_ALL = tuple(s for s in S_ALL if s <= args.smax)
    t0 = time.time()
    if args.lite:
        args.kinds = "cvar"

    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)
    if args.folds:
        keys = keys[: args.folds]
    nreg = ds.nreg
    get = R.get(ds)
    sizes = [len(x) for x in ds.region_pos]

    # 配置表（每条: 名称 -> 由 fold 内动态生成）
    per, sens, m2, meta = {}, {}, {}, {}

    def put(c, trip):
        per.setdefault(c, {})[fi] = trip[0]
        sens.setdefault(c, {})[fi] = trip[1]
        m2.setdefault(c, {})[fi] = trip[2]

    for fi, g in enumerate(keys):
        ctx = X.fold_ctx(ds, g)
        tot, sd, prior = ctx["tot"], ctx["sd"], ctx["prior_m"]
        need = [s for s in sorted(set(S_ALL) | {1, 2, 3}) if s <= max(sizes)]
        banks = R.bank(tot, ds, ks=tuple(need))
        sub2, a2, b2 = banks[2]
        recs = get(g)
        tr = [k for k in keys if k != g][: args.n_train_folds]
        trrecs = [r for k in tr for r in get(k)]
        Ms = build_risk(trrecs, banks, nreg, alpha=args.alpha)
        drift = np.nanmean(Ms[("cvar", 1)][1:4], axis=0) - Ms[("cvar", 1)][0]

        def run(pol, dec, aa, bb):
            o = X.run_seq(recs, pol, dec, nreg, aa, bb)
            return float(o["M4a"]), float(o["mean_nodes_per_frame"]), float(o["M2"])

        # ---- 基线
        regs9 = Q.static_regions(b2)
        put("half2|mean", run(Q.StaticPolicy(regs9, ctx["sub"]), X.SeqMean(prior), a2, b2))
        put("half2|ucb", run(Q.UCBPolicy(ctx["sub"], b2, sd, m=Q.M_REG, beta=0.5),
                             X.WrapR25(Q.InterceptPrior(b2)), a2, b2))

        # ---- post-hoc 等深度扫描（仅作对照，不算可部署）
        for s in sorted({d for d in S_ALL if args.budget % d == 0}):
            subu, au, bu = banks[s]
            n_cov = max(1, min(nreg, args.budget // s))
            Pu = int(math.ceil(nreg / n_cov))
            phu = X.phases_balanced(nreg, Pu, [int(r) for r in np.argsort(-b2)])
            put(f"uni{s}", run(X.PhasePolicy([list(map(int, subu[r])) for r in range(nreg)], phu),
                               X.CarryDec(prior), au, bu))

        # ---- 训练侧规则选 s*（可部署 DCE）
        sel = {}
        for kind in args.kinds.split(","):
            h = solve_dce(sizes, Ms, kind, args.budget)
            if h is None:
                continue
            _t, s_h, P, n_cov = h
            sel[kind] = (s_h, P)
            subh, ah, bh = banks[s_h]
            phs = X.phases_balanced(nreg, P, [int(r) for r in np.argsort(-b2)])
            pol = X.PhasePolicy([list(map(int, subh[r])) for r in range(nreg)], phs)
            put(f"dce_sel({kind})", run(pol, X.CarryDec(prior), ah, bh))
            meta[f"sel_{kind}"] = {"s": int(s_h), "P": int(P), "n_cov": int(n_cov),
                                   "sensel_per_frame": float(np.mean([len(subh[r]) for r in subh])
                                                              * n_cov)}

        # ---- 可部署 DCE：训练折实测选 s（零学习规则之外的"一次额外折"）
        vf = [k for k in keys if k != g][0]
        vrecs = get(vf)
        bestv = None
        for s in sorted({d for d in S_ALL if args.budget % d == 0}):
            subh, ah, bh = banks[s]
            n_cov = max(1, min(nreg, args.budget // s))
            P = int(math.ceil(nreg / n_cov))
            phs = X.phases_balanced(nreg, P, [int(r) for r in np.argsort(-b2)])
            polu = X.PhasePolicy([list(map(int, subh[r])) for r in range(nreg)], phs)
            ov = X.run_seq(vrecs, polu, X.CarryDec(prior), nreg, ah, bh)
            if bestv is None or ov["M4a"] < bestv[0]:
                bestv = (float(ov["M4a"]), s)
        s_cv = bestv[1]
        subh, ah, bh = banks[s_cv]
        n_cov = max(1, min(nreg, args.budget // s_cv))
        P = int(math.ceil(nreg / n_cov))
        phs = X.phases_balanced(nreg, P, [int(r) for r in np.argsort(-b2)])
        put("dce_cv", run(X.PhasePolicy([list(map(int, subh[r])) for r in range(nreg)], phs),
                          X.CarryDec(prior), ah, bh))
        meta.setdefault("cv_s", []).append(int(s_cv))

        # ---- TCSA 变体（逐帧硬预算：峰值超限则回退预算重解）
        def make_plan(kind, B, **kw):
            last = None
            for Bt in range(int(B), max(2, int(B) - 8), -1):
                al = solve_dp(sizes, Ms, kind, Bt, **kw)
                if al is None:
                    continue
                ss = [int(a) for a, _ in al]
                pp = [int(P) for _, P in al]
                subs = [list(map(int, banks[a][0][r])) for r, a in enumerate(ss)]
                aa = np.array([banks[a][1][r] for r, a in enumerate(ss)], float)
                bb = np.array([banks[a][2][r] for r, a in enumerate(ss)], float)
                wgt = np.zeros(nreg)
                for r in range(nreg):
                    a1 = risk_of(Ms, kind, ss[r], 1, 1)[r]
                    a2 = risk_of(Ms, kind, ss[r], 2, 1)[r]
                    d = float(a2 - a1)
                    wgt[r] = d if np.isfinite(d) and d > 0 else 0.0
                wgt = wgt / max(wgt.sum(), 1e-12)
                ph, _ = assign_phases(pp, ss, weight=wgt)
                sload = np.zeros(LCM)
                for r in range(nreg):
                    for t in range(LCM):
                        if t % pp[r] == ph[r]:
                            sload[t] += len(subs[r])
                cur = {"s": ss, "P": pp, "phase": ph, "subs": subs, "a": aa, "b": bb,
                       "cost_avg": float(sum(x / y for x, y in zip(ss, pp))),
                       "peak": float(sload.max()), "mean": float(sload.mean()),
                       "init_frames": int(max(ph)),
                       "n_distinct_s": int(len(set(ss))), "n_distinct_P": int(len(set(pp))),
                       "budget_try": int(Bt), "feasible": bool(sload.max() <= B + 1e-9)}
                last = cur
                if cur["feasible"]:
                    return cur
            return last

        for kind in args.kinds.split(","):
            for name, kw in (("tcsa", {}), ("freq", {"s_fix": 1}),
                             ("dep", {"p_fix": sel.get(kind, (1, 1))[1]})):
                pl = make_plan(kind, args.budget, **kw)
                if pl is None:
                    continue
                pol = TCSAPolicy(pl["subs"], pl["P"], pl["phase"], nreg)
                put(f"{name}({kind})|carry", run(pol, X.CarryDec(prior), pl["a"], pl["b"]))
                meta[f"{name}_{kind}"] = {k: v for k, v in pl.items()
                                          if k not in ("subs", "a", "b")}

        # ---- 诊断（非部署）：用本折真值建风险表 ⇒ 异质分配的可达上界
        if args.oracle:
            Mo = build_risk(recs, banks, nreg, alpha=args.alpha)
            alloc = solve_dp(sizes, Mo, "cvar", args.budget)
            if alloc is not None:
                ss = [int(a) for a, _ in alloc]; pp = [int(P) for _, P in alloc]
                subs = [list(map(int, banks[a][0][r])) for r, a in enumerate(ss)]
                aa = np.array([banks[a][1][r] for r, a in enumerate(ss)], float)
                bb = np.array([banks[a][2][r] for r, a in enumerate(ss)], float)
                ph, _ = assign_phases(pp, ss)
                put("tcsa_ORACLE|carry", run(TCSAPolicy(subs, pp, ph, nreg),
                                             X.CarryDec(prior), aa, bb))
                meta["tcsa_ORACLE"] = {"s": ss, "P": pp, "note": "诊断，含测试折真值"}
                # 同族 oracle：本折最优 (s,P) ⇒ post-hoc 上界
                bestu = None
                for a in sorted({d for d in S_ALL if args.budget % d == 0}):
                    rk = [risk_of(Mo, "cvar", min(a, z), int(math.ceil(nreg / max(1, min(nreg, args.budget // a)))), 1)[r]
                          for r, z in enumerate(sizes)]
                    tot = float(np.nansum(rk))
                    if bestu is None or tot < bestu[0]:
                        bestu = (tot, a)
                meta["uni_ORACLE_s"] = int(bestu[1])

        # ---- P2：紧迫度选择（等深度 s*）
        if "cvar" in sel:
            s_h = sel["cvar"][0]
            n_cov = max(1, min(nreg, args.budget // s_h))
            subh, ah, bh = banks[s_h]
            put("urg", run(UrgencyPolicy([list(map(int, subh[r])) for r in range(nreg)],
                                         n_cov, drift, nreg, warm=1),
                           X.CarryDec(prior), ah, bh))
            meta.setdefault("urg_s", []).append(int(s_h))

        print(f"  {tag} fold {g}: " + " ".join(f"{c}={per[c][fi]:.4f}" for c in per if fi in per[c]),
              flush=True)

    core = [v for v in per.values() if len(v) >= max(1, len(keys) // 2)]
    fok = sorted(set.intersection(*[set(v) for v in core])) if core else []
    if len(fok) < len(keys):
        print(f"  [warn] 共同折 {len(fok)}/{len(keys)}", flush=True)
    base = np.array([per["half2|mean"][f] for f in fok], float)
    ucb = np.array([per["half2|ucb"][f] for f in fok], float)
    strong = np.minimum(base, ucb)
    res = {}
    for c, v0 in per.items():
        v = np.array([v0[f] for f in fok], float)
        ok = np.isfinite(v) & np.isfinite(strong)
        d = v[ok] - strong[ok]
        se = float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else float("nan")
        okb = np.isfinite(v) & np.isfinite(base)
        db = v[okb] - base[okb]
        res[c] = {"M4a": float(np.nanmean(v)), "n": int(ok.sum()),
                  "sensel": float(np.mean([sens[c][f] for f in fok])),
                  "delta_strong": float(d.mean()), "rel_strong": float(d.mean() / strong[ok].mean()),
                  "t_strong": float(d.mean() / se) if se and se > 0 else float("nan"),
                  "win_strong": int((d < 0).sum()),
                  "rel_half2mean": float(db.mean() / base[okb].mean()),
                  "M2": float(np.nanmean([m2[c][f] for f in fok]))}
    out = {"db": tag, "n_folds": len(keys), "nreg": nreg, "sizes": sizes,
           "budget": args.budget, "kinds": args.kinds, "alpha": args.alpha,
           "sel": meta, "results": res, "runtime_s": round(time.time() - t0, 1),
           "note": ("TCSA：逐区 (s_r,P_r) 由训练侧风险表 + 整数 DP 选出；"
                    "risk_r(s,P) = 平均 L∈[0,P) 的 |m̂(t-L)-m(t)|/M。强基线=逐折 min(half2|mean,half2|ucb)。")}
    fn = f"R27_TCSA_{tag}_b{args.budget}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for c in ["half2|mean", "half2|ucb"] + [x for x in per if x not in ("half2|mean", "half2|ucb")]:
        r = res[c]
        print(f"  {c:20s} M4a={r['M4a']:.4f} vs_strong {r['rel_strong']*100:+6.1f}% "
              f"(t={r['t_strong']:+.1f}, {r['win_strong']}/{r['n']}) sl={r['sensel']:.1f}", flush=True)
    print(f"[{tag} B={args.budget}] {out['runtime_s']}s -> {fn}", flush=True)


if __name__ == "__main__":
    main()

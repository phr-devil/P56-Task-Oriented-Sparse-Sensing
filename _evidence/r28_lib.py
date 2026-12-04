# -*- coding: utf-8 -*-
"""R28 共享库：ECTS（误差协同触觉感知）。

核心恒等式（份额空间）
----------------------
y_r = m_r / M，ŷ_r = m̂_r / M̂，e_r = m̂_r - m_r，E = Σe，M̂ = M + E：

    ŷ - y = (e - y·E) / (M + E) = (I - y1ᵀ) e / (M + E)

三条直接推论（R28 算法设计的全部出发点）
--------------------------------------
1. **共同模误差精确抵消**：若 e ∝ 1（所有区同比例偏差），则 (I-y1ᵀ)e = 0。
   因此目标不是压小 |e|，而是压小**投影后**的 D = (I-y1ᵀ)e，即"相对误差的离散度"。
2. **份额空间解码优于数值空间解码**：数值空间 carry 把未读区停在上次的绝对量级，
   与已读区的新量级混在一起，再归一化 → 未读区份额被系统性稀释/放大。
   份额空间 carry + 比值估计总量 T̂ = Σ_read m̂ / Σ_read ŝ 恰好消除这一项。
3. **同步读出的价值不是"新鲜"，而是"误差同相"**：同一帧读到的区共享同一物理状态，
   其漂移误差同相 → 在份额中抵消；错相读出把漂移变成**差模**误差，无法抵消。

调度族（budget-tight）
----------------------
给定每帧预算 B、周期 P、相位划分 {Φ_0..Φ_{P-1}}：第 t 帧读 Φ_{t mod P}，
区内深度 s_r 由 `base = B // |Φ|` 起，余数按优先序 +1，且 s_r ≤ |region_r|。
⇒ **每帧恰好用满 B 个 sensel**（受区容量限制除外），与 R26/R27 的 `n_cov = B//s`
（余数丢弃）不同。这是"逐帧预算利用率"的直接修正。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "p_b"))

import r24_lib as R          # noqa: E402
import r26_lib as X          # noqa: E402

K = 18


# ------------------------------------------------------------------ 解码器
class Dec:
    name = "dec"

    def __init__(self, prior):
        self.prior = np.maximum(np.asarray(prior, float), 0.0)
        self.n = self.prior.size
        self.reset()

    def reset(self):
        pass

    def decode(self, rd, mask):
        raise NotImplementedError

    def __repr__(self):
        return f"<{self.name}>"


class Prior(Dec):
    """无状态：未读区 = 训练侧区均值。"""
    name = "prior"

    def reset(self):
        pass

    def decode(self, rd, mask):
        out = self.prior.copy()
        for r, v in rd.items():
            out[r] = v
        return out


class Carry(Dec):
    """数值空间 hold-last（R26 基线）。"""
    name = "carry"

    def reset(self):
        self.last = self.prior.copy()

    def decode(self, rd, mask):
        out = self.last.copy()
        for r, v in rd.items():
            out[r] = v
        out = np.maximum(out, 0.0)
        self.last = out
        return out


class SRD(Dec):
    """份额空间 carry + 匹配指数估计总量（ECTS 解码器）。

    未读区：m̂_r = ŝ_r^{prev} · T̂，T̂ = T_prev · (Σ_read v_now / Σ_read v_prev)。
    匹配指数用的是**同一批区**的前后读数，分母不会因选区份额小而爆炸；
    归一化后未读区份额显著更接近上次份额，即误差只剩"份额漂移"，
    不再混入"总量变化"这一共同模项（后者本应在份额中抵消）。

    lam: 对总量变化的收缩（lam=1 全信指数，lam=0 完全冻结总量）。
    """
    name = "srd"

    def __init__(self, prior, lam=1.0, clip=(0.5, 2.0)):
        self.lam = float(lam)
        self.clip = clip
        super().__init__(prior)

    def reset(self):
        T = float(self.prior.sum())
        self.T = T if T > 1e-12 else 1.0
        self.sh = self.prior / self.T
        self.prev = {}

    def decode(self, rd, mask):
        keys = [r for r in rd if r in self.prev]
        if not rd:
            return self.sh * self.T
        Tr = float(np.fromiter(rd.values(), float, len(rd)).sum())
        if keys:
            Pr = float(sum(self.prev[r] for r in keys))
            Nr = float(sum(rd[r] for r in keys))
            g = Nr / Pr if Pr > 1e-12 else 1.0
            g = float(np.clip(g, self.clip[0], self.clip[1]))
            g = 1.0 + self.lam * (g - 1.0)
            T = self.T * g
        else:
            T = self.T
        out = self.sh * T
        for r, v in rd.items():
            out[r] = v
        out = np.maximum(out, 0.0)
        for r, v in rd.items():
            self.prev[r] = v
        tot = float(out.sum())
        if tot > 1e-12:
            self.T = tot
            self.sh = out / tot
        return out


class SRDRatio(Dec):
    """份额空间 carry + 比值估计总量（备选），T̂ = Σ_read v / Σ_read ŝ_prev。"""
    name = "srdr"

    def reset(self):
        T = float(self.prior.sum())
        self.T = T if T > 1e-12 else 1.0
        self.sh = self.prior / self.T

    def decode(self, rd, mask):
        if not rd:
            return self.sh * self.T
        rdk = list(rd.keys())
        Tr = float(np.fromiter(rd.values(), float, len(rd)).sum())
        Sr = float(self.sh[rdk].sum())
        T = Tr / Sr if Sr > 1e-12 else self.T
        out = self.sh * T
        for r, v in rd.items():
            out[r] = v
        out = np.maximum(out, 0.0)
        tot = float(out.sum())
        if tot > 1e-12:
            self.T = tot
            self.sh = out / tot
        return out


class SRDAge(SRD):
    """份额空间 carry + 年龄收缩：久未读的区把份额拉回训练侧先验份额。"""
    name = "srd_age"

    def __init__(self, prior, tau=6.0):
        self.tau = float(tau)
        super().__init__(prior)

    def reset(self):
        super().reset()
        self.sh0 = self.sh.copy()
        self.age = np.zeros(self.n)

    def decode(self, rd, mask):
        out = super().decode(rd, mask)
        self.age += 1.0
        for r in rd:
            self.age[r] = 0.0
        w = self.age / (self.age + self.tau)
        un = np.ones(self.n, bool)
        un[list(rd.keys())] = False
        if un.any():
            out[un] = (1.0 - w[un]) * out[un] + w[un] * self.sh0[un] * self.T
            tot = float(out.sum())
            if tot > 1e-12:
                self.T = tot
                self.sh = out / tot
        return out


DECS = {"prior": Prior, "carry": Carry, "srd": SRD, "srdr": SRDRatio,
        "srd_age": SRDAge}


# ------------------------------------------------------------------ 调度
def assign(nreg, P, order, mode, seed=0):
    """把 nreg 个区分成 P 个相位。order 为优先级（大→小）。"""
    order = [int(x) for x in order]
    if mode == "rr":
        ph = [[] for _ in range(P)]
        for i, r in enumerate(order):
            ph[i % P].append(r)
    elif mode == "block":
        ph = [[] for _ in range(P)]
        n = len(order)
        for i, r in enumerate(order):
            ph[min(P - 1, i * P // max(n, 1))].append(r)
    elif mode == "rev":
        ph = [[] for _ in range(P)]
        n = len(order)
        for i, r in enumerate(order):
            ph[min(P - 1, (n - 1 - i) * P // max(n, 1))].append(r)
    elif mode == "rand":
        o = np.random.default_rng(seed).permutation(order)
        ph = [[] for _ in range(P)]
        for i, r in enumerate(o):
            ph[i % P].append(int(r))
    else:
        raise KeyError(mode)
    return [sorted(p) for p in ph if p]


def build_depth(phases, sizes, B, prio_rank):
    """每相位深度：base = B//|Φ|，余数按优先级 +1，受区容量约束。"""
    depth = {}
    for ph in phases:
        n = len(ph)
        if n > B:                       # 预算不足覆盖整相位：本帧只读优先级最高的 B 个
            keep = sorted(ph, key=lambda r: prio_rank[r])[:B]
            for r in ph:
                depth[r] = 0
            for r in keep:
                depth[r] = 1
            continue
        base = max(1, B // n)
        for r in ph:
            depth[r] = min(base, sizes[r])
        rem = B - sum(depth[r] for r in ph)
        for r in sorted(ph, key=lambda r: prio_rank[r]):
            while rem > 0 and depth[r] < sizes[r]:
                depth[r] += 1
                rem -= 1
    return depth


class Sched:
    """相位轮转 + 预算补齐（budget-tight）。

    第 t 帧先读 phases[t % P]（区内 depth[r] 个 sensel）；若该相位受区容量限制
    用不满 B，则按 `age × 份额权重` 从相位外补读最"亏欠"的区，直到用满 B。
    补读只提升刷新率，不改变周期性（下界仍是 t+P）。
    """

    def __init__(self, banks, phases, depth, sizes, budget, weight=None):
        self.banks = banks
        self.phases = [list(map(int, p)) for p in phases]
        self.P = len(self.phases)
        self.depth = dict(depth)
        self.sizes = [int(x) for x in sizes]
        self.budget = int(budget)
        w = np.ones(len(sizes)) if weight is None else np.asarray(weight, float)
        self.w = np.maximum(w, 1e-6)
        self.age = np.zeros(len(sizes))

    def select(self, t):
        ph = self.phases[t % self.P]
        got, spent, out = set(), 0, []
        for r in ph:
            s = min(self.depth.get(r, 0), self.sizes[r])
            if s <= 0:
                continue
            out.append((r, np.asarray(self.banks[s][0][r], int)[:s]))
            got.add(r); spent += s
        rem = self.budget - spent
        while rem > 0:
            cand = [r for r in range(len(self.sizes))
                    if r not in got and self.age[r] > 0 and self.sizes[r] > 0]
            if not cand:
                break
            r = max(cand, key=lambda i: self.age[i] * self.w[i])
            s = min(rem, self.sizes[r])
            out.append((r, np.asarray(self.banks[s][0][r], int)[:s]))
            got.add(r); spent += s; rem -= s
        self.age += 1.0
        for r in got:
            self.age[r] = 0.0
        return out


def make_sched(ds, banks, order, P, B, mode, prio_rank, seed=0, weight=None):
    sizes = [len(x) for x in ds.region_pos]
    phases = assign(ds.nreg, P, order, mode, seed=seed)
    depth = build_depth(phases, sizes, B, prio_rank)
    return Sched(banks, phases, depth, sizes, B, weight=weight), depth


def ab_of(banks, depth, nreg):
    a = np.zeros(nreg)
    b = np.zeros(nreg)
    for r in range(nreg):
        s = max(1, depth.get(r, 1))
        a[r] = banks[s][1][r]
        b[r] = banks[s][2][r]
    return a, b


# ------------------------------------------------------------------ 运行
def run(recs, pol, dec, nreg, ab, collect=False, cstride=5):
    """单折运行。dec 会被 reset；pol 无状态（相位由 t 决定）。"""
    Rt_by, Rh_by = {}, {}
    nread, nfr = 0, 0
    diag = [] if collect else None
    for j, Rt, Xm in recs:
        W = Rt.shape[1]
        dec.reset()
        Rh = np.empty((nreg, W), float)
        a, b = ab
        for t in range(W):
            nodes = pol.select(t)
            rd = {}
            for r, arr in nodes:
                s = float(Xm[arr, t].sum())
                rd[r] = max(a[r] * s + b[r], 0.0)
            nread += sum(len(arr) for _r, arr in nodes)
            mask = np.zeros(nreg, bool)
            mask[list(rd.keys())] = True
            rhat = dec.decode(rd, mask)
            Rh[:, t] = rhat
            if collect and t % cstride == 0:
                diag.append((t, Rt[:, t].astype(float), rhat, mask))
        Rt_by[j] = np.asarray(Rt, float)
        Rh_by[j] = Rh
        nfr += W
    out = R.score(Rt_by, Rh_by)
    out["sensel"] = nread / max(1, nfr)
    if collect:
        out["diag"] = diag
    return out


# ------------------------------------------------------------------ 诊断量
def share_decomp(y, rh):
    """返回 (D/(M+E), |e|/M, 份额误差) 的逐区向量。"""
    M = float(y.sum())
    mh = float(rh.sum())
    if M <= 0 or mh <= 0:
        return None
    e = rh - y
    E = float(e.sum())
    sh_t = y / M
    sh_h = rh / mh
    D = (e - sh_t * E) / (M + E)
    return {"share": sh_h - sh_t, "D": D, "abs_e": np.abs(e) / M,
            "proj_ok": float(np.max(np.abs(D - (sh_h - sh_t)))) if True else None}


# ------------------------------------------------------------------ 选点
def greedy_order(tot, ds):
    """区间内按"最小化区总量 OLS 残差平方和"的贪心嵌套序。

    与 R24/R26 的 top-k（按均值）不同：均值大不等于信息量大。份额指标只依赖
    残差的**离散度**，故正确准则是 SSE。返回 r -> 全局通道 id 列表（长度 = 区大小）。
    """
    out = {}
    N = float(tot["N"])
    for r, idx in enumerate(ds.region_pos):
        Sxx, Sx, Sxy = tot["Sxx"][r], tot["Sx"][r], tot["Sxy"][r]
        if Sxx is None or len(idx) == 0:
            out[r] = []
            continue
        Sy, Syy = float(tot["Sy"][r]), float(tot["Syy"][r])

        def sse(S):
            if not S:
                return Syy - Sy * Sy / max(N, 1.0)
            sff = float(Sxx[np.ix_(S, S)].sum())
            sf = float(Sx[S].sum())
            sfy = float(Sxy[S].sum())
            M = np.array([[sff, sf], [sf, N]])
            v = np.array([sfy, Sy])
            try:
                sol = np.linalg.solve(M, v)
            except np.linalg.LinAlgError:
                return Syy
            return Syy - float(v @ sol)

        m = len(idx)
        chosen, rest = [], set(range(m))
        while rest:
            bj, bv = None, None
            for j in rest:
                v = sse(chosen + [j])
                if bv is None or v < bv:
                    bj, bv = j, v
            chosen.append(bj)
            rest.discard(bj)
            if bv <= 1e-12:
                break
        out[r] = [int(idx[j]) for j in chosen]
    return out


def bank_ols(tot, ds, ks, order=None):
    """按 SSE 贪心嵌套序构造 k -> (subsets, a, b)。"""
    if order is None:
        order = greedy_order(tot, ds)
    out = {}
    for k in ks:
        sub = {r: np.asarray(order[r][:min(k, len(order[r]))], dtype=int)
               for r in range(ds.nreg)}
        a, b = R.fit_affine(tot, sub, ds.locmap, ds.nreg)
        out[k] = (sub, a, b)
    return out


class Adapt:
    """把 R27 的 Plan/Policy 接口（select(st,t)）适配到本库的 select(t)。"""

    def __init__(self, pol, nreg):
        self.pol = pol
        self.st = pol.init(nreg, 1)

    def select(self, t):
        return self.pol.select(self.st, t)

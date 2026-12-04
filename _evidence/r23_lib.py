"""R23 共享库：官方几何映射、读预算受限的通用评价器、策略与解码器。

R23 的两条硬约束写进代码而不是注释：
  1. **读权限**：策略只能通过 `run()` 拿到 `select()` 当帧所选节点的读数；
     `X`（361×W 全阵列）与 `Rt`（真值）都不进入策略对象。任何"偷看"在结构上不可能。
  2. **读预算**：`run()` 逐帧记录实际读到的节点数，超过 K 直接抛错；返回值里带回
     `max_nodes_per_frame` 供台账核对（"核实K、m及实际节点读取数量"）。

几何（R22 的 19×19 假设是错误的，见 r23_valid.py 的 V1）：
  725 个列号 = 29 行 × 25 列，**列主序**：gid(1-based) → col=(gid-1)//29, row=(gid-1)%29。
  在该嵌入下 18 个区全部 4-连通且 17/18 为严格轴对齐矩形（4×4 / 4×3 / 15×4 / 9×5）。
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (ROOT / "p_b", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import exp_core as EC          # noqa: E402
import protocol as P           # noqa: E402
import r19_a0 as A0            # noqa: E402
import r22_mde as M            # noqa: E402

DMAX = 120
MIN_WIN = 60
K = 18
NREG = 18
NROW, NCOL = 29, 25


# ------------------------------------------------------------------ 几何
@lru_cache(maxsize=1)
def geom():
    """返回 (act, region_pos, ns, na, rc)。rc[i] = (row, col)，29×25 列主序。"""
    act, region_pos, ns, na = EC.load_geom()
    gid = act + 1
    col = (gid - 1) // NROW          # 0..24（每列 29 个，列主序）
    row = (gid - 1) % NROW           # 0..28
    rc = np.stack([row, col], axis=1).astype(int)
    return act, region_pos, ns, na, rc


def region_geom():
    """每区的 bbox / 节点数 / 4-连通分量数（用 rc 坐标做 BFS）。"""
    act, region_pos, ns, na, rc = geom()
    out = []
    for r, idx in enumerate(region_pos):
        cells = [tuple(rc[p]) for p in idx]
        S = set(cells)
        seen, ncomp, comps = set(), 0, []
        for c0 in S:
            if c0 in seen:
                continue
            ncomp += 1
            stack, comp = [c0], []
            seen.add(c0)
            while stack:
                a = stack.pop()
                comp.append(a)
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nb = (a[0] + dr, a[1] + dc)
                    if nb in S and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
            comps.append(comp)
        rs = [c[0] for c in cells]; cs = [c[1] for c in cells]
        h = max(rs) - min(rs) + 1; w = max(cs) - min(cs) + 1
        out.append({"region": r + 1, "n_nodes": len(idx), "n_comp4": ncomp,
                    "bbox": [int(min(rs)), int(max(rs)), int(min(cs)), int(max(cs))],
                    "bbox_cells": int(h * w), "rect_exact": bool(h * w == len(idx)),
                    "largest_comp": int(max(len(c) for c in comps))})
    return out


# ------------------------------------------------------------------ 足够统计量
def accum_subject(s, act, region_pos):
    return M.accum_subject(s, act, region_pos)


def merge(stats):
    return M.merge(stats)


@lru_cache(maxsize=1)
def loc_in_region():
    """全局位置 → (区, 区内局部下标)。每个 sensel 恰属一区，已由 18 区并集=361 保证。"""
    act, region_pos, ns, na, rc = geom()
    reg = np.full(len(act), -1, dtype=int)
    loc = np.full(len(act), -1, dtype=int)
    for r, idx in enumerate(region_pos):
        for i, p in enumerate(idx):
            reg[p] = r
            loc[p] = i
    return reg, loc


def fit_affine_subset(tot, region_pos, subsets):
    """任意节点子集上的逐区仿射 y_r ≈ a_r·Σ_{j∈S_r} x_j + b_r（训练侧最小二乘）。

    `subsets` 用**全局位置**（0..360），内部换算为区内局部下标去查足够统计量。
    """
    N = tot["N"]
    _reg, locmap = loc_in_region()
    a = np.zeros(NREG); b = np.zeros(NREG)
    for r in range(NREG):
        Sg = np.asarray(subsets.get(r, []), dtype=int)
        S = locmap[Sg] if Sg.size else Sg
        if tot["Sxx"][r] is None:
            b[r] = 0.0
            continue
        if S.size == 0:
            b[r] = float(tot["Sy"][r] / max(N, 1.0))
            continue
        sff = tot["Sxx"][r][np.ix_(S, S)].sum()
        sf = tot["Sx"][r][S].sum()
        sfy = tot["Sxy"][r][S].sum()
        sy = tot["Sy"][r]
        Mx = np.array([[sff, sf], [sf, N]], dtype=np.float64)
        v = np.array([sfy, sy], dtype=np.float64)
        try:
            sol = np.linalg.solve(Mx, v)
            a[r], b[r] = float(sol[0]), float(sol[1])
        except np.linalg.LinAlgError:
            a[r], b[r] = 0.0, float(sy / max(N, 1.0))
    return a, b


def top_nodes(tot, region_pos, k):
    """训练侧按区内均值质量排序取前 k 个节点，返回**全局位置**。"""
    out = {}
    for r, idx in enumerate(region_pos):
        kk = min(k, len(idx))
        order = np.argsort(-tot["Sx"][r])[:kk]
        out[r] = np.asarray(idx)[order]
    return out


def region_stats(tot):
    h = tot["Sy"] / max(tot["N"], 1.0)
    sd = np.sqrt(np.maximum(tot["Syy"] / max(tot["N"], 1.0) - h * h, 0.0))
    return h, sd


def tail_weights(tot, region_pos, q=0.90):
    """逐区尾部分位 q90（log10 直方图），M4a 的等权尾部权重来源之一。"""
    return M.q_region(tot, q)


# ------------------------------------------------------------------ 受限评价器
class Plan:
    """策略基类。子类只需实现 init/select/update/decode。"""

    def init(self, W):
        return {}

    def select(self, st, t):
        raise NotImplementedError

    def update(self, st, t, nodes, obs):
        pass

    def decode(self, st, t):
        raise NotImplementedError


def _score(Rt_by, Rh_by):
    out = A0.m4a_of(Rt_by, Rh_by)
    L, csT, csH = [], [], []
    for j in sorted(Rt_by):
        cs_t, cs_h, ok = A0._cs(Rt_by[j], Rh_by[j])
        if cs_t.shape[1]:
            L.append(np.abs(cs_h - cs_t)); csT.append(cs_t); csH.append(cs_h)
    m2 = float(np.hstack(L).mean()) if L else float("nan")
    m3 = float("nan")
    if csT:
        CT = np.hstack(csT); CH = np.hstack(csH)
        miss = P.key_miss(CT, CH, np.ones(NREG, dtype=bool))
        m3 = float(P.equal_weight_mean(miss))
    return {"M4a": out["M4a"], "M2": m2, "M3": m3,
            "per_region": [float(v) for v in out["per_region"]]}


def run(recs, plan, budget=K, tag=""):
    """严格顺序因果 + 硬读预算。recs: [(j, Rt(18,W), X(361,W))]。"""
    Rt_by, Rh_by = {}, {}
    maxread = 0
    nread_total = 0
    for j, Rt, X in recs:
        W = Rt.shape[1]
        st = plan.init(W)
        Rh = np.empty((NREG, W), dtype=np.float64)
        for t in range(W):
            nodes = plan.select(st, t)
            flat = (np.concatenate([np.asarray(v, dtype=int) for _r, v in nodes])
                    if nodes else np.zeros(0, dtype=int))
            if flat.size > budget:
                raise RuntimeError(f"{tag}: frame {t} 读到 {flat.size} 个节点 > 预算 {budget}")
            maxread = max(maxread, int(flat.size))
            nread_total += int(flat.size)
            obs = X[flat, t].astype(np.float64) if flat.size else np.zeros(0)
            plan.update(st, t, nodes, obs)
            Rh[:, t] = plan.decode(st, t)
        Rt_by[j] = Rt; Rh_by[j] = Rh
    res = _score(Rt_by, Rh_by)
    res["max_nodes_per_frame"] = maxread
    res["mean_nodes_per_frame"] = nread_total / max(1, sum(r[1].shape[1] for r in recs))
    return res


# ------------------------------------------------------------------ 常用策略
class StaticRegion(Plan):
    """固定节点集：读到的区用仿射解码，未读区取训练侧先验 b_r。"""

    def __init__(self, subsets, a, b, fixed_sets=None):
        self.subsets = subsets            # r -> node array（逐帧不变）
        self.a, self.b = a, b
        self.fixed = fixed_sets if fixed_sets is not None else subsets

    def init(self, W):
        return {"Rh": np.repeat(self.b[:, None], W, axis=1)}

    def select(self, st, t):
        return [(r, self.fixed[r]) for r in self.fixed if len(self.fixed[r])]

    def update(self, st, t, nodes, obs):
        pos = 0
        for r, arr in nodes:
            k = len(arr)
            s = obs[pos:pos + k].sum()
            pos += k
            st["Rh"][r, t] = max(self.a[r] * s + self.b[r], 0.0)

    def decode(self, st, t):
        return st["Rh"][:, t]


class AllRegions(StaticRegion):
    """region1：18 区每区 1 点（= R22 `all` 模式）。"""


class FocusDynamic(Plan):
    """逐帧选 m 个区、每区 k=18/m 点。index 决定选谁。

    index_mode:
      'mu'     : 上帧实读值（未读用先验）——R22 的字面规则，会自锁
      'ucb'    : 先验 + β·σ（R22 的修正）
      'sigma'  : 仅 σ
      'eps'    : μ 排序，但随机替换 1 个区（ε=1/m）
      'rr'     : μ 排序，但 1 个区轮转
    """

    def __init__(self, subsets, a, b, m, sd, prior, mode="ucb", beta=0.5,
                 memory=False, rng=None, w=None, age_tau=60.0, gamma=1.0,
                 share_term=True, age_pow=0.5):
        self.subsets, self.a, self.b = subsets, a, b
        self.m, self.sd, self.prior = m, np.asarray(sd, float), np.asarray(prior, float)
        self.mode, self.beta, self.memory = mode, beta, memory
        self.rng = rng
        self.w = np.ones(NREG) if w is None else np.asarray(w, float)
        self.age_tau, self.gamma, self.share_term = age_tau, gamma, share_term
        self.age_pow = age_pow
        self.ptr = 0

    def init(self, W):
        return {"Rh": np.repeat(self.prior[:, None], W, axis=1),
                "mu": self.prior.copy(), "age": np.full(NREG, 1e6),
                "held": np.zeros(NREG, dtype=bool)}

    def _index(self, st):
        if self.mode == "mu":
            return np.where(st["held"], st["mu"], self.prior)
        if self.mode == "ucb":
            # R22 `eval_policy` 的原规则：读过的区用上帧实读值，未读区用 b_r + βσ_r。
            # 注意这不是"给未读区加奖励"，读过的区**不带** βσ ⇒ 允许被换出（与 R22 逐字一致）。
            return np.where(st["held"], st["mu"], self.prior + self.beta * self.sd)
        if self.mode == "ucb_w":
            # 尾部加权乐观项：未读区的奖励按 (w_r+ρ_r)·σ_r 计，读过的区仍用实读值。
            mu0 = np.maximum(st["mu"], 0.0)
            tot_ = mu0.sum()
            rho = mu0 / tot_ if tot_ > 1e-9 else np.full(NREG, 1.0 / NREG)
            base = (self.w + rho) if self.share_term else self.w
            bonus = self.beta * base * self.sd * NREG
            return np.where(st["held"], st["mu"], self.prior + bonus)
        if self.mode == "sigma":
            s = self.sd * np.sqrt(1.0 + st["age"] / max(self.age_tau, 1.0))
            return self.w * s
        if self.mode == "tara":
            s = self.sd * np.power(1.0 + st["age"] / max(self.age_tau, 1e-9), self.age_pow)
            mu0 = np.maximum(st["mu"], 0.0)
            tot_ = mu0.sum()
            rho = mu0 / tot_ if tot_ > 1e-9 else np.full(NREG, 1.0 / NREG)
            base = (self.w + rho) if self.share_term else self.w
            return base * s
        return st["mu"]

    def select(self, st, t):
        if self.mode == "rrall":          # 轮询：9 个区在 18 区上循环，无信息
            A = [(self.ptr + i) % NREG for i in range(self.m)]
            self.ptr += 1
        elif self.mode == "rand":         # 纯随机探索：每帧随机 9 区
            A = list(self.rng.choice(NREG, self.m, replace=False))
        elif self.mode == "eps":
            A = list(np.argsort(-st["mu"])[:self.m])
            A[self.rng.integers(self.m)] = int(self.rng.integers(NREG))
        elif self.mode == "rr":
            A = list(np.argsort(-st["mu"])[:self.m - 1]) + [self.ptr % NREG]
            self.ptr += 1
        else:
            A = list(np.argsort(-self._index(st))[:self.m])
        A = sorted(set(A))
        return [(r, self.subsets[r]) for r in A]

    def update(self, st, t, nodes, obs):
        pos = 0
        read = np.zeros(NREG, dtype=bool)
        mu = st["mu"]
        for r, arr in nodes:
            k = len(arr)
            s = obs[pos:pos + k].sum(); pos += k
            v = max(self.a[r] * s + self.b[r], 0.0)
            st["Rh"][r, t] = self.gamma * v + (1 - self.gamma) * self.prior[r]
            mu[r] = st["Rh"][r, t]
            st["age"][r] = 0.0
            read[r] = True
        st["age"] += 1.0
        st["held"] = read if not self.memory else (st["held"] | read)
        if not self.memory:
            mu[~read] = self.prior[~read]

    def decode(self, st, t):
        return st["Rh"][:, t]


class TARA(Plan):
    """Tail-Aware Read Allocation（尾部风险加权的读点分配）。

    目标（可检验的形式）：逐帧最小化尾部加权份额误差的期望
        J_t = Σ_r w_r · E|ŝ_r,t − s_r,t|,
    其中 w_r 是该区对 M4a 的边际权重。份额归一化让误差跨区耦合：区 k 的估计偏差 δ
    会把区 r 的份额推移约 −ŝ_r·δ/T̂²，故"自身项"与"污染项"相加：
        value_r(t) ∝ (w_r + ρ_r(t)) · σ_r(t),   ρ_r(t)=μ_r(t)/Σμ(t) 为当前预测份额。
    信息年龄进入不确定性：读后 σ 复位，未读按 √(1+age/τ) 增长；第 n 个节点边际按
    1/√(1+n) 递减。贪心取前 K 个 (区, 第 n 个节点) 边际。

    消融开关：
      share_term=False  去掉污染项（只剩静态尾部权重）
      w_mode='one'      均匀权重（纯不确定性×老化）
      age_tau=None      关闭老化（静态 σ）
      kcap=1            每区至多 1 点
    """

    def __init__(self, rank_nodes, aff, sd, prior, w, age_tau=60.0, kcap=4,
                 shield_term=True, gamma=1.0):
        self.rank_nodes = rank_nodes
        self.aff = aff                    # {k: (a,b)}
        self.sd = np.asarray(sd, float)
        self.prior, self.w = np.asarray(prior, float), np.asarray(w, float)
        self.age_tau, self.kcap, self.gamma = age_tau, kcap, gamma
        self.share_term = shield_term
        self.cap = np.array([min(len(rank_nodes[r]), kcap) for r in range(NREG)])

    def init(self, W):
        return {"Rh": np.repeat(self.prior[:, None], W, axis=1),
                "mu": self.prior.copy(), "age": np.full(NREG, 1e6),
                "nreg": np.zeros(NREG, dtype=int)}

    def select(self, st, t):
        tau = self.age_tau if self.age_tau else 1e12
        sig = self.sd * np.sqrt(1.0 + st["age"] / tau)
        mu0 = np.maximum(st["mu"], 0.0)
        tot = mu0.sum()
        rho = mu0 / tot if tot > 1e-9 else np.full(NREG, 1.0 / NREG)
        base = (self.w + rho) if self.share_term else self.w
        n = np.arange(self.kcap)[None, :]
        v = (base[:, None] * sig[:, None]) / np.sqrt(1.0 + n)
        v[n >= self.cap[:, None]] = -np.inf
        flat = v.ravel()
        if K >= int(np.isfinite(flat).sum()):
            order = np.where(np.isfinite(flat))[0]
        else:
            order = np.argsort(-flat, kind="stable")[:K]
            order = order[np.isfinite(flat[order])]
        cnt = np.bincount(order // self.kcap, minlength=NREG)
        st["nreg"] = cnt
        return [(r, self.rank_nodes[r][:int(cnt[r])]) for r in range(NREG) if cnt[r]]

    def update(self, st, t, nodes, obs):
        pos = 0
        for r, arr in nodes:
            k = len(arr)
            a, b = self.aff[min(k, self.kcap)]
            s = obs[pos:pos + k].sum(); pos += k
            v = max(a[r] * s + b[r], 0.0)
            st["Rh"][r, t] = self.gamma * v + (1 - self.gamma) * self.prior[r]
            st["mu"][r] = st["Rh"][r, t]
            st["age"][r] = 0.0
        st["age"] += 1.0

    def decode(self, st, t):
        return st["Rh"][:, t]


# ------------------------------------------------------------------ 记录构造
def fold_recs(s, act, region_pos):
    recs = []
    for j, xa, _ in EC.iter_subject(s, act):
        W = xa.shape[1] - DMAX
        if W < MIN_WIN:
            continue
        recs.append((j, P.region_mass(xa, region_pos)[:, :W],
                     np.maximum(xa, 0.0).astype(np.float64)[:, :W]))
    return recs


# ------------------------------------------------------------------ 整库缓存（22 受试者一次读入，约 19 MB）
@lru_cache(maxsize=1)
def subject_data():
    """[(j -> X(361,W) float32)]，W=n−DMAX。避免逐折重复解 HDF5。"""
    act, region_pos, ns, na, rc = geom()
    out = []
    for s in range(ns):
        d = {}
        for j, xa, _ in EC.iter_subject(s, act):
            W = xa.shape[1] - DMAX
            if W < MIN_WIN:
                continue
            d[j] = np.maximum(xa[:, :W], 0).astype(np.float32)
        out.append(d)
    return out


@lru_cache(maxsize=1)
def mass_data():
    """[{j -> Rt(18,W) float64}]，40 MB，一次算好复用。"""
    act, region_pos, ns, na, rc = geom()
    d = subject_data()
    return [{j: P.region_mass(X, region_pos).astype(np.float64) for j, X in sorted(d[s].items())}
            for s in range(ns)]


def recs_cached(s, region_pos):
    d = subject_data()[s]
    m = mass_data()[s]
    return [(j, m[j], X) for j, X in sorted(d.items())]


def fit_affine_pernode(tot, region_pos):
    """逐节点单点回归后取平均 ⇒ 可服务"每帧换节点"的策略（轮询/随机）。"""
    import numpy as _np
    N = tot["N"]
    a = _np.zeros(NREG); b = _np.zeros(NREG)
    for r, idx in enumerate(region_pos):
        sy = tot["Sy"][r]
        aa, bb = [], []
        for j in range(len(idx)):
            sx = tot["Sx"][r][j]; sxx = tot["Sxx"][r][j, j]; sxy = tot["Sxy"][r][j]
            den = sxx - sx * sx / N
            if den <= 1e-12:
                continue
            aj = (sxy - sx * sy / N) / den
            aa.append(aj); bb.append(sy / N - aj * sx / N)
        a[r] = float(_np.mean(aa)) if aa else 0.0
        b[r] = float(_np.mean(bb)) if bb else float(sy / N)
    return a, b

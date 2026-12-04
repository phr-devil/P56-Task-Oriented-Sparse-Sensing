"""R24 跨库库：把 R23 的 2×2（证据 × 探索）与策略族搬到任意 (通道, 区, 分组) 数据集。

设计约束
--------
1. **同一解码能力**：逐区仿射 `y_r ≈ a_r·Σ_{j∈S_r} x_j + b_r`，训练侧最小二乘，三库同式。
2. **同一因果信息边界**：`select()` 只看到策略自己的状态；`X`、`Rt` 不进策略；
   每帧读到的节点索引由 `run()` 交给 `update()`，读多少点硬性 ≤ K=18，超了直接抛错。
3. **同一调参资源**：所有超参只用**训练侧**统计量（`tot` 与训练帧的质量变化分位），
   唯一例外是 `TunedUCB` 的 β 扫描，明确标为"测试侧 oracle 调参的强基线"。
4. **分组合法**：D1 = 受试者（22）；EgoTactile = 受试者（11，`p001…p011`）；
   STAG = **记录级**（82 个 recordingId，不虚构受试者身份）。

M4a 绝对值的跨库比较是**无效**的（区数与份额空间维度不同）；可比较的是交互项符号/幅度与相对量。
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "p_b"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "56-data"))  # 仅用于 r20_newdb 的只读适配器

import protocol as P          # noqa: E402
import r19_a0 as A0           # noqa: E402
import r23_lib as L           # noqa: E402

K = 18
DATA = Path("D:/workbuddy-work/56-data")


# ------------------------------------------------------------------ 数据集容器
class DS:
    """records: [(gkey, X(C,N))]；reg_idx: [array]；folds: {fold_key: [record_idx]}"""

    def __init__(self, name, nreg, nch, region_pos, rec_X, rec_g, folds, unit):
        self.name, self.nreg, self.nch = name, nreg, nch
        self.region_pos = region_pos
        self.rec_X = rec_X                # list of (C,N) float32
        self.rec_g = rec_g                # list of gkey
        self.folds = folds                # dict fold_key -> list of record idx
        self.unit = unit
        self._loc = None

    @property
    def locmap(self):
        if self._loc is None:
            lm = {}
            for r, idx in enumerate(self.region_pos):
                for i, p in enumerate(idx):
                    lm[int(p)] = i
            self._loc = lm
        return self._loc

    def Rt_of(self, j):
        X = self.rec_X[j]
        out = np.zeros((self.nreg, X.shape[1]), dtype=np.float32)
        for r, idx in enumerate(self.region_pos):
            if len(idx):
                out[r] = X[idx, :].sum(axis=0)
        return out

    def recs(self, fold_key):
        return [(j, self.Rt_of(j), self.rec_X[j]) for j in self.folds[fold_key]]


# ------------------------------------------------------------------ 统计量
def _empty_tot(nreg):
    return {"Sx": [None] * nreg, "Sxy": [None] * nreg, "Sxx": [None] * nreg,
            "Sy": np.zeros(nreg), "Syy": np.zeros(nreg), "N": 0.0}


def _add_tot(dst, src):
    dst["N"] += src["N"]; dst["Sy"] += src["Sy"]; dst["Syy"] += src["Syy"]
    for r in range(len(dst["Sy"])):
        if src["Sxx"][r] is None:
            continue
        if dst["Sxx"][r] is None:
            dst["Sx"][r] = src["Sx"][r].copy()
            dst["Sxy"][r] = src["Sxy"][r].copy()
            dst["Sxx"][r] = src["Sxx"][r].copy()
        else:
            dst["Sx"][r] += src["Sx"][r]
            dst["Sxy"][r] += src["Sxy"][r]
            dst["Sxx"][r] += src["Sxx"][r]
    return dst


def merge_tot(stats):
    nreg = len(stats[0]["Sy"])
    out = _empty_tot(nreg)
    for s in stats:
        _add_tot(out, s)
    return out


def accum_generic(ds, rec_idx):
    """对一组记录累加足够统计量（float64 计算，float32 存储）。"""
    nreg = ds.nreg
    st = _empty_tot(nreg)
    for j in rec_idx:
        X = ds.rec_X[j].astype(np.float64)
        Rt = ds.Rt_of(j).astype(np.float64)
        st["N"] += Rt.shape[1]
        st["Sy"] += Rt.sum(axis=1)
        st["Syy"] += (Rt * Rt).sum(axis=1)
        for r, idx in enumerate(ds.region_pos):
            if not len(idx):
                continue
            Xr = X[idx, :]
            c = Xr.sum(axis=1)
            xy = Xr @ Rt[r]
            G = Xr @ Xr.T
            if st["Sxx"][r] is None:
                st["Sx"][r], st["Sxy"][r], st["Sxx"][r] = c, xy, G
            else:
                st["Sx"][r] += c; st["Sxy"][r] += xy; st["Sxx"][r] += G
    return st


def stats_by_group(ds):
    out = {}
    for g, idxs in ds.folds.items():
        out[g] = accum_generic(ds, idxs)
    return out


# ------------------------------------------------------------------ 拟合与选点
def top_nodes(tot, region_pos, k):
    out = {}
    for r, idx in enumerate(region_pos):
        kk = min(k, len(idx))
        order = np.argsort(-tot["Sx"][r])[:kk]
        out[r] = np.asarray(idx)[order]
    return out


def fit_affine(tot, subsets, locmap, nreg):
    """`subsets`: r -> 全局通道 id 数组。返回 (a, b)。"""
    N = tot["N"]
    a = np.zeros(nreg); b = np.zeros(nreg)
    for r in range(nreg):
        Sg = np.asarray(subsets.get(r, []), dtype=int)
        S = np.array([locmap[int(p)] for p in Sg], dtype=int) if Sg.size else Sg
        if tot["Sxx"][r] is None:
            continue
        if S.size == 0:
            b[r] = float(tot["Sy"][r] / max(N, 1.0)); continue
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


def region_sd(tot):
    h = tot["Sy"] / max(tot["N"], 1.0)
    return h, np.sqrt(np.maximum(tot["Syy"] / max(tot["N"], 1.0) - h * h, 0.0))


def bank(tot, ds, ks=(1, 2, 3)):
    """k → (subsets, a, b)：每区取训练侧前 k 个节点。"""
    out = {}
    for k in ks:
        sub = top_nodes(tot, ds.region_pos, k)
        a, b = fit_affine(tot, sub, ds.locmap, ds.nreg)
        out[k] = (sub, a, b)
    return out


# ------------------------------------------------------------------ 策略
class Plan:
    def init(self, W):
        return {}

    def select(self, st, t):
        raise NotImplementedError

    def update(self, st, t, nodes, obs):
        pass

    def decode(self, st, t):
        raise NotImplementedError


class Static(Plan):
    def __init__(self, sub, a, b, nreg):
        self.sub, self.a, self.b, self.nreg = sub, a, b, nreg

    def init(self, W):
        return {"Rh": np.repeat(self.b[:, None], W, axis=1)}

    def select(self, st, t):
        return [(r, self.sub[r]) for r in self.sub if len(self.sub[r])]

    def update(self, st, t, nodes, obs):
        pos = 0
        for r, arr in nodes:
            kk = len(arr)
            s = obs[pos:pos + kk].sum(); pos += kk
            st["Rh"][r, t] = max(self.a[r] * s + self.b[r], 0.0)

    def decode(self, st, t):
        return st["Rh"][:, t]


class Dyn(Plan):
    """逐帧选 m 区、每区 k 点；index 决定选谁（与 R23 `FocusDynamic` 同规则）。

    mode: ucb（R22 原规则：读过的区用实读值，未读区用 prior+β·sd）/ rand / rrall /
          sigma（仅 σ，带年龄）/ mu（无探索，会自锁）
    split: None 或 dict(thr=[τ1,τ2], ks=[k_hi,k_mid,k_lo])，按"解码总质量的相对变化"切 k。
    age_cap: >0 时，把 (m-1) 个 UCB 槽位 + 1 个"最久未读"槽位。
    """

    def __init__(self, banks, nreg, m, sd, prior, mode="ucb", beta=0.5, k=2,
                 rng=None, age_cap=False, split=None, w=None):
        self.banks, self.nreg, self.m = banks, nreg, m
        self.sd, self.prior = np.asarray(sd, float), np.asarray(prior, float)
        self.mode, self.beta, self.k = mode, beta, k
        self.rng, self.age_cap, self.split = rng, age_cap, split
        self.w = np.ones(nreg) if w is None else np.asarray(w, float)
        self.ptr = 0

    def init(self, W):
        return {"Rh": np.repeat(self.prior[:, None], W, axis=1),
                "mu": self.prior.copy(), "age": np.full(self.nreg, 1e6),
                "held": np.zeros(self.nreg, dtype=bool),
                "tot_prev": np.nan, "k_hist": []}

    def _k_t(self, st):
        if not self.split:
            return self.k
        t = st["tot_prev"]
        if not np.isfinite(t):
            return self.split["ks"][1]
        cur = float(np.maximum(st["mu"], 0.0).sum())
        z = abs(cur - t) / max(t, 1e-9)
        th = self.split["thr"]
        if z >= th[1]:
            return self.split["ks"][0]
        if z >= th[0]:
            return self.split["ks"][1]
        return self.split["ks"][2]

    def _index(self, st):
        if self.mode == "mu":
            return np.where(st["held"], st["mu"], self.prior)
        if self.mode == "ucb":
            return np.where(st["held"], st["mu"], self.prior + self.beta * self.sd)
        if self.mode == "sigma":
            return self.sd * np.sqrt(1.0 + st["age"] / 60.0)
        return st["mu"]

    def select(self, st, t):
        kk = self._k_t(st)
        m = min(self.m, K // kk) if not self.split else K // kk
        st["k_hist"].append(kk)
        if self.mode == "rrall":
            A = [(self.ptr + i) % self.nreg for i in range(m)]
            self.ptr += 1
        elif self.mode == "rand":
            A = list(self.rng.choice(self.nreg, m, replace=False))
        else:
            A = list(np.argsort(-self._index(st))[:m])
            if self.age_cap and m > 1:
                rest = [r for r in range(self.nreg) if r not in A]
                if rest:
                    old = max(rest, key=lambda r: st["age"][r])
                    A[-1] = old
        A = sorted(set(int(x) for x in A))
        sub = self.banks[kk][0]
        return [(r, sub[r]) for r in A]

    def update(self, st, t, nodes, obs):
        kk = st["k_hist"][-1] if st["k_hist"] else self.k
        _sub, a, b = self.banks[kk]
        pos, read = 0, np.zeros(self.nreg, dtype=bool)
        mu = st["mu"]
        for r, arr in nodes:
            k2 = len(arr)
            s = obs[pos:pos + k2].sum(); pos += k2
            v = max(a[r] * s + b[r], 0.0)
            st["Rh"][r, t] = v
            mu[r] = v; st["age"][r] = 0.0; read[r] = True
        st["age"] += 1.0
        st["held"] = read
        mu[~read] = self.prior[~read]
        st["tot_prev"] = float(np.maximum(mu, 0.0).sum())

    def decode(self, st, t):
        return st["Rh"][:, t]


# ------------------------------------------------------------------ 评价器
def score(Rt_by, Rh_by):
    out = A0.m4a_of(Rt_by, Rh_by)
    return {"M4a": out["M4a"], "M2": out["M2"], "ZFR": out["ZFR"],
            "per_region": [float(v) for v in out["per_region"]]}


def run(recs, plan, budget=K, tag="", diag=False):
    Rt_by, Rh_by = {}, {}
    maxread, nread, nfr = 0, 0, 0
    cov_all, z_all, k_all = [], [], []
    for j, Rt, X in recs:
        W = Rt.shape[1]
        st = plan.init(W)
        Rh = np.empty((Rt.shape[0], W), dtype=np.float64)
        cov = np.zeros((Rt.shape[0], W), dtype=bool) if diag else None
        for t in range(W):
            nodes = plan.select(st, t)
            flat = (np.concatenate([np.asarray(v, dtype=int) for _r, v in nodes])
                    if nodes else np.zeros(0, dtype=int))
            if flat.size > budget:
                raise RuntimeError(f"{tag}: frame {t} 读到 {flat.size} > 预算 {budget}")
            maxread = max(maxread, int(flat.size)); nread += int(flat.size)
            obs = X[flat, t].astype(np.float64) if flat.size else np.zeros(0)
            plan.update(st, t, nodes, obs)
            Rh[:, t] = plan.decode(st, t)
            if diag:
                for r, _arr in nodes:
                    cov[r, t] = True
        Rt_by[j] = np.asarray(Rt, dtype=np.float64); Rh_by[j] = Rh
        nfr += W
        if diag:
            cov_all.append(cov)
            z_all.append(np.diff(np.concatenate([[0.0], st["tot_prev"] * 0 + 0.0])) if False else None)
            k_all.append(list(st["k_hist"]))
    res = score(Rt_by, Rh_by)
    res["max_nodes_per_frame"] = maxread
    res["mean_nodes_per_frame"] = nread / max(1, nfr)
    if diag:
        res["cov"] = cov_all
        res["k_hist"] = k_all
    return res


# ------------------------------------------------------------------ 诊断量（只用于机制，不进入策略）
def fold_stats(Rt_list):
    """测试折的真实状态统计：有效区数、活动率、波动、零质量率。"""
    Rt = np.hstack(Rt_list)
    if Rt.shape[0] == 0 or Rt.shape[1] == 0:
        return {}
    s = Rt / np.maximum(Rt.sum(axis=0, keepdims=True), 1e-12)
    mean_share = s.mean(axis=1)
    p = mean_share / max(mean_share.sum(), 1e-12)
    eff = float(1.0 / max((p * p).sum(), 1e-12))
    act_rate = float((Rt > 0).mean())
    Mt = Rt.sum(axis=0)
    dM = np.abs(np.diff(Mt)) / np.maximum(Mt[:-1], 1e-12)
    return {"eff_regions": eff,
            "activity_rate": act_rate,
            "volatility": float(np.nanmean(dM)) if dM.size else 0.0,
            "zero_mass_rate": float((Mt <= 0).mean()),
            "mass_mean": float(Mt.mean())}


# ------------------------------------------------------------------ 三个数据集
def ds_d1(max_folds=None):
    act, region_pos, ns, na, _rc = L.geom()
    folds = {}
    stats = {}
    for s in range(ns if max_folds is None else min(ns, max_folds)):
        folds[s] = [s]
        stats[s] = L.accum_subject(s, act, region_pos)
    # 记录本体按需取（内存大），用 recs_cached
    recs_by_fold = {s: L.recs_cached(s, region_pos) for s in folds}
    ds = DS("D1", 18, len(act), region_pos, None, None, folds, "subject")
    ds.stats = stats
    ds.recs_override = recs_by_fold
    return ds


def ds_ego():
    import r20_newdb as N
    recs, reg_idx = N.load_egotactile(cache=False)
    subs = sorted(set(r[0] for r in recs))
    folds = {s: [] for s in subs}
    for i, (sub, _obj, _X) in enumerate(recs):
        folds[sub].append(i)
    ds = DS("EgoTactile", len(reg_idx), recs[0][2].shape[0],
            reg_idx, [r[2].astype(np.float32) for r in recs],
            [r[0] for r in recs], folds, "subject")
    ds.stats = {s: accum_generic(ds, idx) for s, idx in folds.items()}
    ds.recs_override = None
    return ds


def ds_stag():
    import r20_newdb as N
    recs, reg_idx, nvalid = N.load_stag(nreg=18, seed=0)
    folds = {i: [i] for i in range(len(recs))}
    ds = DS("STAG", len(reg_idx), recs[0][2].shape[0],
            reg_idx, [r[2].astype(np.float32) for r in recs],
            [r[1] for r in recs], folds, "recording")
    ds.stats = {i: accum_generic(ds, idx) for i, idx in folds.items()}
    ds.recs_override = None
    ds.n_valid_taxel = nvalid
    return ds


def get(ds):
    if ds.recs_override is not None:
        return lambda g: ds.recs_override[g]
    return lambda g: ds.recs(g)

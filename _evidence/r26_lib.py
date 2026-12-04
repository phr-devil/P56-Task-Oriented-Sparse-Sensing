# -*- coding: utf-8 -*-
"""R26 共享库：时空交织读出 + 有状态（时序）解码器 + 反事实价值接口。

与 R25 的关系
-------------
R25 证明了两件事：(i) 解码先验是一阶因素；(ii) 逐帧独立决策"秩可预测但不可干预"
（sigma top-1 捕获率在 EGO 为 -0.52）。R26 的出发点是：**逐帧独立的失败可能不是
风险模型的问题，而是把每帧当成独立样本**。触觉信号在相邻帧之间高度相关，
因此真正可用的机制是「时空交织读出 + 时序补全」，而不是更好的逐帧启发式。

三个核心组件
------------
1. `PhasePolicy`：把 18 个区划成 P 个互不相交的相位，按 t % P 轮转。
   每帧只读 K/P 个区 -> 读点数下降 (1 - 1/P)，但每个区每 P 帧必被刷新一次。
2. 有状态解码器（`CarryDec` / `TempRidge` / `TempMLP`）：
   只用**过去的合法观测**做 carry-forward / 学习式补全，不触碰当前帧未读真值。
3. `run_seq`：支持有状态解码器的运行器；`M4a` 仍由 `r24_lib.score` 给出（口径不变）。

口径纪律
--------
- 所有 M4a 走 `r24_lib.score` -> `r19_a0.m4a_of` -> `protocol.cvar_region_activity`。
- 训练侧可用密集真值（构造标签），**测试侧 decode 只接收 rd（合法观测）+ mask**。
- 神谕接口只出现在 `oracle_*` 函数里，标 DIAGNOSTIC。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "p_b"))

import r24_lib as R          # noqa: E402
import r25_lib as Q          # noqa: E402

K = 18
M_REG = 9


# --------------------------------------------------------------- 数据
def load(db):
    if db == "d1":
        return R.ds_d1(), "D1"
    if db == "ego":
        return R.ds_ego(), "EGO"
    if db == "stag":
        return R.ds_stag(), "STAG"
    raise KeyError(db)


def fold_ctx(ds, g):
    """折级训练侧量：prior/sd/sub2/a2/b2 + 训练侧统计量。"""
    tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
    _h, sd = R.region_sd(tot)
    sub2, a2, b2 = R.bank(tot, ds, ks=(2,))[2]
    prior_m = np.array([tot["Sy"][r] / max(tot["N"], 1.0) for r in range(ds.nreg)])
    return {"tot": tot, "sd": np.asarray(sd, float), "sub": sub2,
            "a2": np.asarray(a2, float), "b2": np.asarray(b2, float),
            "prior_m": prior_m, "nreg": ds.nreg}


# --------------------------------------------------------------- 相位划分
def phases_balanced(nreg, P, order=None, seed=0):
    """把区均衡分成 P 个互不相交相位（大小差 ≤1）。order 给出优先序（如按 b2 降序）。"""
    if order is None:
        order = np.random.default_rng(seed).permutation(nreg)
    order = list(np.asarray(order, int))
    out = [[] for _ in range(P)]
    for i, r in enumerate(order):
        out[i % P].append(int(r))
    return [sorted(x) for x in out]


class PhasePolicy:
    """互不相交相位轮转：第 t 帧读 phases[t % P]。m 由相位大小决定。"""

    def __init__(self, sub, phases, offset=0):
        self.sub = sub
        self.phases = [list(map(int, p)) for p in phases]
        self.P = len(self.phases)
        self.offset = offset

    def init(self, nreg, W):
        return {"age": np.zeros(nreg), "held": np.zeros(nreg, bool)}

    def select(self, st, t):
        ph = self.phases[(t + self.offset) % self.P]
        return [(int(r), self.sub[int(r)]) for r in ph]

    def observe(self, st, rd):
        st["age"] += 1.0
        for r in rd:
            st["age"][r] = 0.0
            st["held"][r] = True


class BudgetedPhasePolicy(PhasePolicy):
    """相位 + 每帧额外读 1 个「最陈旧」区（用于把 m 提到超过相位大小的整数）。"""

    def __init__(self, sub, phases, extra=1, offset=0):
        super().__init__(sub, phases, offset)
        self.extra = int(extra)

    def select(self, st, t):
        base = super().select(st, t)
        got = {r for r, _ in base}
        if self.extra > 0:
            cand = [r for r in range(len(st["age"])) if r not in got]
            cand.sort(key=lambda r: -st["age"][r])
            for r in cand[: self.extra]:
                base.append((int(r), self.sub[int(r)]))
        return base


# --------------------------------------------------------------- 解码器
class SeqDecoder:
    """有状态解码器基类：`decode(rd, mask, st)` 只允许用 rd / mask / st（历史）。"""

    name = "seq"
    needs_fit = False

    def __init__(self, prior, sd=None, a=None, b=None):
        self.prior = np.asarray(prior, float)
        self.sd = np.zeros_like(self.prior) if sd is None else np.asarray(sd, float)
        self.a, self.b = a, b
        self.nreg = self.prior.size
        self.reset()

    # -- 生命周期
    def reset(self):
        self.last = self.prior.copy()
        self.last_tot = float(np.maximum(self.prior, 0).sum())
        self.age = np.full(self.nreg, 0.0)
        self.t = 0

    def fit(self, *a, **kw):
        return self

    # -- 单帧
    def decode(self, rd, mask, st=None):
        out = self.last.copy()
        for r, v in rd.items():
            out[r] = v
        self.last = out.copy()
        self.age += 1.0
        for r in rd:
            self.age[r] = 0.0
        self.last_tot = float(np.maximum(out, 0).sum())
        self.t += 1
        return self._post(out, rd, mask)

    def _post(self, out, rd, mask):
        return out

    def __repr__(self):
        return f"<{self.name}>"


class SeqMean(SeqDecoder):
    """未读区 = 按区无条件均值（= R25 `mean`，无状态对照）。"""

    name = "mean"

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


class SeqZero(SeqMean):
    name = "zero"

    def decode(self, rd, mask, st=None):
        out = np.zeros(self.nreg)
        for r, v in rd.items():
            out[r] = v
        self.last = out.copy()
        self.last_tot = float(np.maximum(out, 0).sum())
        self.age += 1.0
        for r in rd:
            self.age[r] = 0.0
        self.t += 1
        return out


class CarryDec(SeqDecoder):
    """hold-last：未读区沿用上次观测值；可选全局幅度重标定。

    rescale=True 时用 `Mhat_now / Mhat_last` 缩放 carry 值（补偿跨记录幅度漂移，
    R16 记录到跨记录幅度差 35 倍）。`Mhat_*` 只由已观测值构成，合法。
    """

    name = "carry"

    def __init__(self, prior, sd=None, a=None, b=None, rescale=False, shrink=1.0):
        super().__init__(prior, sd, a, b)
        self.rescale = rescale
        self.shrink = shrink

    def decode(self, rd, mask, st=None):
        prev = self.last.copy()
        prev_tot = max(self.last_tot, 1e-9)
        out = prev.copy()
        for r, v in rd.items():
            out[r] = v
        out = np.maximum(out, 0.0)
        if self.rescale:
            cur = float(out.sum())
            s = cur / prev_tot
            s = float(np.clip(s, 0.5, 2.0))
            U = ~np.asarray(mask, bool)
            out[U] = prev[U] * s
        if self.shrink != 1.0:
            U = ~np.asarray(mask, bool)
            out[U] = out[U] * self.shrink
        self.last = out.copy()
        self.last_tot = float(np.maximum(out, 0).sum())
        self.age += 1.0
        for r in rd:
            self.age[r] = 0.0
        self.t += 1
        return out


class TempRidge(SeqDecoder):
    """学习式时序补全（Ridge）。特征只用合法量：上次值/年龄/先验/sd/全局量。

    训练标签来自训练折的密集真值（允许）；测试时只喂 rd/mask/历史。
    """

    name = "tridge"
    needs_fit = True

    def __init__(self, prior, sd=None, a=None, b=None, lam=1.0, log=True):
        super().__init__(prior, sd, a, b)
        self.lam = lam
        self.log = log
        self.W = None

    # 特征：per-region + 全局 3 项
    def _feat(self, val, last, age, tot_now, tot_last, mask):
        n = self.nreg
        lv = np.log1p(np.maximum(last, 0)) if self.log else last
        f = np.zeros((n, 7))
        f[:, 0] = lv
        f[:, 1] = np.log1p(age)
        f[:, 2] = self.prior
        f[:, 3] = self.sd
        f[:, 4] = np.log1p(max(tot_now, 0))
        f[:, 5] = np.log1p(max(tot_last, 0)) - np.log1p(max(tot_now, 0))
        f[:, 6] = np.asarray(mask, float)
        return f

    def fit(self, X, Y, lam=None, **kw):
        """X: (n,7) 特征；Y: (n,) 目标（已按需 log1p）。闭式 Ridge。"""
        lam = self.lam if lam is None else lam
        n, d = X.shape
        A = X.T @ X + lam * np.eye(d)
        A[0, 0] -= lam * 0.0          # 截距不加惩罚
        b = X.T @ Y
        self.W = np.linalg.solve(A, b)
        return self

    def decode(self, rd, mask, st=None):
        prev = self.last.copy()
        prev_tot = max(self.last_tot, 1e-9)
        out = prev.copy()
        for r, v in rd.items():
            out[r] = v
        out = np.maximum(out, 0.0)
        U = ~np.asarray(mask, bool)
        if U.any() and self.W is not None:
            tot_now = float(out.sum())
            f = self._feat(out, prev, self.age, tot_now, prev_tot, mask)
            f = np.hstack([f, np.ones((self.nreg, 1))])
            pred = f @ self.W
            pred = np.expm1(np.maximum(pred, 0)) if self.log else np.maximum(pred, 0)
            pred = np.maximum(pred, 0.0)
            out[U] = pred[U]
        self.last = out.copy()
        self.last_tot = float(np.maximum(out, 0).sum())
        self.age += 1.0
        for r in rd:
            self.age[r] = 0.0
        self.t += 1
        return out




class RotatePolicy:
    """轮转覆盖：P 个相位，每个相位覆盖 n_cov 个区；每个区每 P 帧被读一次以上。

    构造保证每个区在 P 个相位里出现 n_cov*P/nreg 次（整数），
    使「每帧 sensel 数」恒为 n_cov 且「每区年龄」有界。
    """

    def __init__(self, sub, nreg, n_cov, P):
        self.sub = sub
        self.P = P
        self.nreg = nreg
        self.sets = build_rot_sets(nreg, n_cov, P)

    def init(self, nreg, W):
        return {}

    def select(self, st, t):
        S = self.sets[t % self.P]
        return [(int(r), self.sub[int(r)]) for r in S if len(self.sub[int(r)])]


def build_rot_sets(nreg, n_cov, P):
    """相位 p 覆盖区 [(p*n_cov + i) % nreg for i in range(n_cov)]。

    当 n_cov*P 是 nreg 的整数倍 k 时，每个区在 P 帧内恰好被覆盖 k 次，
    每帧 sensel 数恒为 n_cov，每区年龄 <= P-1。构造是可复现的（无随机）。
    """
    return [sorted({(p * n_cov + i) % nreg for i in range(n_cov)}) for p in range(P)]


# --------------------------------------------------------------- 运行器
class WrapR25(SeqDecoder):
    """把 R25 的（无状态）解码器包成有状态接口；用于口径对照与回归。"""

    def __init__(self, dec):
        self.inner = dec
        super().__init__(dec.prior, dec.sd, getattr(dec, "a", None), getattr(dec, "b", None))
        self.name = getattr(dec, "name", "r25")
        self.needs_fit = getattr(dec, "needs_fit", True)

    def fit(self, Y, C, **kw):
        self.inner.fit(Y, C, **kw)
        return self

    def decode(self, rd, mask, st=None):
        out = self.inner.decode(rd, mask)
        self.last = np.asarray(out, float).copy()
        self.last_tot = float(np.maximum(self.last, 0).sum())
        self.age += 1.0
        for r in rd:
            self.age[r] = 0.0
        self.t += 1
        return out


def run_seq(recs, pol, dec, nreg, a2, b2, collect=False):
    """一折：policy 选点 -> 测得 -> 有状态解码 -> 拼 Rh（M4a 由 R.score 给）。"""
    Rt_by, Rh_by = {}, {}
    nread, nfr = 0, 0
    diag = {"share_err": [], "age_mean": []}
    for j, Rt, X in recs:
        W = Rt.shape[1]
        st = pol.init(nreg, W)
        dec.reset()
        Rh = np.empty((nreg, W), float)
        for t in range(W):
            nodes = pol.select(st, t)
            rd = {}
            for r, arr in nodes:
                arr = np.asarray(arr, int)
                s = float(X[arr, t].sum())
                rd[r] = max(a2[r] * s + b2[r], 0.0)
            nread += sum(len(np.asarray(arr, int)) for _r, arr in nodes)
            mask = np.zeros(nreg, bool)
            mask[list(rd.keys())] = True
            rhat = dec.decode(rd, mask, st)
            Rh[:, t] = rhat
            st["rhat"] = rhat
            if hasattr(pol, "observe"):
                pol.observe(st, rd)
            if collect and t:
                y = Rt[:, t].astype(float)
                M = y.sum()
                if M > 0:
                    rh = np.maximum(rhat, 0.0)
                    den = rh.sum()
                    if den > 0:
                        sq = rh / den - y / M
                        diag["share_err"].append(float(np.abs(sq[~mask]).mean()))
        Rt_by[j] = np.asarray(Rt, float)
        Rh_by[j] = Rh
        nfr += W
    out = R.score(Rt_by, Rh_by)
    out["mean_nodes_per_frame"] = nread / max(1, nfr)
    if collect and diag["share_err"]:
        out["unread_share_err"] = float(np.mean(diag["share_err"]))
    return out


# --------------------------------------------------------------- 诊断
def share_autocorr(recs, lags=(1, 2, 3, 5, 10, 20)):
    """逐区份额的帧间相关（pooled）。用于判断时序 carry 的可利用性。"""
    num = {L: [] for L in lags}
    for _j, Rt, _X in recs:
        y = np.asarray(Rt, float)
        M = y.sum(axis=0)
        ok = M > 0
        if ok.sum() < 3:
            continue
        s = y[:, ok] / M[ok]
        W = s.shape[1]
        for L in lags:
            if W <= L:
                continue
            a = s[:, :-L].ravel()
            b = s[:, L:].ravel()
            if a.size < 10:
                continue
            num[L].append((a, b))
    out = {}
    for L in lags:
        if not num[L]:
            out[L] = float("nan")
            continue
        a = np.concatenate([x[0] for x in num[L]])
        b = np.concatenate([x[1] for x in num[L]])
        if a.std() < 1e-12 or b.std() < 1e-12:
            out[L] = float("nan")
            continue
        out[L] = float(np.corrcoef(a, b)[0, 1])
    return out


def staleness_curve(recs, lags=(1, 2, 3, 5, 10)):
    """只读「上次值 carry」的份额误差随滞后增长（不含任何学习）。"""
    out = {}
    for L in lags:
        errs = []
        for _j, Rt, _X in recs:
            y = np.asarray(Rt, float)
            M = y.sum(axis=0)
            ok = M > 0
            if ok.sum() <= L + 2:
                continue
            s = y[:, ok] / M[ok]
            W = s.shape[1]
            for t in range(L, W):
                errs.append(float(np.abs(s[:, t] - s[:, t - L]).mean()))
        out[L] = float(np.mean(errs)) if errs else float("nan")
    return out

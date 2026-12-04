# -*- coding: utf-8 -*-
"""R29 共享库：任务不变性驱动的功能子空间主动感知（TIFS）。

功能量是份额 y = m/M（M = 1ᵀm），其微分是闭包投影

    dy = J dm,   J = (I - y 1ᵀ)/M

读区集合 S（各区深度 s_r → 读数噪声 v_r(s)）对功能协方差的条件下降为

    V(S|H) = tr[ J P_{:,S} (P_SS + R_S)^{-1} P_{S,:} Jᵀ ]

单区边际（**替换方差**形式，本库实际使用）
------------------------------------------
本项目的估计器只使用"最近一次读数"，不在帧间平均噪声。因此读后不是贝叶斯
后验收缩（P ← P·v/(P+v)），而是**方差被替换**：P_rr ← v_r(s)。对应的边际收益

    Δ_r = ||J P e_r||² · (P_rr - v_r(s)) / P_rr²      （v ≥ P 时为 0）

这个形式有一个决定性的行为差异：同深度重读一个刚读过的区收益恰为 0，分配器
被迫去做**覆盖**而不是反复精读同几个区。R29 首版误用贝叶斯形式，把"重复读"
当成噪声平均，D1 上比 R28 调度差 30%，已修正。

三条分离表征（任务不变性）
--------------------------
1. **共同尺度** M：m → c·m 对 y 无影响，J 自动消去。
2. **相对空间结构** Corr(y)：无量纲，承载差模，是 P 的形状。
3. **任务相关不确定性** p2_r = v_r(s_last) + q_r·age_r·E[M²]：随记录尺度等变。

代数推论（不是经验判据）：P 纯共同模 ⇒ J P e_r ≡ 0 ⇒ 所有区功能价值为 0。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "p_b"))

import r24_lib as R          # noqa: E402
import r26_lib as X          # noqa: E402
import r28_lib as E28        # noqa: E402

K = 18


# --------------------------------------------------------------- 充分统计量工具
def _fit(tot, r, S):
    N = tot["N"]
    if tot["Sxx"][r] is None:
        return 0.0, 0.0
    if len(S) == 0:
        return 0.0, float(tot["Sy"][r] / max(N, 1.0))
    S = np.asarray(S, int)
    sff = float(tot["Sxx"][r][np.ix_(S, S)].sum())
    sf = float(tot["Sx"][r][S].sum())
    sfy = float(tot["Sxy"][r][S].sum())
    A = np.array([[sff, sf], [sf, N]])
    v = np.array([sfy, float(tot["Sy"][r])])
    try:
        a, b = np.linalg.solve(A, v)
    except np.linalg.LinAlgError:
        return 0.0, float(tot["Sy"][r] / max(N, 1.0))
    return float(a), float(b)


def _sse(tot, r, S, a, b):
    N = tot["N"]
    Sy, Syy = float(tot["Sy"][r]), float(tot["Syy"][r])
    if tot["Sxx"][r] is None:
        return Syy
    S = np.asarray(S, int)
    if len(S) == 0:
        return max(Syy - Sy * Sy / max(N, 1.0), 1e-12)
    sff = float(tot["Sxx"][r][np.ix_(S, S)].sum())
    sf = float(tot["Sx"][r][S].sum())
    sfy = float(tot["Sxy"][r][S].sum())
    return max(a * a * sff + 2 * a * b * sf + b * b * N
               - 2 * a * sfy - 2 * b * Sy + Syy, 1e-12)


def _var(tot, r, S, a, b):
    return _sse(tot, r, S, a, b) / max(tot["N"], 1.0)


# --------------------------------------------------------------- 节点序（三准则）
def order_mean(tot, ds):
    out = {}
    for r, idx in enumerate(ds.region_pos):
        if len(idx) == 0:
            out[r] = []
            continue
        mu = np.array([tot["Sx"][r][i] for i in range(len(idx))], float)
        out[r] = [int(idx[j]) for j in np.argsort(-mu)]
    return out


def order_sse(tot, ds, kmax=K):
    """样本内 SSE 贪心（R28 的准则；会偏向被挑中的低噪点）。"""
    return E28.greedy_order(tot, ds)


def order_cv(tot_a, tot_b, ds, kmax=K):
    """留出残差贪心：A 拟合、B 选点，直接最小化泛化读数方差 v_r(s)。"""
    out = {}
    for r, idx in enumerate(ds.region_pos):
        m = len(idx)
        if m == 0:
            out[r] = []
            continue
        chosen, rest = [], set(range(m))
        while rest and len(chosen) < kmax:
            bj, bv = None, None
            for j in rest:
                S = chosen + [j]
                a, b = _fit(tot_a, r, S)
                v = _sse(tot_b, r, S, a, b)
                if bv is None or v < bv:
                    bj, bv = j, v
            chosen.append(bj)
            rest.discard(bj)
            if bv is not None and bv <= 1e-12 * max(1.0, tot_b["N"]):
                break
        tail = [j for j in idx.tolist() if j not in set(chosen)]
        out[r] = [int(idx[j]) for j in chosen] + [int(t) for t in tail]
    return out


# --------------------------------------------------------------- 训练侧准备
def _tot(ds, fold_keys):
    return R.merge_tot([ds.stats[k] for k in fold_keys])


def _all_recs(ds, fold_keys):
    get = R.get(ds)
    for k in fold_keys:
        for j, Rt, Xm in get(k):
            yield j, Rt, Xm


def share_stat(ds, fold_keys, stride=7, maxrec=40000):
    """Cov(y)、ȳ、E[M²]、Var(M)。

    m = M·y ⇒ Cov(m) ≈ E[M²]·Cov(y) + Var(M)·ȳȳᵀ。
    直接令 m_r = μ_r(1+ε) 会把尺度低估约 100 倍（D1 上实测 P0 差两个数量级），
    这是 R29 首版 +14.9% 的第二来源。
    """
    Y, Ms = [], []
    for _j, Rt, _X in _all_recs(ds, fold_keys):
        tot = Rt.sum(axis=0)
        ok = tot > 0
        if ok.sum() == 0:
            continue
        Y.append((Rt[:, ok] / tot[ok])[:, ::stride].astype(np.float32))
        Ms.append(tot[::stride].astype(np.float64))
    if not Y:
        return None, None, None, None
    S = np.hstack(Y)
    Mv = np.concatenate(Ms)
    if S.shape[1] > maxrec:
        k = max(1, S.shape[1] // maxrec)
        S = S[:, ::k]
        Mv = Mv[::k]
    ybar = S.mean(axis=1).astype(float)
    Z = S - ybar[:, None]
    C = (Z @ Z.T) / max(S.shape[1] - 1, 1)
    return C.astype(float), ybar, float((Mv ** 2).mean()), float(Mv.var())


def drift_share(ds, fold_keys, cap=0.5):
    """q_r = 0.5·E[(Δy_r)²]（无量纲，随机游走漂移率）。"""
    acc = []
    for _j, Rt, _X in _all_recs(ds, fold_keys):
        Rt = np.asarray(Rt, float)
        if Rt.shape[1] < 3:
            continue
        tot = Rt.sum(axis=0)
        ok = tot > 0
        if ok.sum() < 2:
            continue
        s = Rt[:, ok] / tot[ok]
        acc.append(np.diff(s, axis=1)[:, ::5])
    if not acc:
        return np.full(ds.nreg, 1e-4)
    D = np.hstack(acc)
    q = 0.5 * (D ** 2).mean(axis=1)
    return np.clip(q, 1e-9, cap)


def ab_by_k(tot, order, ds, kmax=K):
    nreg = ds.nreg
    A = np.zeros((kmax + 1, nreg))
    B = np.zeros((kmax + 1, nreg))
    S = {}
    for r, idx in enumerate(ds.region_pos):
        S[r] = [ds.locmap[int(p)] for p in order[r] if int(p) in ds.locmap]
    for k in range(1, kmax + 1):
        for r in range(nreg):
            if not S[r]:
                A[k, r], B[k, r] = 0.0, float(tot["Sy"][r] / max(tot["N"], 1.0))
                continue
            A[k, r], B[k, r] = _fit(tot, r, S[r][:min(k, len(S[r]))])
    return A, B


def vtab_eval(tot, order, ds, A, B, kmax=K):
    nreg = ds.nreg
    V = np.zeros((kmax + 1, nreg))
    for r, idx in enumerate(ds.region_pos):
        o = [ds.locmap[int(p)] for p in order[r] if int(p) in ds.locmap]
        if not o:
            continue
        for k in range(1, kmax + 1):
            V[k, r] = _var(tot, r, o[:min(k, len(o))], A[k, r], B[k, r])
    return V


# --------------------------------------------------------------- 主机制
class VOI:
    """价值预测器 + 概率时空解码器（同一对象的两个角色）。

    select(t): 逐 sensel 贪心最大化 Δ_r = ||J P e_r||²(P_rr - v)/P_rr²；
    decode(rd, mask): 依 `dec` 产出区总量估计（carry / cond / kf / hyb）。
    """

    def __init__(self, mu0, C, q, V, A, B, banks, order, sizes, budget,
                 kappa=1.0, dec="carry", prior_m=None, S2=None, VM=None,
                 ybar=None, tmin=1.0, risk="trace", alpha=0.5, beta=2.0):
        self.mu0 = np.asarray(mu0, float)
        self.n = self.mu0.size
        C = np.asarray(C, float)
        d = np.sqrt(np.maximum(np.diag(C), 1e-12))
        self.Rc = C / np.outer(d, d)                    # 相关阵（差模结构）
        self.Rc = np.clip(self.Rc, -0.999, 0.999)
        np.fill_diagonal(self.Rc, 1.0)
        self.q = np.asarray(q, float)
        self.V = np.asarray(V, float)                   # (kmax+1, nreg)
        self.A, self.B = np.asarray(A, float), np.asarray(B, float)
        self.banks = banks
        self.order = order
        self.sizes = [int(s) for s in sizes]
        self.budget = int(budget)
        self.kappa = float(kappa)
        self.dec = dec
        self.prior_m = (self.mu0 if prior_m is None else np.asarray(prior_m, float))
        self.kmax = self.V.shape[0] - 1
        self.S2 = float(S2) if S2 is not None else float(np.mean(self.prior_m) ** 2)
        self.VM = float(VM) if VM is not None else 0.0
        self.ybar = (np.asarray(ybar, float) if ybar is not None
                     else self.prior_m / max(float(self.prior_m.sum()), 1e-9))
        self.tmin = float(tmin)
        self.risk = risk
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.M0 = max(float(np.maximum(self.prior_m, 0).sum()), 1e-9)
        self.scale = 1.0

    # ---- 状态
    def reset(self):
        self.mu = self.prior_m.copy()
        self.p2 = (self.kappa * (self.S2 * np.maximum(np.diag(self.Rc), 1e-12)
                                 + self.VM * self.ybar ** 2)
                   + np.maximum(self.V[1], 1e-9))
        self.age = np.zeros(self.n)
        self.depth = np.zeros(self.n, int)
        self.J = None
        self.scale = 1.0

    def _P(self):
        p = np.sqrt(np.maximum(self.p2, 1e-12))
        return self.Rc * np.outer(p, p)

    def _JL(self):
        mu = np.maximum(self.mu, 1e-12)
        M = float(mu.sum())
        return (np.eye(self.n) - np.outer(mu / M, np.ones(self.n))) / M

    def _Veff(self):
        return self.V * self.scale

    # ---- 分配
    def select(self, t):
        """逐 (区, 深度) 贪心：最大化"每 sensel 的功能风险下降"。

        gain(r,k) = w_r · ||J P e_r||² · (P_rr - v_k)/P_rr²,   cost = k sensel
        允许在同一帧内**重选深度**（既可加深也可降回浅读刷新），避免 R29 首版的
        "深度棘轮"（只增不减，导致覆盖率塌陷）。
        """
        n, sz = self.n, np.asarray(self.sizes, int)
        Mt = float(np.maximum(self.mu, 0).sum())
        self.scale = (Mt / self.M0) ** 2 if Mt > 1e-9 else 1.0
        if t > 0:
            self.p2 += self.q * self.age * self.S2 * self.scale
        self.J = J = self._JL()
        P = self._P()
        g = J @ P
        base = np.einsum("ij,ij->j", g, g)             # ||J P e_r||²
        if self.risk == "cvar":
            M = max(float(np.maximum(self.mu, 0).sum()), 1e-9)
            a = np.sqrt(np.maximum(np.diag(P), 1e-12)) / M   # 预测份额误差
            thr = float(np.quantile(a, 1.0 - self.alpha))
            self.w = np.where(a >= thr, self.beta, 1.0)
        else:
            self.w = np.ones(n)
        prr = np.maximum(self.p2, 1e-12)
        Kk = np.minimum(np.arange(1, self.kmax + 1)[:, None], sz[None, :])
        Ve = self._Veff()
        Vk = Ve[Kk, np.arange(n)[None, :]]              # (kmax, n)
        dep = np.zeros(n, int)
        order = []
        budget = self.budget
        Vd = np.zeros(n)                                # 当前方差
        np.copyto(Vd, prr)
        while budget > 0:
            # (k, r) 的边际：从 dep[r] 加深到 k，成本 = k - dep[r]
            cost = Kk - dep[None, :]
            valid = (cost > 0) & (cost <= budget) & (Kk <= sz[None, :])
            gain = base[None, :] * (Vd[None, :] - Vk) / (Vd[None, :] ** 2)
            sc = np.where(valid & (Vk < Vd[None, :]), gain / np.maximum(cost, 1), 0.0)
            if self.risk == "cvar":
                sc = sc * self.w[None, :]
            flat = int(np.argmax(sc))
            r, ki = flat % n, flat // n
            if sc[r, ki] <= 0.0:
                # 兜底：把剩余预算加给预测误差最大的区
                r = int(np.argmax(np.where(sz > dep, Vd, 0.0)))
                if sz[r] <= dep[r]:
                    break
                ki = int(min(sz[r], dep[r] + budget)) - 1
            k = int(Kk[ki, r])
            if dep[r] == 0:
                order.append(r)
            budget -= (k - dep[r])
            dep[r] = k
            Vd[r] = max(Ve[k, r], 1e-12)
            self.p2[r] = Vd[r]
        self.depth = dep
        self.age += 1.0
        if order:
            self.age[np.asarray(order, int)] = 0.0
        out = []
        for r in order:
            k = int(min(dep[r], sz[r]))
            arr = np.asarray(self.banks[k][0][r], int)[:k]
            if arr.size:
                out.append((r, arr))
        return out

    # ---- 解码
    def _noise(self, r):
        k = int(min(max(self.depth[r], 1), self.kmax, self.sizes[r]))
        return max(self.V[k, r] * self.scale, 1e-12)

    def decode(self, rd, mask):
        if not rd:
            self.mu = np.maximum(self.mu, 0.0)
            return self.mu.copy()
        if self.dec == "carry":
            for r, val in rd.items():
                self.mu[r] = val
            self.mu = np.maximum(self.mu, 0.0)
            return self.mu.copy()
        # cond / kf / hyb：用跨区相关把已读信息传播到未读区
        P = self._P()
        Pprev = P.copy()
        mu = self.mu.copy()
        for r, val in rd.items():
            v = self._noise(r)
            S = Pprev[r, r] + v
            Kc = Pprev[:, r] / S
            mu = mu + Kc * (val - mu[r])
            Pprev = Pprev - np.outer(Kc, Pprev[r, :])
        for r in rd:
            Pprev[r, r] = self._noise(r)
        if self.dec == "hyb":
            for r, val in rd.items():
                mu[r] = val
        self.mu = np.maximum(mu, 0.0)
        if self.dec == "kf":
            self.p2 = np.maximum(np.diag(Pprev), 1e-12)
        else:                       # cond / hyb：方差仍是"最近一次读数"
            for r, val in rd.items():
                self.p2[r] = self._noise(r)
        return self.mu.copy()

    def functional_unc(self):
        J = self.J if self.J is not None else self._JL()
        return float(np.trace(J @ self._P() @ J.T))


# --------------------------------------------------------------- 运行
def run_voi(recs, voi, nreg, collect=False, cstride=5):
    Rt_by, Rh_by, diag = {}, {}, ([] if collect else None)
    nread, nfr = 0, 0
    for j, Rt, Xm in recs:
        W = Rt.shape[1]
        voi.reset()
        Rh = np.empty((nreg, W), float)
        for t in range(W):
            nodes = voi.select(t)
            rd = {}
            for r, arr in nodes:
                k = len(arr)
                rd[r] = max(float(voi.A[k, r]) * float(Xm[arr, t].sum())
                            + float(voi.B[k, r]), 0.0)
            nread += sum(len(a) for _r, a in nodes)
            mask = np.zeros(nreg, bool)
            mask[list(rd.keys())] = True
            Rh[:, t] = voi.decode(rd, mask)
            if collect and t % cstride == 0:
                diag.append((t, Rt[:, t].astype(float), Rh[:, t].copy(), mask))
        Rt_by[j] = np.asarray(Rt, float)
        Rh_by[j] = Rh
        nfr += W
    out = R.score(Rt_by, Rh_by)
    out["sensel"] = nread / max(1, nfr)
    if collect:
        out["diag"] = diag
    return out


# --------------------------------------------------------------- 折级准备
def prep_fold(ds, g, kmax=K, order_kind="ols_cv", stride_cov=7, split=0.5):
    tr = [k for k in ds.folds if k != g]
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(tr))
    nah = int(round(split * len(tr)))
    ka = [tr[i] for i in perm[:max(1, nah)]]
    kb = [tr[i] for i in perm[max(1, nah):]] or ka
    tot_a = _tot(ds, ka)
    tot_b = _tot(ds, kb)
    tot = R.merge_tot([tot_a, tot_b])
    if order_kind == "mean":
        order = order_mean(tot, ds)
    elif order_kind == "ols":
        order = order_sse(tot, ds, kmax)
    elif order_kind == "ols_cv":
        order = order_cv(tot_a, tot_b, ds, kmax)
    else:
        raise KeyError(order_kind)
    A, B = ab_by_k(tot, order, ds, kmax)
    V = vtab_eval(tot_b, order, ds, A, B, kmax)
    C, ybar, S2, VM = share_stat(ds, tr, stride=stride_cov)
    q = drift_share(ds, tr)
    prior_m = np.array([tot["Sy"][r] / max(tot["N"], 1.0) for r in range(ds.nreg)])
    banks = {}
    for k in range(1, kmax + 1):
        sub = {r: np.asarray(order[r][:min(k, len(order[r]))], int)
               for r in range(ds.nreg)}
        banks[k] = (sub, A[k].copy(), B[k].copy())
    return {"tot": tot, "tot_a": tot_a, "tot_b": tot_b, "order": order,
            "A": A, "B": B, "V": V, "C": C, "ybar": ybar, "q": q,
            "S2": S2, "VM": VM,
            "prior_m": prior_m, "banks": banks, "nreg": ds.nreg,
            "sizes": [len(x) for x in ds.region_pos]}

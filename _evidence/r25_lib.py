"""R25 共享库：把「采样策略」与「解码器」彻底解耦，并给出归一化误差耦合的诊断端口。

与 R24 的差别（关键）
--------------------
R24 的 `Dyn`/`Static` 把"选点"和"未读区先验"焊在一起，导致 2x2 因子的『探索』
同时改了解码器（R24F 已证）。R25 拆成两个正交组件：

  policy.select(state) -> [(region, nodes)]
  decoder.decode(measured, mask, ctx) -> r_hat (nreg,)

所有解码器只用合法观测、观测掩码与历史信息；拟合只用训练折（含内层选 λ）。

归一化耦合恒等式（本轮 DISCOVERY 的核心）
    M = sum_r y_r,  E = sum_r r_hat_r - M,  e_r = r_hat_r - y_r,  s_r = y_r / M
    s_hat_r - s_r = (e_r - s_r * E) / (M + E)
单位质量归一化（sum_r y_r = 1，即 y 已是份额）时退化为
    s_hat_r - s_r = (e_r - y_r * E) / (1 + E)
分母条件：M > 0（真接触）且 M + E = sum_r r_hat_r > 0（预测总质量为正）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "p_b"))

import r24_lib as R          # noqa: E402

K = 18          # 每帧读点预算
M_REG = 9       # 每帧读 9 个区 x 2 点


# --------------------------------------------------------------- 数据访问
def getrec(ds):
    return R.get(ds)


def fold_train_needed(ds, g, m=M_REG):
    return {"tot": R.merge_tot([ds.stats[x] for x in ds.stats if x != g])}


def static_regions(prior, m=M_REG):
    return sorted(int(r) for r in np.argsort(-np.asarray(prior, float))[:m])


# --------------------------------------------------------------- 训练样本
def train_frames(ds, g, sub, n_per_rec=8, seed=0, max_frames=900):
    """从训练折采样帧，返回 Y(nreg,n) 与 C(nreg,n)。

    C[r] = 该区在 sub[r] 这些节点上的观测和（与部署时的读点完全一致）。
    """
    rng = np.random.default_rng(seed)
    keys = [k for k in sorted(ds.folds) if k != g]
    Ys, Cs = [], []
    get = getrec(ds)
    for k in keys:
        for _j, Rt, X in get(k):
            W = Rt.shape[1]
            if W == 0:
                continue
            take = min(n_per_rec, W)
            idx = rng.choice(W, take, replace=False)
            Xi = X[:, idx]
            Yi = Rt[:, idx]
            for c in range(take):
                x = Xi[:, c]
                Ys.append(Yi[:, c].astype(np.float64))
                Cs.append(np.array([float(x[np.asarray(sub[r], int)].sum()) if len(sub[r]) else 0.0
                                    for r in range(ds.nreg)]))
            if len(Ys) >= max_frames:
                return np.array(Ys).T, np.array(Cs).T
    return np.array(Ys).T, np.array(Cs).T


def random_masks(nreg, n, m=M_REG, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros((n, nreg), dtype=bool)
    for i in range(n):
        out[i, rng.choice(nreg, m, replace=False)] = True
    return out


# --------------------------------------------------------------- 解码器
class BaseDecoder:
    """只用合法观测 + 掩码 + 先验。子类实现 `_unread()`。"""

    name = "base"
    needs_fit = True

    def __init__(self, prior, sd=None, a=None, b=None):
        self.prior = np.asarray(prior, float)
        self.sd = np.zeros_like(self.prior) if sd is None else np.asarray(sd, float)
        self.a = a
        self.b = b
        self.nreg = self.prior.size

    def fit(self, Y, C, masks=None, za=None, **kw):
        return self

    def decode(self, rd, mask):
        out = self.prior.copy()
        for r, v in rd.items():
            out[r] = v
        return self.fill(out, rd, mask)

    def fill(self, out, rd, mask):
        return out

    def __repr__(self):
        return f"<{self.name}>"


class MeanPrior(BaseDecoder):
    name = "mean"


class InterceptPrior(BaseDecoder):
    name = "b2"


class ZeroPrior(BaseDecoder):
    name = "zero"

    def __init__(self, prior, sd=None, a=None, b=None):
        super().__init__(np.zeros_like(np.asarray(prior, float)), sd, a, b)


class N1Scale(BaseDecoder):
    """N1 校准器：未读区先验整体乘一个标量 gamma，gamma 在训练侧按**质量偏差**标定。

    直接对准恒等式里的 E：`E = Z_read + gamma*P - M`。闭式 L2 解 + L1 网格择优（内层）。
    """
    name = "n1"
    gamma = 1.0

    def fit(self, Y, C, masks=None, za=None, prior=None, **kw):
        if masks is None or za is None:
            return self
        M = Y.sum(axis=0)
        Zread = (za * masks.T).sum(axis=0)
        P = np.array([self.prior[~masks[i]].sum() for i in range(masks.shape[0])])
        num = float(np.sum((Zread - M) * P))
        den = float(np.sum(P * P))
        g2 = -num / den if den > 1e-12 else 1.0
        # L1 网格（训练侧），取使 |E| 均值最小者，约束在 L2 解附近
        grid = np.linspace(min(0.2, g2 - 0.5), max(2.5, g2 + 0.5), 61)
        best, bg = None, g2
        for gm in grid:
            E = Zread - M + gm * P
            v = float(np.mean(np.abs(E)))
            if best is None or v < best:
                best, bg = v, gm
        self.gamma = float(np.clip(bg, 0.0, 5.0))
        return self

    def decode(self, rd, mask):
        out = self.prior * self.gamma
        for r, v in rd.items():
            out[r] = v
        return out


class DualWeights(BaseDecoder):
    """质量—份额双目标：逐区非负权重 w_r，直接在**份额空间**用 L1 坐标下降拟合。

    只改"区与区之间的相对尺度"，不动全局尺度（M4a 本身尺度不变）。
    这是"同一批质量预测、换目标函数"的对照：若份额目标有独立收益，w != 1 应带来下降。
    """
    name = "dual"
    w = None

    def _loss(self, base, S, w):
        X = base * w[:, None]
        Z = np.maximum(X.sum(axis=0), 1e-12)[None, :]
        return float(np.abs(X / Z - S).mean())

    def fit(self, Y, C, masks=None, za=None, **kw):
        if masks is None or za is None:
            return self
        base = np.where(masks.T, za, self.prior[:, None])
        M = np.maximum(Y.sum(axis=0), 1e-12)
        S = Y / M[None, :]
        w = np.ones(self.nreg)
        cur = self._loss(base, S, w)
        grid = (0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.6, 2.5)
        for _ in range(3):
            for r in range(self.nreg):
                best = (cur, w[r])
                for g in grid:
                    w2 = w.copy(); w2[r] = g
                    v = self._loss(base, S, w2)
                    if v < best[0] - 1e-12:
                        best = (v, g)
                cur, w[r] = best
        self.w = w
        self.train_loss = cur
        return self

    def decode(self, rd, mask):
        out = self.prior.copy()
        for r, v in rd.items():
            out[r] = v
        return out * (self.w if self.w is not None else 1.0)


class MaskRidge(BaseDecoder):
    """掩码感知 Ridge：用**已观测区的质量**线性预测未观测区质量（共享一个映射）。

    设计 z = [已观测区的测得质量, 1]；输出每个区。λ 由内层留一折在训练侧选出。
    仅使用观测与掩码，符合因果边界。
    """

    name = "mridge"
    lam = 1.0
    W = None
    thr = 0.0

    def __init__(self, prior, sd=None, a=None, b=None, log=False):
        super().__init__(prior, sd, a, b)
        self.log = log
        if log:
            self.name = "mridge_log"

    # --- 内部：把一批 (Y, C, masks) 折成 (A, B) 增广正规方程
    def _accum(self, Y, za, masks, lam_diag=True):
        n = self.nreg
        A = np.zeros((n + 1, n + 1))
        B = np.zeros((n, n + 1))
        for i in range(masks.shape[0]):
            O = np.where(masks[i])[0]
            U = np.where(~masks[i])[0]
            if O.size == 0 or U.size == 0:
                continue
            z = za[O, i]
            if self.log:
                z = np.log1p(np.maximum(z, 0.0))
            A[np.ix_(O, O)] += np.outer(z, z)
            A[O, -1] += z
            A[-1, O] += z
            A[-1, -1] += 1.0
            y = Y[U, i]
            if self.log:
                y = np.log1p(np.maximum(y, 0.0))
            B[np.ix_(U, O)] += np.outer(y, z)
            B[U, -1] += y
        return A, B

    def _solve(self, A, B, lam):
        n = self.nreg
        Ad = A.copy()
        Ad[np.arange(n), np.arange(n)] += lam
        Ad[n, n] += 1e-8
        try:
            return np.linalg.solve(Ad, B.T).T
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(Ad, B.T, rcond=None)[0].T

    def fit(self, Y, C, masks=None, za=None, folds=None, **kw):
        if masks is None or za is None:
            return self
        lams = (0.01, 0.1, 1.0, 10.0, 100.0)
        if folds is None:
            folds = np.zeros(masks.shape[0], dtype=int)
        uf = sorted(set(folds.tolist()))
        if len(uf) < 2:
            A, B = self._accum(Y, za, masks)
            self.lam = 1.0
            self.W = self._solve(A, B, self.lam)
            return self
        # 内层留一折选 λ
        acc = {}
        for f in uf:
            msk = folds == f
            acc[f] = self._accum(Y[:, msk], za[:, msk], masks[msk])
        best = (np.inf, 1.0)
        for lam in lams:
            sse = 0.0
            for f in uf:
                Ah = sum(acc[q][0] for q in uf if q != f)
                Bh = sum(acc[q][1] for q in uf if q != f)
                W = self._solve(Ah, Bh, lam)
                Ah_f, Bh_f = acc[f]
                # SSE = tr(W^T A W) - 2 tr(W^T B) + const
                sse += float(np.sum((W @ Ah_f) * W) - 2.0 * np.sum(W * Bh_f))
            if sse < best[0]:
                best = (sse, lam)
        A, B = self._accum(Y, za, masks)
        self.lam = float(best[1])
        self.W = self._solve(A, B, self.lam)
        self.thr = self._pick_thr(Y, za, masks)
        return self

    def _pick_thr(self, Y, za, masks, grid=(0.0, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08)):
        """在**份额空间**的 L1 上选零膨胀阈值（训练侧），与质量空间的目标分离。"""
        if self.W is None:
            return 0.0
        M = np.maximum(Y.sum(axis=0), 1e-12)
        S = Y / M[None, :]
        best = (np.inf, 0.0)
        for th in grid:
            tot = 0.0
            for i in range(masks.shape[0]):
                O = np.where(masks[i])[0]; U = np.where(~masks[i])[0]
                if O.size == 0 or U.size == 0:
                    continue
                out = self.prior.copy()
                z = za[O, i]
                if self.log:
                    z = np.log1p(np.maximum(z, 0.0))
                full = np.zeros(self.nreg + 1); full[O] = z; full[self.nreg] = 1.0
                pred = self.W[U] @ full
                if self.log:
                    pred = np.expm1(np.maximum(pred, 0.0))
                pred = np.maximum(pred, 0.0)
                pred = np.where(pred < th, 0.0, pred)
                out[O] = za[O, i]
                out[U] = pred
                Z = out.sum()
                if Z <= 1e-12:
                    continue
                tot += float(np.abs(out / Z - S[:, i]).sum())
            if tot < best[0]:
                best = (tot, th)
        return float(best[1])

    def fill(self, out, rd, mask):
        if self.W is None:
            return out
        O = np.array(sorted(rd.keys()), dtype=int)
        U = np.where(~mask)[0]
        if O.size == 0 or U.size == 0:
            return out
        z = np.array([rd[r] for r in O], float)
        if self.log:
            z = np.log1p(np.maximum(z, 0.0))
        full = np.zeros(self.nreg + 1); full[O] = z; full[self.nreg] = 1.0
        pred = self.W[U] @ full
        if self.log:
            pred = np.expm1(np.maximum(pred, 0.0))
        pred = np.maximum(pred, 0.0)
        if self.thr > 0:
            pred = np.where(pred < self.thr, 0.0, pred)
        out[U] = pred
        return out


class ShareRidge(BaseDecoder):
    """直接份额解码（compositional）：不重建质量，直接给份额。

    结构（对应恒等式里的两项）：
      1) 覆盖率 alpha = sum_{r in O} y_r / M —— 由观测质量和 (log Zobs, 1) 线性拟合后截断到 (0,1)；
         它正是 `1 - E/M` 的可观测量，误差直接进入分母项。
      2) 未读区内部的成分 q_U = y_U / sum_U y —— 由观测区份额 p_O 的线性映射预测，截断后归一化。
      3) 合成 s = [alpha*p_O, (1-alpha)*q_U]，再换算回质量（尺度对 M4a 无影响）。
    """

    name = "sridge"
    Wq = None
    wa = None

    def _feat(self, Zobs, nobs, prior_tot):
        return np.array([np.log1p(max(Zobs, 0.0)), np.log1p(max(Zobs, 0.0)) / max(prior_tot, 1e-12), 1.0])

    def fit(self, Y, C, masks=None, za=None, folds=None, **kw):
        if masks is None or za is None:
            return self
        n = self.nreg
        prior_tot = float(self.prior.sum())
        A = np.zeros((n + 1, n + 1))
        Bq = np.zeros((n, n + 1))
        Fa, Ta = [], []
        for i in range(masks.shape[0]):
            O = np.where(masks[i])[0]
            U = np.where(~masks[i])[0]
            if O.size == 0 or U.size == 0:
                continue
            y = Y[:, i]
            zi = za[O, i]
            Z = float(zi.sum())
            if Z <= 1e-12:
                continue
            p = zi / Z
            A[np.ix_(O, O)] += np.outer(p, p)
            A[O, -1] += p
            A[-1, O] += p
            A[-1, -1] += 1.0
            sU = float(np.maximum(y[U], 0).sum())
            if sU > 1e-12:
                q = np.maximum(y[U], 0) / sU
                Bq[np.ix_(U, O)] += np.outer(q, p)
                Bq[U, -1] += q
            Fa.append(self._feat(Z, O.size, prior_tot))
            Ta.append(float(np.clip(y[O].sum() / max(y.sum(), 1e-12), 0.0, 1.0)))
        if not Fa:
            return self
        Fa = np.array(Fa)
        Ta = np.array(Ta)
        G = Fa.T @ Fa + 1e-6 * np.eye(Fa.shape[1])
        self.wa = np.linalg.solve(G, Fa.T @ Ta)
        Ad = A.copy()
        Ad[np.arange(n), np.arange(n)] += 1.0
        Ad[n, n] += 1e-8
        try:
            self.Wq = np.linalg.solve(Ad, Bq.T).T
        except np.linalg.LinAlgError:
            self.Wq = np.linalg.lstsq(Ad, Bq.T, rcond=None)[0].T
        return self

    def decode(self, rd, mask):
        out = self.prior.copy()
        for r, v in rd.items():
            out[r] = v
        if self.Wq is None:
            return out
        O = np.array(sorted(rd.keys()), dtype=int)
        U = np.where(~mask)[0]
        if O.size == 0:
            return out
        Z = float(sum(rd[r] for r in O))
        if Z <= 1e-12:
            return out
        p = np.array([rd[r] for r in O], float) / Z
        f = self._feat(Z, O.size, float(self.prior.sum()))
        a = float(np.clip(f @ self.wa, 0.02, 0.999))
        s = np.zeros(self.nreg)
        s[O] = a * p
        if U.size:
            full = np.zeros(self.nreg + 1); full[O] = p; full[self.nreg] = 1.0
            q = self.Wq[U] @ full
            q = np.maximum(q, 0.0)
            if q.sum() > 1e-12:
                s[U] = (1.0 - a) * q / q.sum()
            else:
                s[U] = (1.0 - a) / U.size
        scale = Z / max(a, 1e-9)
        return np.maximum(s * scale, 0.0)

    def shares(self, rd, mask):
        out = self.decode(rd, mask)
        s = out.sum()
        return out / s if s > 1e-12 else out


DECODERS = {
    "mean": MeanPrior,
    "b2": InterceptPrior,
    "zero": ZeroPrior,
    "n1": N1Scale,
    "dual": DualWeights,
    "mridge": MaskRidge,
    "mridge_log": lambda p, sd=None, a=None, b=None: MaskRidge(p, sd, a, b, log=True),
    "mridge_zip": lambda p, sd=None, a=None, b=None: MaskRidge(p, sd, a, b),
    "sridge": ShareRidge,
}


# --------------------------------------------------------------- 策略
class StaticPolicy:
    name = "static"

    def __init__(self, regions, sub):
        self.regions = list(regions)
        self.sub = sub

    def init(self, nreg, W):
        return {"held": np.zeros(nreg, bool), "age": np.zeros(nreg), "mu": None}

    def select(self, st, t):
        return [(r, self.sub[r]) for r in self.regions]


class UCBPolicy:
    name = "ucb"

    def __init__(self, sub, prior, sd, m=M_REG, beta=0.5):
        self.sub, self.prior, self.sd = sub, np.asarray(prior, float), np.asarray(sd, float)
        self.m, self.beta = m, beta

    def init(self, nreg, W):
        return {"held": np.zeros(nreg, bool), "mu": self.prior.copy(),
                "age": np.full(nreg, 1e6), "tot": np.nan}

    def select(self, st, t):
        idx = np.where(st["held"], st["mu"], self.prior + self.beta * self.sd)
        A = list(np.argsort(-idx)[: self.m])
        return [(int(r), self.sub[int(r)]) for r in A]

    def observe(self, st, rd):
        st["age"] += 1.0
        held = np.zeros(len(st["mu"]), bool)
        for r, v in rd.items():
            st["mu"][r] = v
            st["age"][r] = 0.0
            held[r] = True
        st["held"] = held
        st["mu"][~held] = self.prior[~held]
        st["tot"] = float(np.maximum(st["mu"], 0).sum())


class RandPolicy(UCBPolicy):
    name = "rand"

    def __init__(self, sub, prior, sd, m=M_REG, seed=7):
        super().__init__(sub, prior, sd, m)
        self.rng = np.random.default_rng(seed)

    def select(self, st, t):
        A = list(self.rng.choice(len(self.prior), self.m, replace=False))
        return [(int(r), self.sub[int(r)]) for r in A]


class RRPolicy(UCBPolicy):
    name = "rr"

    def __init__(self, sub, prior, sd, m=M_REG):
        super().__init__(sub, prior, sd, m)
        self.ptr = 0

    def select(self, st, t):
        n = len(self.prior)
        A = [(self.ptr + i) % n for i in range(self.m)]
        self.ptr += 1
        return [(int(r), self.sub[int(r)]) for r in A]


class AgeCapPolicy(UCBPolicy):
    name = "acap"

    def select(self, st, t):
        n = len(self.prior)
        idx = np.where(st["held"], st["mu"], self.prior + self.beta * self.sd)
        A = list(np.argsort(-idx)[: self.m])
        rest = [r for r in range(n) if r not in A]
        if rest:
            A[-1] = max(rest, key=lambda r: st["age"][r])
        return [(int(r), self.sub[int(r)]) for r in sorted(set(A))]


class NCATSPolicy(UCBPolicy):
    """NCATS：按**预期耦合风险**分配读点。

    由恒等式 `|s_hat_r - s_r| ≈ |e_r - s_r E|/(M+E)`，风险正比于
        risk_r = sigma_r + s_r * sum_{u unread} sigma_u
    两项分别是"自身误差项"和"份额加权的总误差项"。再乘年龄因子 `sqrt(1+age/TAU)`
    避免自锁（该年龄因子借用自 R24 的 sigma 模式，非本轮原创）。

    mode:
      ncats        完整式（含份额项）
      ncats_noshare 去掉份额项（= 纯粹的年龄加权 sigma 排序，作为隔离对照）
      ucb          退化为 UCB（对照）
    """

    name = "ncats"

    def __init__(self, sub, prior, sd, m=M_REG, beta=0.5, mode="ncats", tau=60.0):
        super().__init__(sub, prior, sd, m, beta)
        self.mode = mode
        self.tau = tau

    def select(self, st, t):
        n = len(self.prior)
        if self.mode == "ucb":
            idx = np.where(st["held"], st["mu"], self.prior + self.beta * self.sd)
        else:
            mu = np.maximum(st.get("rhat", st["mu"]), 0.0)
            Mhat = max(float(mu.sum()), 1e-9)
            s = mu / Mhat
            U = ~st["held"]
            tot_sd = float(self.sd[U].sum()) if U.any() else float(self.sd.sum())
            share_term = s * tot_sd if self.mode == "ncats" else 0.0
            risk = (self.sd + share_term) / Mhat
            idx = risk * np.sqrt(1.0 + st["age"] / self.tau)
        A = list(np.argsort(-idx)[: self.m])
        return [(int(r), self.sub[int(r)]) for r in A]


# --------------------------------------------------------------- 运行器
def run_cfg(recs, pol, dec, nreg, a2, b2, shares_only=False):
    """跑一折：policy 选点 -> 测得 -> decoder 解码 -> 拼 Rh。"""
    Rt_by, Rh_by = {}, {}
    nread = 0
    nfr = 0
    for j, Rt, X in recs:
        W = Rt.shape[1]
        st = pol.init(nreg, W)
        st["rhat"] = dec.prior.copy()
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
            rhat = dec.decode(rd, mask)
            Rh[:, t] = rhat
            st["rhat"] = rhat
            if hasattr(pol, "observe"):
                pol.observe(st, rd)
        Rt_by[j] = np.asarray(Rt, float)
        Rh_by[j] = Rh
        nfr += W
    out = R.score(Rt_by, Rh_by)
    out["mean_nodes_per_frame"] = nread / max(1, nfr)
    return out

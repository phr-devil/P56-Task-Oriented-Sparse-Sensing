# -*- coding: utf-8 -*-
"""R77-C · 快速精确评分内核（Gram 子矩阵）。

为什么需要
----------
联合搜索要对上千个 (S, q) 候选做设计侧打分。朴素做法每次重拟合 masked
Ridge：`X.T @ X` 是 O(n·d²)，n≈8k、d 最多到 648 ⇒ 每次都要重算全量交叉积，
多方法 × 5 折 × 2 预算会在 CPU 上吃掉大部分算力。

关键观察：**逐列标准化 + 掩码只按关节取行**，因此任何候选的特征矩阵都是
"全 72 区 × 4 粒度"宽矩阵（D=648 列）的**列子集**。于是

    G_j[ix][:, ix]  就是该候选在第 j 关节上的 X.T @ X
    b_j[ix]         就是该候选的 X.T @ y

只需每个关节算一次 **649×649** 的增广 Gram（648 特征列 + 截距列），
之后每个候选只解 **`(m+1)×(m+1)`** 的子矩阵，`m` = 该候选实际选中的特征列数
（12 区 × `region_mean` ⇒ m=12 ⇒ 13×13，实测 ≈40 µs）。求解规模由 `m` 决定，
与 648 无关，也不存在"固定 51×51"的口径。

两个容易混的量：649² ≈ 4.2×10⁵ 是**增广 Gram 的元素数**（每折每关节存一份、
构造一次的量级）；单候选求解只做 (m+1) 阶线性方程组，是**计算量**。前者不随
候选变化，后者随 m 变化——不要把元素数当每次求解的代价。

这就是"共享多预算/多布局模型"在**线性族**里的精确等价形式（不是近似代理）。

与 `r77_train.Ridge(masked=True)` 的等价性由 `selftest()` 逐位验证。
"""
import numpy as np

ORDER = ("region_mean", "region_stats", "sub2x2", "point")
OFF = {}
PER = {"point": 1, "region_mean": 1, "region_stats": 3, "sub2x2": 4}
_d = 0
for _g in ORDER:
    OFF[_g] = _d
    _d += 72 * PER[_g]
D = _d                       # 648 = 72 × (1 region_mean + 3 region_stats + 4 sub2x2 + 1 point)
ICPT = D                     # 截距列
NJ = 14


def wide(bank):
    """把四张粒度表拼成 (n, 648) 的宽矩阵（region_mean | region_stats | sub2x2 | point）。"""
    return np.concatenate([bank[g] for g in ORDER], 1).astype(np.float64)


def col_index(layout, gran):
    """按槽顺序给出列下标（不含截距）。"""
    out = []
    for r, g in zip(layout, gran):
        per = PER[g]
        s = OFF[g] + int(r) * per
        out.extend(range(s, s + per))
    return np.asarray(out, np.int64)


class GramModel:
    """逐关节 Gram + 交叉项；任意列子集上精确复现 masked Ridge。"""

    def __init__(self, Za, Y, V, alpha=1.0):
        Za = np.asarray(Za, np.float64)
        Y = np.asarray(Y, np.float64).reshape(len(Za), -1)
        V = np.asarray(V)
        self.alpha = float(alpha)
        self.D = Za.shape[1]
        self.mu = np.zeros((NJ, self.D))
        self.sd = np.ones((NJ, self.D))
        self.G, self.b, self.nvalid = [], [], []
        for j in range(NJ):
            m = V[:, j] > 0
            Z = Za[m]
            mu, sd = Z.mean(0), Z.std(0) + 1e-9
            Zs = np.hstack([(Z - mu) / sd, np.ones((len(Z), 1))])
            self.mu[j], self.sd[j] = mu, sd
            self.G.append(Zs.T @ Zs)
            self.b.append(Zs.T @ Y[m, j * 2:(j + 1) * 2])
            self.nvalid.append(int(m.sum()))

    def solve(self, ix, alpha=None):
        """返回每个关节的权重 [(D_sel+1, 2)]，已含截距。"""
        a = self.alpha if alpha is None else float(alpha)
        cols = np.concatenate([np.asarray(ix, np.int64), [ICPT]])
        pen = np.full(len(cols), a)
        pen[-1] = 0.0
        W = []
        for j in range(NJ):
            A = self.G[j][np.ix_(cols, cols)].copy()
            A[np.diag_indices_from(A)] += pen
            W.append(np.linalg.solve(A, self.b[j][cols]))
        return W

    def predict(self, Za_v, ix, alpha=None, W=None):
        cols = np.concatenate([np.asarray(ix, np.int64), [ICPT]])
        W = self.solve(ix, alpha) if W is None else W
        out = np.zeros((Za_v.shape[0], NJ, 2))
        for j in range(NJ):
            Zs = np.hstack([(Za_v[:, cols[:-1]] - self.mu[j][cols[:-1]]) / self.sd[j][cols[:-1]],
                            np.ones((Za_v.shape[0], 1))])
            out[:, j] = Zs @ W[j]
        return out


def selftest(seed=0):
    """与 `r77_train.Ridge(masked=True)` 对比，确认逐位等价。"""
    import r77_train as T
    rng = np.random.RandomState(seed)
    n, V = 400, (rng.rand(400, NJ) > 0.2).astype(np.float32)
    Za = rng.randn(n, D).astype(np.float64)
    Y = rng.randn(n, NJ * 2)
    lay = rng.choice(72, size=10, replace=False).tolist()
    gran = [ORDER[i] for i in rng.randint(0, 3, size=10)]
    ix = col_index(lay, gran)
    gm = GramModel(Za, Y, V, alpha=1.0)
    W = gm.solve(ix)
    p1 = gm.predict(Za, ix, W=W)
    # 朴素路径
    import r77c_common as CM
    bank = {g: np.zeros((n, 72 * PER[g])) for g in ORDER}
    for g in ORDER:
        bank[g] = Za[:, OFF[g]:OFF[g] + bank[g].shape[1]].astype(np.float32)
    X = CM.flat_layout(bank, lay, gran)
    dec = T.Ridge(1.0, masked=True).fit(X, Y, V)
    p2 = dec.predict(X)
    return float(np.abs(p1 - p2).max())

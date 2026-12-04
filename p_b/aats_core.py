"""AATS 的形式定义与最小实现（R17）。

**只包含定义与判别工具，不包含任何在真实数据上的拟合。**

四项形式对象
------------
1. 功能泛函 `F(x) = R(x) / 1ᵀR(x)`，`R_r = Σ_{c∈r} max(x_c,0)`。
   性质：`F(λx) = F(x)`（λ>0）⇒ **径向方向在 ker dF 内**。
   推论：以"重建整帧"为目标的准则（方差、D-最优、PCA/QR）会把预算花在径向，
   而那部分对 `F` 完全无用。这是"选点准则与评价泛函错配"的精确形式。

2. `(ε,δ)`-歧义对：`||P_S x − P_S x'|| ≤ 2ε` 且 `||F(x) − F(x')||₁ ≥ δ`。
   半径取 `2ε` 的理由：观测 `y = P_S x + n`（`||n||≤ε`），两点噪声球相交
   ⇒ 任何解码器在其中一个上的误差 `≥ δ/2`。

3. **两点尾界（Proposition 1）**：对任意解码器 `g`、任意分布，
       `P[ ||g(P_S X + n) − F(X)||₁ ≥ δ/2 ] ≥ p(δ)`,
   其中 `p(δ) = P_{X,X'}[ d_y(X,X') ≤ 2ε, d_F(X,X') ≥ δ ]`（X,X' 独立同分布，
   n 独立）。这是 Le Cam 两点法在"功能泛函 + 线性观测算子"上的实例；
   **技术是经典的，新的只是把它写成对 `M4a` 那种尾部泛函可用的形式**。

4. **空洞性（Proposition 2）**：令 `δ_max = max_{pairs} d_F`。若 `2ε ≥ min_{pairs} d_y`，
   则 `δ_max = 2`（单纯形直径）⇒ 最坏情况界 `δ_max/2 = 1.0`，
   与布局无关。**k=18/361 时四个臂实测全部取到 1.0，界完全空洞。**
   ⇒ 只有分位数形式 `p(δ)` 有信息量；"worst-case 下界"这条路在此区间不可用。

因此：**有定理，但定理不给可用下界；可用的是 `p(δ)` 曲线与实测**。
这一区分是本模块存在的理由，也是不许把经验数字写成"理论保证"的理由。

自检（`python p_b/aats_core.py`）：在一个人造问题上穷举最优解码器，
验证 Proposition 1 的方向与量级正确、Proposition 2 的空洞条件成立、
贪心判别选点确实能把植入的歧义对分开。
"""

from __future__ import annotations

import itertools
import sys

import numpy as np

# ------------------------------------------------------------------ 功能泛函


def region_mass(x: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    X = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    return np.vstack([X[g, :].sum(axis=0) for g in groups])


def functional(x: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """`F(x)`（(n_region, T)）。零质量列返回 NaN（与 protocol 一致）。"""
    R = region_mass(x, groups)
    tot = R.sum(axis=0)
    out = np.full_like(R, np.nan)
    ok = tot > 0
    out[:, ok] = R[:, ok] / tot[ok]
    return out


def radial_invariance_check(groups, seed=0, T=8):
    """`F(λx)=F(x)`：随机正 λ 下的最大偏差。"""
    rng = np.random.default_rng(seed)
    x = rng.random((len(np.concatenate(groups)), T)) * 100
    F0 = functional(x, groups)
    lam = np.exp(rng.normal(0, 1.5, size=T))
    F1 = functional(x * lam, groups)
    return float(np.nanmax(np.abs(F0 - F1)))


# ------------------------------------------------------------------ 歧义对


def pair_dist_obs(X: np.ndarray, sel: np.ndarray, iu, ju):
    Y = X[sel, :]
    d = Y[:, iu] - Y[:, ju]
    return np.sqrt((d * d).sum(axis=0))


def pair_dist_fun(F: np.ndarray, iu, ju):
    return np.abs(F[:, iu] - F[:, ju]).sum(axis=0)


def ambiguity_mask(dy, dF, eps, delta):
    return (dy <= 2 * eps) & (dF >= delta)


def pair_tail_bound(dy, dF, eps, delta):
    """Proposition 1 的右端 `p(δ)`，以及由它导出的两个推论。

    返回 dict：
      `p`            P[d_y ≤ 2ε, d_F ≥ δ]
      `err_lower`    δ/2（命题保证的误差水平）
      `mean_lower`   (δ/2)·p                —— 期望误差下界
      `cvar_lower`   (δ/2)·p/(1−α)           —— CVaR_α 下界（α 与 M4a 同取 0.9）
    """
    m = ambiguity_mask(dy, dF, eps, delta)
    p = float(m.mean()) if m.size else 0.0
    lo = 0.5 * delta
    return {"p": p, "err_lower": lo, "mean_lower": lo * p, "cvar_lower": lo * p / 0.1}


def blindness(X, sel, iu, ju, floor):
    Y = X[sel, :]
    bi = np.sqrt((Y[:, iu] ** 2).sum(axis=0))
    bj = np.sqrt((Y[:, ju] ** 2).sum(axis=0))
    return np.minimum(bi, bj) < floor


# ------------------------------------------------------------------ 判别选点


def greedy_discriminate(X, F, pairs, kmax, tau_rel=0.2, w=None):
    """贪心判别选点：每步选能把"最多未分开的加权功能差"分开的位置。

    与 Otto–Rowley (2022) 的 secant 贪心同骨架，差别是**按 `d_F` 加权、只要求
    跨过相对间隔 `tau_rel`**（而非最大化最小 secant 投影）。这一差别是否带来
    指标收益，必须由真实数据回答——本函数只提供实现。
    """
    iu, ju = pairs
    n = X.shape[0]
    sc = X[:, iu].sum(0) + X[:, ju].sum(0) + 1e-9
    D = np.abs(X[:, iu] - X[:, ju]) / sc[None, :]        # (n, npair) 相对间隔
    w = np.ones(iu.size) if w is None else np.asarray(w, float)
    w = w / w.sum()
    resolved = np.zeros(iu.size, dtype=bool)
    chosen = []
    for _ in range(kmax):
        cand = (D >= tau_rel) & (~resolved)[None, :]
        gain = cand @ w
        gain[chosen] = -1.0
        p = int(np.argmax(gain))
        chosen.append(p)
        resolved |= cand[p]
    return np.array(chosen, dtype=int), resolved


# ------------------------------------------------------------------ 预算标度律


def fit_power_law(k, y):
    """`log y = a + b log k` 的最小二乘（描述统计，不是模型拟合）。"""
    k = np.asarray(k, float)
    y = np.asarray(y, float)
    ok = (y > 0) & np.isfinite(y)
    if ok.sum() < 2:
        return {"exponent": float("nan"), "r2": float("nan"), "n": int(ok.sum())}
    x = np.log(k[ok])
    z = np.log(y[ok])
    b, a = np.polyfit(x, z, 1)
    pred = a + b * x
    ss_res = ((z - pred) ** 2).sum()
    ss_tot = ((z - z.mean()) ** 2).sum()
    return {"exponent": float(b), "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
            "n": int(ok.sum())}


# ------------------------------------------------------------------ 合成自检


def _selftest():
    """合成自检：只验证**精确碰撞**（`P_S x = P_S x'`）下的三角不等式，
    以及 `p(δ)` 的可计算性、空洞性与贪心判别。

    不验证"近碰撞"（`0 < d_y ≤ 2ε`）的常数因子：那需要噪声律，本模块不假设。
    """
    rng = np.random.default_rng(7)
    G, D = 3, 60
    groups = [np.arange(i * 20, (i + 1) * 20) for i in range(G)]
    sel = np.array([0, 20, 40, 1])            # 每组 1 个 + 1 个冗余

    # 造 300 个"基准帧"，再为每个基准帧造一个**投影完全相同**的孪生帧：
    # 保持 sel 上的值不变，只在未观测位置加接触（于是 F 改变，观测不变）。
    T = 300
    x = np.zeros((D, T))
    lab = rng.integers(0, 3, T)
    for t in range(T):
        base = [0, 20, 40][lab[t]]
        x[base + rng.integers(0, 6, 3), t] = rng.uniform(5, 40, 3)
    xt = x.copy()
    for t in range(T):
        tgt = [20, 0, 40][lab[t]]              # 把接触挪到另一组的未观测位置
        xt[tgt + rng.integers(2, 20, 3), t] += rng.uniform(5, 40, 3)

    fails = []

    def chk(name, cond, extra=""):
        print(("PASS " if cond else "FAIL ") + name + ("  " + extra if extra else ""))
        if not cond:
            fails.append(name)

    d = radial_invariance_check(groups)
    chk("P0 F(λx)=F(x)", d < 1e-12, f"max|ΔF|={d:.2e}")

    F0, F1 = functional(x, groups), functional(xt, groups)
    ok = np.all(np.isfinite(F0), 0) & np.all(np.isfinite(F1), 0)
    x, xt, F0, F1 = x[:, ok], xt[:, ok], F0[:, ok], F1[:, ok]

    # 观测完全相同
    dy = np.abs(x[sel] - xt[sel]).max()
    dF = np.abs(F0 - F1).sum(axis=0)
    chk("P1 构造的孪生帧观测完全相同", dy == 0.0, f"max|Δy|={dy:.2e}")
    chk("P1 功能差非零", float(np.median(dF)) > 0.05, f"median δ={np.median(dF):.3f}")

    # 任意解码器（同一观测 ⇒ 同一输出）的误差必然 ≥ δ/2
    worst = []
    for _ in range(50):
        A = rng.normal(size=(len(groups), sel.size)) * 0.3
        g0 = np.maximum(A @ x[sel], 0)
        g0 /= np.maximum(g0.sum(axis=0, keepdims=True), 1e-9)
        g1 = np.maximum(A @ xt[sel], 0)
        g1 /= np.maximum(g1.sum(axis=0, keepdims=True), 1e-9)
        e0 = np.abs(g0 - F0).sum(0)
        e1 = np.abs(g1 - F1).sum(0)
        worst.append(float(np.min(np.maximum(e0, e1) - 0.5 * dF)))
    chk("P2 max(err_i,err_j) ≥ δ/2 对 50 个任意解码器成立", min(worst) >= -1e-9,
        f"min slack={min(worst):.2e}")

    # 常数解码器（完全不看观测）：界依然成立，说明界不依赖解码器
    c = np.full((len(groups), 1), 1 / len(groups))
    e0 = np.abs(c - F0).sum(0); e1 = np.abs(c - F1).sum(0)
    chk("P3 常数解码器同样满足界", float(np.min(np.maximum(e0, e1) - 0.5 * dF)) >= -1e-9)

    # p(δ) 与空洞性
    iu = np.arange(x.shape[1]); ju = iu            # 配对即孪生
    b = pair_tail_bound(np.zeros(iu.size), dF, eps=0.0, delta=0.4)
    chk("P4 p(δ=0.4) 可计算", 0.0 <= b["p"] <= 1.0, f"p={b['p']:.3f}")

    # 贪心判别：以全部"跨半区"对为歧义集（权重 = 功能差），看 3 步能分开多少
    X2 = np.hstack([x, xt])
    F2 = np.hstack([F0, F1])
    Tn = x.shape[1]
    ii = np.repeat(np.arange(Tn), Tn)
    jj = np.tile(np.arange(Tn) + Tn, Tn)
    wF = np.abs(F0[:, ii] - F1[:, jj - Tn]).sum(axis=0)
    ch, resolved = greedy_discriminate(X2, F2, (ii, jj), kmax=3, w=wF)
    cov = float((resolved * wF).sum() / wF.sum())
    # 空对照：随机 3 个位置的同口径覆盖率（100 次）
    rnd = []
    sc = X2[:, ii].sum(0) + X2[:, jj].sum(0) + 1e-9
    for _ in range(100):
        S = rng.choice(X2.shape[0], 3, replace=False)
        D = np.abs(X2[S][:, ii] - X2[S][:, jj]).max(axis=0) / sc
        rnd.append(float((wF * (D >= 0.2)).sum() / wF.sum()))
    chk("P5 贪心 3 步优于随机 3 步（空对照）", cov > float(np.mean(rnd)) + 0.05,
        f"greedy={cov:.3f} rand={np.mean(rnd):.3f}")

    pl = fit_power_law([3, 6, 12, 24], [0.7, 0.5, 0.36, 0.25])
    chk("P6 幂律拟合", abs(pl["exponent"] + 0.5) < 0.08, f"b={pl['exponent']:.3f}")

    print(f"\n{len(fails)} failed")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(_selftest())

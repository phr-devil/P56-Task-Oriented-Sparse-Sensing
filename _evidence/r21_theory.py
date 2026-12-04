"""R21 / 理论机制：延迟关系能否由自相关 + 误差传播直接推出？

R20 的经验式是 `m(tau) - m(0) = (1 - rho_y(tau)) * Dinf`。本轮把它拆成
**一个恒等式 + 一个可证伪假设**，并改用线性延迟（不是循环平移）。

## 为什么必须换成线性延迟

R20 用 `np.roll`（循环平移）。D1 的 462 条记录长度从 181 到 2561 帧不等（中位 662），
于是"平移 250 帧"对 703 帧的记录是 35% 的记录长度、对 300 帧的记录是 83%——
**同一个 lag 在不同记录上不是同一件事**，且循环自相关在 lag→N/2 时被强制为负，
制造出与物理延迟无关的假回升（R21 首跑就在 lag=250 处看到 kappa^2 从 0.277 回升到 0.316）。

改为：**每条记录取公共评估窗** `W = [0, N - dmax)`，在该窗内
`y(t)` 与 `x(t+d)` 配对。所有 lag 共用同一批帧 ⇒ 指标逐点可比；
`rho` 也用窗内线性自相关，与延迟定义完全一致。代价是丢掉每条记录末尾 dmax 帧。

## 恒等式（代数，不是规律）

给定 lag `tau`，用该窗内的输入 `x_sel(t+tau)` 对 `y(t)` 做最小二乘，
最优可达 L2 风险为

    err2(tau) = tr(YY) - tr(B(tau)' G(tau)^-1 B(tau)),
    B(tau) = sum_t x_sel(t+tau) y(t)',  G(tau) = sum_t x_sel(t+tau) x_sel(t+tau)'.

定义"可恢复比例的保有量"
    kappa^2(tau) := (tr(YY) - err2(tau)) / (tr(YY) - err2(0)).
这一步只是代数。

## 假设（可证伪）

    kappa(tau) ~= rho_cross(tau)，
其中 rho_cross 是某个**可以独立测量**的自相关：候选 rho_y（目标）、rho_x（输入）、
sqrt(rho_x rho_y)（共同因子）、rho_F（总力度）。若某个候选成立，延迟律就是
"平稳过程自相关 + 线性误差传播"的推论，Dinf 只是量纲。

推论（用于判别）：**L2 风险对相关是二次的**，故 L1 风险形如
`m = sqrt(m_inf^2 - rho^2 (m_inf^2 - m_0^2))`，而 R20 的线性 `(1-rho)` 只是一阶近似
（`1-rho^2 = (1-rho)(1+rho)`）。两者在 rho 接近 1 和 0 处相合，中间段分开——
这正是"12 个点线性拟合已经 R^2=0.98 但函数式错了"的判别点。

## 预声明判据

- T1 逐点留一：在未参与拟合的延迟点上外推，比较 5 个模型 |误差| 中位数。
- T2 零参数：用两端点定死，中间点一个参数都不拟合。若仍能预测，说明形状不是凑的。
- T3 长记录子集（N>=600，dmax=300 帧≈6 s）：检验 rho 是否振荡（周期性接触），
  以及律在尾部是否仍成立。

只读；不写 56-data；不改生产代码。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "p_b"))

import exp_core as EC          # noqa: E402
import protocol as P           # noqa: E402
import r19_a0 as A0            # noqa: E402

NREG = 18
K = P.K_BUDGET
HZ = 50.0
S0_RUN = ROOT / "_runs" / "PB_S0_20261123"
ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0)
MIN_WIN = 60


# ------------------------------------------------------------------ 单趟统计
def build_stats(act, region_pos, ns, na, lags, dmax, min_n=None):
    """公共评估窗 [0, N-dmax) 内的线性延迟统计。"""
    nl = len(lags)
    YY_s = np.zeros((ns, NREG, NREG)); Sy_s = np.zeros((ns, NREG)); N_s = np.zeros(ns)
    XY = np.zeros((ns, nl, EC.DIM, NREG))
    GX = np.zeros((ns, nl, EC.DIM))                       # 逐 lag 的输入二阶矩对角
    Rt_ok = np.zeros((ns, na, NREG)); N_ok = np.zeros((ns, na))
    CS_s = np.zeros((ns, na, NREG))          # 份额和（份额空间的"零信息最优预测"）
    rec_mean = np.zeros((ns, na, EC.DIM))
    rx = np.zeros((ns, nl, 2)); ry = np.zeros((ns, nl, 2)); rf = np.zeros((ns, nl, 2))
    # 方差加权（合并）相关：k^2 是方差加权的量，通道等权平均会系统性低估它
    rxp = np.zeros((ns, nl, 3)); ryp = np.zeros((ns, nl, 3))
    for s in range(ns):
        for j, xa, _ in EC.iter_subject(s, act):
            n = xa.shape[1]
            if (min_n is not None and n < min_n) or n - dmax < MIN_WIN:
                continue
            W = n - dmax
            Rfull = P.region_mass(xa, region_pos)
            Rt = Rfull[:, :W]
            X = xa.astype(np.float64)
            YY_s[s] += Rt @ Rt.T; Sy_s[s] += Rt.sum(axis=1); N_s[s] += W
            rec_mean[s, j] = np.maximum(xa, 0.0).mean(axis=1)
            tot = Rt.sum(axis=0); ok = tot > 0
            Rt_ok[s, j] = Rt[:, ok].sum(axis=1); N_ok[s, j] = float(ok.sum())
            CS_s[s, j] = (Rt / np.maximum(tot, 1e-30)[None, :]).sum(axis=1)
            X0 = X[:, :W]

            def _rowcorr(A, B):
                Ac = A - A.mean(axis=1, keepdims=True)
                Bc = B - B.mean(axis=1, keepdims=True)
                sa = np.sqrt((Ac * Ac).sum(axis=1)); sb = np.sqrt((Bc * Bc).sum(axis=1))
                m = (sa > 1e-12) & (sb > 1e-12)
                if not m.any():
                    return 0.0, 0.0
                return float(((Ac[m] * Bc[m]).sum(axis=1) / (sa[m] * sb[m])).sum()), float(m.sum())

            for li, d in enumerate(lags):
                Xd = X[:, d:d + W]
                Rd = Rfull[:, d:d + W]
                XY[s, li] += Xd @ Rt.T
                GX[s, li] += (Xd * Xd).sum(axis=1)
                v, c = _rowcorr(X0, Xd)
                rx[s, li] += [v, c]
                v, c = _rowcorr(Rt, Rd)
                ry[s, li] += [v, c]

                def _pool(A, B, acc, si, li):
                    Ac = A - A.mean(axis=1, keepdims=True)
                    Bc = B - B.mean(axis=1, keepdims=True)
                    acc[si, li] += [(Ac * Bc).sum(), (Ac * Ac).sum(), (Bc * Bc).sum()]
                _pool(X0, Xd, rxp, s, li)
                _pool(Rt, Rd, ryp, s, li)
                F0 = X0.sum(axis=0); Fd = Xd.sum(axis=0)
                if F0.std() > 1e-12 and Fd.std() > 1e-12:
                    rf[s, li] += [float(np.corrcoef(F0, Fd)[0, 1]), 1.0]
    return {"YY_s": YY_s, "Sy_s": Sy_s, "N_s": N_s, "XY": XY, "GX": GX,
            "Rt_ok": Rt_ok, "N_ok": N_ok, "CS_s": CS_s, "rec_mean": rec_mean,
            "rho_x": (rx[..., 0] / np.maximum(rx[..., 1], 1.0)),
            "rho_y": (ry[..., 0] / np.maximum(ry[..., 1], 1.0)),
            "rho_F": (rf[..., 0] / np.maximum(rf[..., 1], 1.0)),
            "rho_x_p": (rxp[..., 0] / np.maximum(np.sqrt(rxp[..., 1] * rxp[..., 2]), 1e-30)),
            "rho_y_p": (ryp[..., 0] / np.maximum(np.sqrt(ryp[..., 1] * ryp[..., 2]), 1e-30))}


def metrics(Rt_by_act, Rh_by_act):
    loss_by_act, ab, sq, per_act = {}, [], [], {}
    for j in sorted(Rt_by_act):
        cs_t, cs_h, ok = A0._cs(Rt_by_act[j], Rh_by_act[j])
        if cs_t.shape[1] == 0:
            continue
        D = cs_h - cs_t
        loss_by_act[j] = np.abs(D)
        ab.append(np.abs(D).ravel()); sq.append((D * D).ravel())
        per_act[j] = float(np.abs(D).mean())
    if not loss_by_act:
        return {"M4a": float("nan"), "M2": float("nan"), "MS": float("nan"), "per_act": {}}
    ae = P.cvar_region_activity(loss_by_act)
    return {"M4a": float(ae["primary"]),
            "M2": float(np.concatenate(ab).mean()),
            "MS": float(np.concatenate(sq).mean()), "per_act": per_act}


# ------------------------------------------------------------------ 模型族
def _r2(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    ss = float(((y - y.mean()) ** 2).sum())
    return float(1.0 - ((y - p) ** 2).sum() / ss) if ss > 0 else float("nan")


def m_linear(m0, c):
    return lambda p: m0 + (1.0 - c) * p["D"]


def fit_linear(m0, c, m):
    x = 1.0 - c; y = m - m0
    return {"D": float((x @ y) / max(x @ x, 1e-30))}


def m_quad(m0, c):
    def f(p):
        g = p["m_inf"]
        return g - (g - m0) * c ** 2
    return f


def fit_quad(m0, c, m):
    z = c ** 2; a = 1.0 - z
    return {"m_inf": float((a @ (m - m0 * z)) / max(a @ a, 1e-30))}


def m_sqrt(m0, c):
    def f(p):
        g = p["m_inf"]
        return np.sqrt(np.maximum(g * g - c ** 2 * (g * g - m0 * m0), 0.0))
    return f


def fit_sqrt(m0, c, m):
    grid = np.linspace(m0 * 1.0001, max(m0 * 1.7, float(m.max()) * 1.15), 500)
    best, bg = np.inf, grid[0]
    for g in grid:
        pr = np.sqrt(np.maximum(g * g - c ** 2 * (g * g - m0 * m0), 0.0))
        e = float(np.mean((pr - m) ** 2))
        if e < best:
            best, bg = e, g
    return {"m_inf": float(bg)}


def m_exp(m0, tau):
    # 注意参数顺序必须与 m_linear/m_quad/m_sqrt 一致 (m0, c)，否则会把 m0 当 tau 传进去
    def f(p):
        return p["m_inf"] - (p["m_inf"] - m0) * np.exp(-tau / p["T0"])
    return f


def fit_exp(m0, c, m):
    tau = _TAU[0]
    gm = np.linspace(m0 * 1.0001, max(m0 * 1.7, float(m.max()) * 1.15), 160)
    gt = np.concatenate([np.linspace(1, 40, 40), np.linspace(45, 400, 72)])
    best, bg, bt = np.inf, gm[0], gt[0]
    for g in gm:
        for t in gt:
            pr = g - (g - m0) * np.exp(-tau / t)
            e = float(np.mean((pr - m) ** 2))
            if e < best:
                best, bg, bt = e, g, t
    return {"m_inf": float(bg), "T0": float(bt)}


_TAU = [np.array([0.0])]

SPECS = [
    ("A_linear_1-rho_y", "rho_y", fit_linear, m_linear),
    ("F_linear_1-gp", "gp", fit_linear, m_linear),
    ("B_quad_rho_y2", "rho_y", fit_quad, m_quad),
    ("C_sqrt_rho_y2", "rho_y", fit_sqrt, m_sqrt),
    ("D_sqrt_g2", "g", fit_sqrt, m_sqrt),
    ("E_exp_tau", "tau", fit_exp, m_exp),
]


def fit_all(lags, cv, m):
    """cv: dict 含 rho_y / g / tau。返回 5 个模型的拟合 + 逐点留一。"""
    tau = np.asarray(lags, float)
    _TAU[0] = tau
    m = np.asarray(m, float); m0 = float(m[0])
    out = {}
    for name, cov, ff, pf in SPECS:
        c = tau if cov == "tau" else np.asarray(cv[cov], float)
        predf = pf(m0, c)
        p = ff(m0, c, m)
        pr = predf(p)
        rec = {"params": p, "r2": _r2(m, pr),
               "max_rel_resid": float(np.max(np.abs(pr - m) / np.maximum(m, 1e-12)))}
        errs = []
        for i in range(len(m)):
            keep = np.array([k != i for k in range(len(m))])
            if cov == "tau":
                _TAU[0] = tau[keep]
                p2 = ff(m0, tau[keep], m[keep])
                pr2 = float(p2["m_inf"] - (p2["m_inf"] - m0) * np.exp(-tau[i] / p2["T0"]))
                _TAU[0] = tau
            else:
                c2 = c[keep]
                p2 = ff(m0, c2, m[keep])
                pr2 = float(pf(m0, c)(p2)[i]) if i > 0 else m0
            errs.append(abs(pr2 - m[i]))
        rec["loo_mae"] = float(np.mean(errs)); rec["loo_max"] = float(np.max(errs))
        rec["loo_err"] = [float(e) for e in errs]
        out[name] = rec

    # 零参数：两端点定死
    iL = len(m) - 1
    for name, cov in (("Z1_linear_1-rho", "rho_y"), ("Z2_quad_rho2", "rho_y"),
                      ("Z3_sqrt_rho2", "rho_y"), ("Z4_sqrt_g2", "g"),
                      ("Z5_linear_1-gp", "gp")):
        cc = np.asarray(cv[cov], float)
        c0, cl, mi = cc[0], cc[iL], float(m[iL])
        if name.startswith("Z1"):
            pred = m0 + (1.0 - cc) * (mi - m0) / max(1.0 - cl, 1e-12)
        elif name.startswith("Z2"):
            pred = mi - (mi - m0) * (cc ** 2 - cl ** 2) / max(1.0 - cl ** 2, 1e-12)
        else:
            den = max(c0 ** 2 - cl ** 2, 1e-12)
            pred = np.sqrt(np.maximum(mi ** 2 - (mi ** 2 - m0 ** 2) * (cc ** 2 - cl ** 2) / den, 0.0))
        e = np.abs(pred[1:iL] - m[1:iL])
        out[name] = {"params": {"m_inf_fixed": mi}, "r2": _r2(m, pred),
                     "interior_mae": float(e.mean()) if e.size else float("nan"),
                     "interior_max": float(e.max()) if e.size else float("nan")}
    return out


# ------------------------------------------------------------------ 一次完整 pass
def run_pass(tag, act, region_pos, ns, na, lags, dmax, min_n=None, do_b4=True):
    t0 = time.time()
    ST = build_stats(act, region_pos, ns, na, lags, dmax, min_n=min_n)
    nlag = len(lags)
    print(f"  [{tag}] stats {int(ST['N_s'].sum())} frames {time.time()-t0:.0f}s", flush=True)
    G = EC.build_grams(); Gv, Nv = G["G_S0"], G["N_S0"]
    saved = json.loads((S0_RUN / "folds.json").read_text(encoding="utf-8"))

    per_subj, kap = [], []
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        tr = np.array(train)
        Aug = Gv[tr].sum(axis=0)
        chunks = EC.chunks_of(train, 5)
        nfr = [int(Nv[c].sum()) for c in chunks]
        ssel = np.asarray(saved[s_star]["layouts"]["region1"], dtype=int)
        alpha3, _, _ = EC.select_hyper(Aug, np.array([Gv[c].sum(axis=0) for c in chunks]),
                                       ssel, nfr, ALPHAS, mode="alpha", penalize_intercept=True)
        Wb = EC.fit_from_gram(Aug, ssel, alpha3, penalize_intercept=True)
        row = {"subject": s_star, "alpha": float(alpha3)}
        Rt_by_act, X_by_act = {}, {}
        for j, xa, _ in EC.iter_subject(s_star, act):
            n = xa.shape[1]
            if (min_n is not None and n < min_n) or n - dmax < MIN_WIN:
                continue
            W = n - dmax
            Rt_by_act[j] = P.region_mass(xa, region_pos)[:, :W]
            X_by_act[j] = xa.astype(np.float64)

        # ---- 恒等式：本受试者的 in-sample 最优可达 L2 风险（逐 lag 用该 lag 自己的 G）
        YY_t = sum(R @ R.T for R in Rt_by_act.values())
        Sy_t = sum(R.sum(axis=1) for R in Rt_by_act.values())
        N_t = float(sum(R.shape[1] for R in Rt_by_act.values()))
        tr_YY = float(np.trace(YY_t))
        # 无穷远基线 = 只含截距（去均值）的误差；不减去它会把"均值可解释的部分"
        # 误算成"延迟后仍可恢复"，使 kappa2 在 rho->0 处停在 0.43 而不是 0
        e_inf = float(tr_YY - (Sy_t @ Sy_t) / max(N_t, 1.0))
        e2 = []
        for li, d in enumerate(lags):
            Gs = np.zeros((K + 1, K + 1)); Bs = np.zeros((K + 1, NREG))
            for j in Rt_by_act:
                W = Rt_by_act[j].shape[1]
                Xs = X_by_act[j][:, d:d + W][ssel, :]
                Z = np.vstack([Xs, np.ones((1, W))])
                Gs += Z @ Z.T
                Bs += Z @ Rt_by_act[j].T
            try:
                Lc = np.linalg.cholesky(Gs + 1e-9 * np.eye(K + 1))
            except np.linalg.LinAlgError:
                Lc = np.linalg.cholesky(Gs + 1e-3 * np.eye(K + 1))
            Zb = np.linalg.solve(Lc, Bs)
            e2.append(float(tr_YY - (Zb * Zb).sum()))
        kp = [(e_inf - e) / max(e_inf - e2[0], 1e-30) for e in e2]
        row["kappa2"] = [float(v) for v in kp]
        row["err2_L2"] = [float(v) for v in e2]
        row["tr_YY"] = tr_YY
        row["e_inf_centered"] = e_inf

        # 同窗常数基线（B0 总体均值 / B1 按活动均值）；窗口与延迟点一致才可比
        num = ST["Rt_ok"][tr].sum(axis=0); den = ST["N_ok"][tr].sum(axis=0)
        m_act = num / np.maximum(den, 1.0)[:, None]
        m_pop = num.sum(axis=0) / max(float(den.sum()), 1.0)
        _b0 = metrics(Rt_by_act, {j: np.repeat(m_pop[:, None],
                                                Rt_by_act[j].shape[1], 1)
                                   for j in Rt_by_act})
        _b1 = metrics(Rt_by_act, {j: np.repeat(m_act[j][:, None],
                                                Rt_by_act[j].shape[1], 1)
                                   for j in Rt_by_act})
        cnum = ST["CS_s"][tr].sum(axis=0); cden = ST["N_ok"][tr].sum(axis=0)
        m_sh = cnum / np.maximum(cden, 1.0)[:, None]
        _b1s = metrics(Rt_by_act, {j: np.repeat(m_sh[j][:, None],
                                                Rt_by_act[j].shape[1], 1)
                                   for j in Rt_by_act})
        for _tag, _d in (("B0", _b0), ("B1", _b1), ("B1s", _b1s)):
            row[_tag] = _d["M4a"]
            for _k in ("M2", "MS"):
                row[f"{_tag}|{_k}"] = _d[_k]
        kap.append(kp)

        for li, d in enumerate(lags):
            Rh = {j: P.region_mass(EC.predict(Wb, ssel,
                                              X_by_act[j][:, d:d + Rt_by_act[j].shape[1]]),
                                   region_pos) for j in Rt_by_act}
            mm = metrics(Rt_by_act, Rh)
            for key in ("M4a", "M2", "MS"):
                row[f"B3|{key}|{li}"] = mm[key]
            if li in (0, nlag - 1):
                for j, v in mm["per_act"].items():
                    row[f"B3|act|{j}|{li}"] = v
        if do_b4:
            idx4 = np.append(ssel, EC.DIM)
            Gd4 = Aug[np.ix_(idx4, idx4)]
            for li in range(nlag):
                XYc = ST["XY"][tr, li].sum(axis=0)
                B = np.zeros((K + 1, NREG)); B[:K] = XYc[ssel, :]
                B[K] = ST["Sy_s"][tr].sum(axis=0)
                Gc = Gd4.copy(); dg = np.arange(Gc.shape[0]); Gc[dg, dg] += alpha3
                try:
                    W4 = np.linalg.solve(Gc, B)
                except np.linalg.LinAlgError:
                    Gc[dg, dg] += 1e-9; W4 = np.linalg.solve(Gc, B)
                Rh = {}
                for j in Rt_by_act:
                    W_ = Rt_by_act[j].shape[1]
                    Xs = X_by_act[j][:, lags[li]:lags[li] + W_][ssel, :]
                    Rh[j] = np.maximum(W4[:K].T @ Xs + W4[K][:, None], 0.0)
                mm = metrics(Rt_by_act, Rh)
                for key in ("M4a", "M2", "MS"):
                    row[f"B4|{key}|{li}"] = mm[key]
        per_subj.append(row)
        kk = f"B3|M4a|{nlag-1}"
        print(f"  [{tag}] fold {s_star:2d} L0={row['B3|M4a|0']:.4f} "
              f"Lmax={row[kk]:.4f} k2_end={kp[-1]:.3f} a={alpha3:g} {time.time()-t0:.0f}s",
              flush=True)

    agg = {}
    decs = ("B3", "B4") if do_b4 else ("B3",)
    for dec in decs:
        for key in ("M4a", "M2", "MS"):
            agg[f"{dec}|{key}"] = [float(np.mean([r[f"{dec}|{key}|{li}"] for r in per_subj]))
                                   for li in range(nlag)]
    for key in ("B0", "B1", "B1s", "B0|M2", "B1|M2", "B1s|M2", "B0|MS", "B1|MS", "B1s|MS"):
        agg[key] = [float(np.mean([r[key] for r in per_subj]))] * nlag
    rho = {"rho_x": [float(np.mean(ST["rho_x"][:, li])) for li in range(nlag)],
           "rho_y": [float(np.mean(ST["rho_y"][:, li])) for li in range(nlag)],
           "rho_F": [float(np.mean(ST["rho_F"][:, li])) for li in range(nlag)],
           "rho_x_p": [float(np.mean(ST["rho_x_p"][:, li])) for li in range(nlag)],
           "rho_y_p": [float(np.mean(ST["rho_y_p"][:, li])) for li in range(nlag)]}
    rho["g"] = [float(np.sqrt(max(a, 0.0) * max(b, 0.0)))
                for a, b in zip(rho["rho_x"], rho["rho_y"])]
    # 理论量：两通道族合并相关的几何平均（方差加权）
    rho["gp"] = [float(np.sqrt(max(a, 0.0) * max(b, 0.0)))
                 for a, b in zip(rho["rho_x_p"], rho["rho_y_p"])]
    kappa2 = [float(np.mean([k[li] for k in kap])) for li in range(nlag)]
    # 样本外版本：kappa2_cv = (MS_B1 - MS(tau)) / (MS_B1 - MS(0))
    ms0 = agg["B3|MS"][0]; msb1 = agg["B1s|MS"][0]
    kappa2_cv = [float((msb1 - m) / max(msb1 - ms0, 1e-30)) for m in agg["B3|MS"]]
    m20 = agg["B3|M2"][0]; m2b1 = agg["B1s|M2"][0]
    kappa2_cvL1 = [float((m2b1 - m) / max(m2b1 - m20, 1e-30)) for m in agg["B3|M2"]]
    err2 = [float(np.mean([r["err2_L2"][li] for r in per_subj])) for li in range(nlag)]
    tr_YY = [float(np.mean([r["tr_YY"] for r in per_subj]))]

    fits = {}
    for dec in decs:
        for key in ("M4a", "M2", "MS"):
            tg = f"{dec}|{key}"
            fits[tg] = fit_all(lags, rho, np.asarray(agg[tg], float))
            fits[tg]["values"] = agg[tg]
    fits["kappa2"] = fit_all(lags, rho, np.asarray(kappa2, float))
    fits["kappa2"]["values"] = kappa2
    fits["kappa2_cv"] = fit_all(lags, rho, np.asarray(kappa2_cv, float))
    fits["kappa2_cv"]["values"] = kappa2_cv
    fits["kappa2_cvL1"] = fit_all(lags, rho, np.asarray(kappa2_cvL1, float))
    fits["kappa2_cvL1"]["values"] = kappa2_cvL1

    act_ids = sorted({int(k.split("|")[2]) for r in per_subj
                      for k in r if k.startswith("B3|act|")})
    act_tab = {}
    for j in act_ids:
        a0 = [v for v in (r.get(f"B3|act|{j}|0") for r in per_subj) if v is not None]
        a1 = [v for v in (r.get(f"B3|act|{j}|{nlag-1}") for r in per_subj) if v is not None]
        if not a0 or not a1:
            continue
        act_tab[j] = {"m_start": float(np.mean(a0)), "m_end": float(np.mean(a1)),
                      "delta": float(np.mean(a1)) - float(np.mean(a0)),
                      "n_subjects": [len(a0), len(a1)]}

    return {"tag": tag, "lags": lags, "dmax": dmax, "min_n": min_n,
            "frames": int(ST["N_s"].sum()), "n_folds": len(per_subj),
            "rho": rho, "metrics": agg, "kappa2": kappa2, "kappa2_cv": kappa2_cv,
            "kappa2_cvL1": kappa2_cvL1,
            "err2_L2": err2,
            "tr_YY": tr_YY[0], "fits": fits, "per_activity_ends": act_tab,
            "per_subject": per_subj, "elapsed_s": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "R21A_THEORY.json"))
    a = ap.parse_args()
    t0 = time.time()
    act, region_pos, ns, na = EC.load_geom()

    # 布局锚定（与 R20/S0 一致才允许解释）
    G = EC.build_grams(); Gv, Nv = G["G_S0"], G["N_S0"]
    saved = json.loads((S0_RUN / "folds.json").read_text(encoding="utf-8"))
    ok = 0
    means = np.zeros((ns, na, EC.DIM))
    for s in range(ns):
        for j, xa, _ in EC.iter_subject(s, act):
            means[s, j] = np.maximum(xa, 0.0).mean(axis=1)
    for s in range(ns):
        h = means[[t for t in range(ns) if t != s]].mean(axis=(0, 1)); h = h / float(h.mean())
        Lr = P.layout_region1(h, region_pos)
        ok += int(set(Lr.tolist()) == set(saved[s]["layouts"]["region1"]))
    print(f"[anchor] layout {ok}/{ns}", flush=True)
    if ok != ns:
        return 3

    LAG_A = [0, 1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 90, 120]
    PA = run_pass("A_all", act, region_pos, ns, na, LAG_A, dmax=120, do_b4=True)

    LAG_B = [0, 5, 12, 25, 50, 100, 150, 200, 250, 300]
    PB = run_pass("B_long", act, region_pos, ns, na, LAG_B, dmax=300, min_n=600, do_b4=False)

    out = {
        "label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
        "authorization": "G21-1/G21-2 + 本地 CPU 拟合与科学分析（作者 R21 指令）",
        "anchor": {"layout": f"{ok}/{ns}"},
        "config": {"hz": HZ, "delay": "LINEAR（非循环）：公共评估窗 [0,N-dmax)，y(t) vs x(t+d)",
                   "pass_A": {"lags": LAG_A, "dmax": 120, "note": "全部记录"},
                   "pass_B": {"lags": LAG_B, "dmax": 300, "min_n": 600,
                              "note": "仅长记录，检验周期性/尾部"},
                   "decoders": ["B3_ridge_recon", "B4_ridge_direct"],
                   "alpha_rule": "逐折在窗内以 5 折内层选 alpha，全 lag 固定"},
        "pass_A": PA, "pass_B": PB,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

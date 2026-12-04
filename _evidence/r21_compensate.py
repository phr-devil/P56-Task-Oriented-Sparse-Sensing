"""R21 / 算法路线 2：延迟风险的**因果**预测与轻量补偿。

## 要回答的问题

R21A 已经证明：延迟 τ 处的误差由 `rho(tau)` 预测得很好，`m(tau)` 的律是
`m0 + (1-gp)*Dinf`。但那条律是**总体期望**，对单帧决策没用。真正的问题是：

  (Q1) 在**看到真值之前**，能否从当前可得的触觉信号判断"这一帧的恢复风险高"？
  (Q2) 若可预测，一个**不改模型族**的轻量补偿能否降低尾部误差（M4a）？
  (Q3) 补偿的收益是否只是"低通平滑"的别名？即**风险模型是否比固定平滑多给东西**？

## 因果性约束（本脚本的全部意义所在）

决策时刻 t 的可用信息严格限制为 `x_sel(<= t_obs)`，其中 `t_obs = tau + t`
是最新一帧输入。也就是说：**目标 y(t) 尚未产生，预测器不许碰它**。
所有特征只由 `x_sel(tau:t_obs]` 与已经发出的预测 `yhat(<=t)` 构成。
违反这一条的实验（例如用 y(t) 的邻域做插值）在线上不存在，本脚本一律不做。

## 特征（每个都可线上算）

  F      观测到的总力（= 未观测 sensel 质量的代理：整手受载时两者同向）
  |dF|   w 帧内的力变化率（瞬态加载 -> 未观测部分突变）
  ratio  F 与本记录**因果**运行均值之比（相对负载水平）
  nrm    ‖x_sel‖
  pT     预测总质量
  pmax   预测份额的最大值（集中度）
  isimp  逆 Simpson 有效区数（分散度）
  jit    ‖yhat(t) - yhat(t-w)‖（预测抖动）

## 机制预测（可证伪）

若误差的主要来源是"未被选中的 343 个 sensel 的质量"这一纯新息，
则风险的**第一驱动**应当是 `F`（总力）而非任何形态学特征；
且 `jit` 应当只在延迟大时有用（抖动由延迟引入）。
若 `jit` 才是第一驱动，则误差主因是"预测器在延迟下失稳"，机制解释要改写。

## 补偿族（全部因果、全部零额外模型）

  C1 固定低通     yhat_c = (1-b)*yhat + b*smooth_w(yhat)      <- 强基线
  C2 风险门控     b_t = bmax * clip(rhat/q90_train, 0, 1)
  C3 硬门          b_t = bmax if rhat > q90_train else 0
  C4 神谕上限     逐帧在 b 网格上取使该帧误差最小的 b（用真值，仅作天花板）

判据：C2 必须**同时**优于 C0（不补偿）与**最优 C1**，否则"预测-补偿"没有独立内容，
应如实记为"补偿收益 = 平滑收益"。这是本脚本预声明的失败判据。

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
S0_RUN = ROOT / "_runs" / "PB_S0_20261123"
ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0)
MIN_WIN = 60
W_SMOOTH = 5           # 平滑/差分窗（100 ms @50Hz）
BETAS = (0.1, 0.2, 0.3, 0.5)
BMAX = 0.5
LAGS = (0, 5, 12, 25)  # 0 / 100 / 240 / 500 ms；0 为对照
DMAX = max(LAGS)
FEAT_NAMES = ("F", "absdF", "ratio", "nrm", "pT", "pmax", "isimp", "jit")


# ------------------------------------------------------------------ 工具
def _shift(a, w, axis=-1):
    """把数组沿给定轴后移 w 帧（因果：前 w 帧复制首帧）。"""
    out = np.empty_like(a)
    sl = [slice(None)] * a.ndim
    sl[axis] = slice(0, w)
    sl2 = [slice(None)] * a.ndim
    sl2[axis] = slice(0, 1)
    out[tuple(sl)] = np.repeat(a[tuple(sl2)], w, axis=axis)
    sl[axis] = slice(w, None)
    sl2[axis] = slice(0, -w)
    out[tuple(sl)] = a[tuple(sl2)]
    return out


def _causal_ratio(F):
    """F 与本记录因果运行均值之比。"""
    c = np.cumsum(F)
    k = np.arange(1, F.size + 1)
    m = c / k
    return F / np.maximum(m, 1e-12)


def feats(Xs, yhat, w=W_SMOOTH):
    """Xs: (K, W) 决策时刻可见的输入窗；yhat: (NREG, W) 已发出的预测。"""
    K, W = Xs.shape
    F = Xs.sum(axis=0)
    nrm = np.sqrt((Xs * Xs).sum(axis=0))
    Fp = _shift(F, w)
    dF = F - Fp
    ratio = _causal_ratio(F)
    pT = yhat.sum(axis=0)
    sh = yhat / np.maximum(pT, 1e-12)[None, :]
    pmax = sh.max(axis=0)
    isimp = 1.0 / np.maximum((sh * sh).sum(axis=0), 1e-12)
    jit = np.sqrt(((_shift(yhat, w) - yhat) ** 2).sum(axis=0))
    return np.vstack([F, np.abs(dF), ratio, nrm, pT, pmax, isimp, jit])


def smooth_w(yhat, w=W_SMOOTH):
    """因果滑动平均（含当前帧）。"""
    c = np.cumsum(yhat, axis=1)
    cs = np.concatenate([np.zeros((yhat.shape[0], 1)), c], axis=1)
    idx = np.arange(yhat.shape[1])
    lo = np.maximum(idx - w + 1, 0)
    return (cs[:, idx + 1] - cs[:, lo]) / (idx + 1 - lo)[None, :]


def _rank(a):
    o = np.argsort(a, kind="stable")
    r = np.empty(a.size)
    r[o] = np.arange(a.size, dtype=float)
    # 平均并列
    s = a[o]
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    if a.size < 10:
        return float("nan")
    ra, rb = _rank(a), _rank(b)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 1e-12 else float("nan")


def auc_top(a, e, frac=0.10):
    """风险分数 a 对"真实误差落在前 frac 分位"的 AUC。"""
    if a.size < 100:
        return float("nan")
    thr = np.quantile(e, 1.0 - frac)
    y = (e >= thr).astype(float)
    if y.sum() < 5:
        return float("nan")
    r = _rank(a)
    n1 = y.sum(); n0 = y.size - n1
    return float((r[y > 0].sum() - n1 * (n1 - 1) / 2.0) / (n1 * n0))


def ridge_fit(X, y, lam=1e-2):
    mu = X.mean(axis=0); sd = X.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (X - mu) / sd
    Z = np.hstack([Z, np.ones((Z.shape[0], 1))])
    A = Z.T @ Z
    A[np.arange(A.shape[0]), np.arange(A.shape[0])] += lam * Z.shape[0] / 1000.0
    b = Z.T @ y
    w = np.linalg.solve(A, b)
    return {"mu": mu, "sd": sd, "w": w}


def ridge_pred(m, X):
    Z = (X - m["mu"]) / m["sd"]
    Z = np.hstack([Z, np.ones((Z.shape[0], 1))])
    return Z @ m["w"], m["w"][:-1]


def shares_of(Rh):
    t = Rh.sum(axis=0)
    out = np.zeros_like(Rh)
    m = t > 0
    if m.any():
        out[:, m] = Rh[:, m] / t[m]
    return out


# ------------------------------------------------------------------ 逐折
def acc_train(act, region_pos, subs, sel, lags):
    """训练侧的逐 lag 增广 Gram / B（公共评估窗 = n - DMAX，全 lag 共用）。"""
    K = len(sel)
    G = {t: np.zeros((K + 1, K + 1)) for t in lags}
    B = {t: np.zeros((K + 1, NREG)) for t in lags}
    num = np.zeros((NREG, 1)); den = 0.0
    for s in subs:
        for j, xa, _ in EC.iter_subject(s, act):
            n = xa.shape[1]
            if n - DMAX < MIN_WIN:
                continue
            W = n - DMAX
            Rt = P.region_mass(xa, region_pos)[:, :W]
            num += Rt.sum(axis=1)[:, None]; den += W
            rows = xa[sel]
            for t in lags:
                Xs = rows[:, t:t + W]
                Z = np.vstack([Xs, np.ones((1, W))])
                G[t] += Z @ Z.T
                B[t] += Z @ Rt.T
    sh = (num / max(den, 1.0)).ravel()
    return G, B, sh / max(sh.sum(), 1e-12)


def pick_alpha(act, region_pos, chunks, sel, lags):
    """内层 leave-one-chunk-out 选 alpha（逐 lag 独立）。"""
    K = len(sel)
    Gc = {t: [np.zeros((K + 1, K + 1)) for _ in chunks] for t in lags}
    Bc = {t: [np.zeros((K + 1, NREG)) for _ in chunks] for t in lags}
    yy = np.zeros(len(chunks))
    for ci, ch in enumerate(chunks):
        for s in ch:
            for j, xa, _ in EC.iter_subject(s, act):
                n = xa.shape[1]
                if n - DMAX < MIN_WIN:
                    continue
                W = n - DMAX
                Rt = P.region_mass(xa, region_pos)[:, :W]
                yy[ci] += float((Rt * Rt).sum())
                rows = xa[sel]
                for t in lags:
                    Xs = rows[:, t:t + W]
                    Z = np.vstack([Xs, np.ones((1, W))])
                    Gc[t][ci] += Z @ Z.T
                    Bc[t][ci] += Z @ Rt.T
    out = {}
    for t in lags:
        best, ba = np.inf, ALPHAS[0]
        for a in ALPHAS:
            sse = 0.0
            for ci in range(len(chunks)):
                Gtr = sum(Gc[t][k] for k in range(len(chunks)) if k != ci)
                Btr = sum(Bc[t][k] for k in range(len(chunks)) if k != ci)
                G = Gtr.copy(); d = np.arange(G.shape[0]); G[d, d] += a
                try:
                    Wm = np.linalg.solve(G, Btr)
                except np.linalg.LinAlgError:
                    continue
                sse += float((Wm * (Gc[t][ci] @ Wm)).sum()
                             - 2.0 * (Wm * Bc[t][ci]).sum() + yy[ci])
            if sse < best:
                best, ba = sse, a
        out[t] = float(ba)
    return out


def held_out(act, region_pos, s, sel, lags, Wmap):
    """在留出受试者上产出逐帧 (Rt, yhat_tau, feats)。"""
    res = []
    for j, xa, _ in EC.iter_subject(s, act):
        n = xa.shape[1]
        if n - DMAX < MIN_WIN:
            continue
        W = n - DMAX
        Rt = P.region_mass(xa, region_pos)[:, :W]
        rows = xa[sel]
        rec = {"act": j, "Rt": Rt}
        for t in lags:
            Xs = rows[:, t:t + W]
            yh = np.maximum(Wmap[t][:len(sel)].T @ Xs + Wmap[t][len(sel)][:, None], 0.0)
            rec[f"yh{t}"] = yh
            rec[f"ft{t}"] = feats(Xs, yh)
        res.append(rec)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "R21D_COMPENSATE.json"))
    a = ap.parse_args()
    t0 = time.time()
    act, region_pos, ns, na = EC.load_geom()
    saved = json.loads((S0_RUN / "folds.json").read_text(encoding="utf-8"))
    lags = list(LAGS)

    # 锚定（与 S0 一致才允许解释）
    means = np.zeros((ns, na, EC.DIM))
    for s in range(ns):
        for j, xa, _ in EC.iter_subject(s, act):
            means[s, j] = np.maximum(xa, 0.0).mean(axis=1)
    ok = 0
    for s in range(ns):
        h = means[[t for t in range(ns) if t != s]].mean(axis=(0, 1)); h = h / float(h.mean())
        ok += int(set(P.layout_region1(h, region_pos).tolist())
                  == set(saved[s]["layouts"]["region1"]))
    print(f"[anchor] layout {ok}/{ns}", flush=True)
    if ok != ns:
        return 3

    folds = []
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        sel = np.asarray(saved[s_star]["layouts"]["region1"], dtype=int)
        G, B, sh_b1s = acc_train(act, region_pos, train, sel, lags)
        al = pick_alpha(act, region_pos, EC.chunks_of(train, 5), sel, lags)
        Wmap = {}
        for t in lags:
            Gt = G[t].copy(); d = np.arange(Gt.shape[0]); Gt[d, d] += al[t]
            try:
                Wmap[t] = np.linalg.solve(Gt, B[t])
            except np.linalg.LinAlgError:
                Gt[d, d] += 1e-9; Wmap[t] = np.linalg.solve(Gt, B[t])
        recs = held_out(act, region_pos, s_star, sel, lags, Wmap)

        # ---- 基线 B1s（常数份额，与 lag 无关）
        _g, _h = {}, {}
        for r in recs:
            _g.setdefault(r["act"], []).append(r["Rt"])
            _h.setdefault(r["act"], []).append(
                np.repeat(sh_b1s[:, None], r["Rt"].shape[1], 1))
        m_b1s = A0.m4a_of({k: np.concatenate(v, axis=1) for k, v in _g.items()},
                          {k: np.concatenate(v, axis=1) for k, v in _h.items()})["M4a"]

        out_lag = {}
        for t in lags:
            et, eh, ft = [], [], []
            for r in recs:
                cs_t, cs_h, okm = A0._cs(r["Rt"], r[f"yh{t}"])
                if cs_t.shape[1] == 0:
                    continue
                D = np.abs(cs_h - cs_t)
                et.append((r["act"], D))
                eh.append(D.mean(axis=0))
                ft.append(r[f"ft{t}"][:, okm])
            if not et:
                continue
            E = np.concatenate(eh)                 # 逐帧真误差（风险目标）
            Fm = np.concatenate(ft, axis=1).T      # (N, 8)
            out_lag[t] = {"E": E, "F": Fm, "recs": recs}
        folds.append({"subject": s_star, "alpha": al, "b1s": m_b1s, "lag": out_lag})
        print(f"  fold {s_star:2d} alpha={ {k: v for k, v in al.items()} } "
              f"B1s={m_b1s:.4f} {time.time()-t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ 聚合
    report = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
              "authorization": "G21-1/G21-2 + 本地 CPU 拟合与科学分析（作者 R21 指令）",
              "causal_constraint": "决策时刻仅见 x_sel(<=tau+t)，目标 y(t) 未产生",
              "config": {"lags_frames": lags, "hz": 50.0,
                         "delay_ms": [int(round(t * 20)) for t in lags],
                         "w_smooth": W_SMOOTH, "betas": list(BETAS), "bmax": BMAX,
                         "features": list(FEAT_NAMES), "alphas": list(ALPHAS)}}
    report["b1s_m4a"] = float(np.mean([f["b1s"] for f in folds]))

    per_lag = {}
    # 池化（跨折）标准化的风险模型：先在训练折上拟合，再在留出折上预测
    for t in lags:
        # ---- 逐折：用其他折作为训练池拟合风险模型
        rows = []
        for fi, f in enumerate(folds):
            if t not in f["lag"]:
                continue
            rows.append(f["lag"][t])
        if len(rows) < 4:
            continue
        r2_all, auc_all, sp_all, imp = [], [], [], []
        m4 = {k: [] for k in ("C0", "C1b" + str(BETAS[0]))}
        m4 = {"C0": [], "C1_0.1": [], "C1_0.2": [], "C1_0.3": [], "C1_0.5": [],
              "C2": [], "C3": [], "C4": []}
        for fi in range(len(rows)):
            trX = np.vstack([rows[k]["F"] for k in range(len(rows)) if k != fi])
            trE = np.concatenate([rows[k]["E"] for k in range(len(rows)) if k != fi])
            sub = np.random.default_rng(7).choice(trE.size, size=min(200000, trE.size),
                                                  replace=False)
            mdl = ridge_fit(trX[sub], trE[sub])
            Xh = rows[fi]["F"]; Eh = rows[fi]["E"]
            rh, coef = ridge_pred(mdl, Xh)
            q90 = float(np.quantile(rh, 0.90))
            r2_all.append(float(1.0 - ((Eh - rh) ** 2).sum()
                                / max(((Eh - Eh.mean()) ** 2).sum(), 1e-30)))
            auc_all.append(auc_top(rh, Eh))
            sp_all.append(spearman(rh, Eh))
            for k, nm in enumerate(FEAT_NAMES):
                imp.append(spearman(Xh[:, k], Eh))

            # ---- 补偿：在留出折的记录上逐帧施加
            frac = np.clip(rh / max(q90, 1e-12), 0.0, 1.0)
            gate = (rh > q90).astype(float)
            variants = {"C0": np.zeros(Eh.size)}
            for b in BETAS:
                variants[f"C1_{b}"] = np.full(Eh.size, b)
            variants["C2"] = BMAX * frac
            variants["C3"] = BMAX * gate
            for nm, bt in variants.items():
                if nm == "C4":
                    continue
                loss = _eval_variant(rows[fi]["recs"], t, bt, None)
                m4[nm].append(loss["M4a"])
            # 神谕：逐帧在 b 网格上取最优（用真值，仅天花板）
            loss4 = _eval_variant(rows[fi]["recs"], t, None, BETAS + (0.0,))
            m4["C4"].append(loss4["M4a"])
        per_lag[t] = {
            "risk_model": {"r2": float(np.mean(r2_all)),
                           "auc_top10": float(np.mean(auc_all)),
                           "spearman": float(np.mean(sp_all)),
                           "n_folds": len(r2_all)},
            "feat_spearman": {nm: float(np.mean([imp[i * len(FEAT_NAMES) + k]
                                                 for i in range(len(r2_all))]))
                              for k, nm in enumerate(FEAT_NAMES)},
            "m4a": {k: float(np.mean(v)) for k, v in m4.items()},
            "m4a_std": {k: float(np.std(v)) for k, v in m4.items()},
        }
        print(f"  [lag {t}] risk R2={per_lag[t]['risk_model']['r2']:.3f} "
              f"AUC={per_lag[t]['risk_model']['auc_top10']:.3f} "
              f"M4a C0={per_lag[t]['m4a']['C0']:.4f} "
              f"C2={per_lag[t]['m4a']['C2']:.4f} C4={per_lag[t]['m4a']['C4']:.4f}",
              flush=True)

    report["per_lag"] = {str(k): v for k, v in per_lag.items()}

    # ------------------------------------------------------------------ 判据
    verdict = {}
    for t, d in per_lag.items():
        m = d["m4a"]
        best_c1 = min((m[f"C1_{b}"], b) for b in BETAS)
        gain_vs_c0 = m["C0"] - m["C2"]
        gain_vs_c1 = best_c1[0] - m["C2"]
        verdict[str(t)] = {
            "best_fixed_smooth_beta": best_c1[1],
            "best_fixed_smooth_m4a": best_c1[0],
            "gain_vs_C0": gain_vs_c0,
            "gain_vs_best_C1": gain_vs_c1,
            "oracle_headroom": m["C0"] - m["C4"],
            "PASS_predict_then_compensate": bool(gain_vs_c0 > 0 and gain_vs_c1 > 0.0005),
        }
    report["verdict"] = verdict
    report["elapsed_s"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)
    return 0


def _eval_variant(recs, t, beta_arr, beta_grid):
    """b 为逐帧数组（与 recs 拼接顺序一致）或 beta_grid（神谕逐帧最优）。"""
    loss_by_act = {}
    off = 0
    for r in recs:
        Rt = r["Rt"]; yh = r[f"yh{t}"]; sm = smooth_w(yh)
        cs_t, cs_h, okm = A0._cs(Rt, yh)
        T = cs_t.shape[1]
        if T == 0:
            continue
        cs_s = shares_of(sm)[:, okm]
        if beta_grid is not None:
            best = np.full(T, np.inf); bb = np.zeros(T)
            for b in beta_grid:
                cc = (1 - b) * cs_h + b * cs_s
                e = np.abs(cc - cs_t).mean(axis=0)
                better = e < best
                best[better] = e[better]; bb[better] = b
            cs_c = (1 - bb[None, :]) * cs_h + bb[None, :] * cs_s
        else:
            bt = beta_arr[off:off + T][None, :]
            cs_c = (1 - bt) * cs_h + bt * cs_s
        off += T
        if r["act"] not in loss_by_act:
            loss_by_act[r["act"]] = []
        loss_by_act[r["act"]].append(np.abs(cs_c - cs_t))
    agg = {k: np.concatenate(v, axis=1) for k, v in loss_by_act.items()}
    res = P.cvar_region_activity(agg)
    ab = np.concatenate([v.ravel() for v in agg.values()])
    sq = np.concatenate([(v * v).ravel() for v in agg.values()])
    return {"M4a": float(res["primary"]), "M2": float(ab.mean()), "MS": float(sq.mean())}


if __name__ == "__main__":
    raise SystemExit(main())

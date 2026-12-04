"""R21 / G21-1 + G21-2：统一区定义、统一延迟口径、噪声条件下的律稳定性。

## 为什么用"按质量排名的合并规则"而不是"固定 4x5 网格"

D1 的发布包里没有 sensel→(row,col) 的几何映射（只有 `iColRegion` 给出的 18 个解剖区），
所以"固定 4x5 几何网格"在 D1 上**无法实现**。可行的"同一规则"只有一种：
**把各库的原生区按平均质量排名，切成 G 个连续等数分组**。
规则与数据无关、三库可逐字复用。G 取 3/6/9（11 与 18 的公约数域），外加各库原生区数。

## 两个口径必须分开声明

- **区定义**：G21-1 的变量（原生 / G=3 / G=6 / G=9）。
- **评价组**：本脚本三库统一用**记录组**（一条记录一个 CVaR 单元），
  故 D1 的数值**不能**与协议口径的 0.1493 直接比较。这里要比的是
  (a) 同库内不同 G 之间 Δ∞ 与集中度的关系；(b) 跨库的**形状**（R²、单调性）。

## 噪声

测量白噪声对**线性岭**的作用是闭式的：`G -> G + sigma^2 N I`，`B` 不变
⇒ 噪声等价于把惩罚 `alpha` 换成 `alpha + sigma^2 N`。因此噪声**不引入新轴**，
只能移动端点、不能改变"以相关为自变量"的律形状。本脚本用实测检验这一点：
在测试输入上加 1%/3%/10%（相对逐通道标准差）的高斯噪声，看
① 律的 R² 是否保持；② 拟合出的 Δ∞ 是否随噪声单调上升。

只读；不写 56-data。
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
import r20_newdb as ND         # noqa: E402

ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3)
MIN_WIN = 60
LAG_S = [0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0]


# ------------------------------------------------------------------ 通用统计
def prep(records):
    """records: [(group, name, X(C,N))] -> (D, groups, Aug, Rt_all)"""
    groups = sorted({g for g, _n, _X in records})
    D = records[0][2].shape[0]
    Aug = np.zeros((D + 1, D + 1))
    for _g, _n, X in records:
        A = np.zeros((D + 1, D + 1))
        Xf = X.astype(np.float64)
        A[:D, :D] = Xf @ Xf.T
        s = Xf.sum(axis=1); A[:D, D] = s; A[D, :D] = s; A[D, D] = Xf.shape[1]
        Aug += A
    return D, groups, Aug


def accumulate(records, groups, reg_idx, lags):
    """公共评估窗内的线性延迟统计。返回 XY/YY/Sy/rho 与逐记录 y。"""
    gidx = {g: i for i, g in enumerate(groups)}
    nG, nL, C = len(groups), len(lags), len(reg_idx)
    D = records[0][2].shape[0]
    dmax = int(max(lags))
    XY = np.zeros((nG, nL, D, C))
    YY = np.zeros((nG, C, C)); Sy = np.zeros((nG, C)); Nn = np.zeros(nG)
    rx = np.zeros(3); ry = np.zeros(3)              # 合并（方差加权）相关
    Yt, Yh_keys = {}, []
    for _g, name, X in records:
        gi = gidx[_g]
        n = X.shape[1]
        if n - dmax < MIN_WIN:
            continue
        W = n - dmax
        Xf = X.astype(np.float64)
        Rt_full = ND.region_mass(Xf, reg_idx)
        Rt = Rt_full[:, :W]
        YY[gi] += Rt @ Rt.T; Sy[gi] += Rt.sum(axis=1); Nn[gi] += W
        Yt[(gi, name)] = Rt
        X0 = Xf[:, :W]
        for li, d in enumerate(lags):
            Xd = Xf[:, d:d + W]
            Rd = Rt_full[:, d:d + W]
            XY[gi, li] += Xd @ Rt.T
    return {"XY": XY, "YY": YY, "Sy": Sy, "N": Nn, "Y": Yt, "D": D,
            "rx": rx, "ry": ry, "dmax": dmax}


def merge_regions(reg_idx, masses, G):
    """按平均质量排名切成 G 个连续等数分组。"""
    R = len(reg_idx)
    order = np.argsort(-np.asarray(masses, float))
    out = [[] for _ in range(G)]
    for rank, r in enumerate(order):
        out[min(int(rank * G / R), G - 1)].extend(list(reg_idx[r]))
    return [np.array(sorted(set(o)), dtype=int) for o in out]


def solve_ridge(G, B, alpha):
    Gc = G.copy(); d = np.arange(Gc.shape[0]); Gc[d, d] += alpha
    try:
        return np.linalg.solve(Gc, B)
    except np.linalg.LinAlgError:
        Gc[d, d] += 1e-9
        return np.linalg.solve(Gc, B)


def pred_mass(X, sel, Wmat, C):
    Xs = X[sel, :]
    return np.maximum(Wmat[:len(sel)].T @ Xs + Wmat[len(sel)][:, None], 0.0)


def metrics_l1(Rt_list, Rh_list, min_n=60):
    """返回 (M4a, M2, MS)。分组 = 记录。"""
    Ls, m4 = [], []
    for Rt, Rh in zip(Rt_list, Rh_list):
        tot = Rt.sum(axis=0); ok = tot > 0
        if not ok.any():
            continue
        ct = Rt[:, ok] / tot[ok]
        th = Rh[:, ok].sum(axis=0)
        ch = np.zeros_like(ct)
        m = th > 0
        if m.any():
            ch[:, m] = Rh[:, ok][:, m] / th[m]
        L = np.abs(ch - ct)
        Ls.append(L)
        m4.append(np.array([P.cvar_tail(L[r], min_n) for r in range(L.shape[0])]))
    if not Ls:
        return float("nan"), float("nan"), float("nan")
    per = np.array([np.nanmean(M) for M in m4])
    per = per[np.isfinite(per)]
    big = np.hstack(Ls)
    return (float(per.mean()) if per.size else float("nan"),
            float(big.mean()), float((big ** 2).mean()))


# ------------------------------------------------------------------ 律拟合
def fit_law(lags, g, m):
    g = np.asarray(g, float); m = np.asarray(m, float)
    m0 = float(m[0])
    x = 1.0 - g
    c = np.ones(len(g), bool)
    c[0] = False
    if c.sum() < 2:
        return {"D": float("nan"), "m_inf": float("nan"), "r2": float("nan"),
                "loo": [], "loo_mae": float("nan")}
    D = float((x[c] @ (m[c] - m0)) / max(x[c] @ x[c], 1e-30))
    pred = m0 + x * D
    ss = float(((m - m.mean()) ** 2).sum())
    r2 = float(1 - ((m - pred) ** 2).sum() / ss) if ss > 0 else float("nan")
    loo = []
    idx = np.where(c)[0]
    for i in idx:
        keep = c.copy(); keep[i] = False
        Dk = float((x[keep] @ (m[keep] - m0)) / max(x[keep] @ x[keep], 1e-30))
        loo.append(abs(m0 + x[i] * Dk - m[i]))
    return {"D": D, "m_inf": m0 + D, "r2": r2, "loo": [float(v) for v in loo],
            "loo_mae": float(np.mean(loo)) if loo else float("nan")}


# ------------------------------------------------------------------ 单库单配置
def run_cfg(tag, records, reg_idx, fps, noise=0.0, seed=0):
    lags = [int(round(s * fps)) for s in LAG_S]
    dmax = max(lags)
    if min(r[2].shape[1] for r in records) - dmax < MIN_WIN:
        keep = [r for r in records if r[2].shape[1] - dmax >= MIN_WIN]
        if len(keep) < 3:
            return None
        records = keep
    D, groups, Aug = prep(records)
    ST = accumulate(records, groups, reg_idx, lags)
    C = len(reg_idx)
    K = min(18, D, C * 2)
    # 选点：逐区取训练侧平均质量最大的 sensel（hot1）
    mean_prof = np.zeros(D)
    for _g, _n, X in records:
        mean_prof += np.maximum(X.astype(np.float64), 0).mean(axis=1)
    sel = []
    for idx in reg_idx:
        if len(idx):
            sel.append(int(idx[np.argmax(mean_prof[idx])]))
    while len(sel) < K:
        cand = [i for i in range(D) if i not in sel]
        sel.append(int(cand[int(np.argmax(mean_prof[cand]))]))
    sel = np.array(sorted(set(sel))[:K], dtype=int)

    idx = np.append(sel, D)
    Gd = Aug[np.ix_(idx, idx)]
    alpha = 1e2
    rng = np.random.default_rng(seed)
    sigma = None
    if noise > 0:
        sd = np.array([np.std(X.astype(np.float64)[sel, :]) for _g, _n, X in records])
        sigma = float(noise * sd.mean())

    byname = {name: X for _g, name, X in records}
    per_lag = {"M4a": [], "M2": [], "MS": []}
    for li in range(len(lags)):
        Bm = np.zeros((K + 1, C))
        for gi in range(len(groups)):
            Bm[:K] += ST["XY"][gi, li][sel, :]
            Bm[K] += ST["Sy"][gi]
        Wm = solve_ridge(Gd, Bm, alpha)
        Rt_l, Rh_l = [], []
        for (gi, name), Rt in ST["Y"].items():
            Xf = byname[name].astype(np.float64)
            W_ = Rt.shape[1]
            Xd = Xf[sel, lags[li]:lags[li] + W_].copy()
            if sigma:
                Xd = Xd + rng.normal(0.0, sigma, Xd.shape)
            # Wm 的输出已是区质量（C 维）；不要再过一次 region_mass
            Rh = np.maximum(Wm[:K].T @ Xd + Wm[K][:, None], 0.0)
            Rt_l.append(Rt); Rh_l.append(Rh)
        a, b, c = metrics_l1(Rt_l, Rh_l)
        per_lag["M4a"].append(a); per_lag["M2"].append(b); per_lag["MS"].append(c)

    # 逐 lag 的合并（方差加权）相关
    rxs, rys = [], []
    for li, d in enumerate(lags):
        ax = np.zeros(3); ay = np.zeros(3)
        for _g, name, X in records:
            n = X.shape[1]
            W = n - dmax
            if W < MIN_WIN:
                continue
            Xf = X.astype(np.float64)
            Rt_full = ND.region_mass(Xf, reg_idx)
            X0 = Xf[:, :W]; Xd = Xf[:, d:d + W]
            A0 = X0 - X0.mean(axis=1, keepdims=True); Ad = Xd - Xd.mean(axis=1, keepdims=True)
            ax += [(A0 * Ad).sum(), (A0 * A0).sum(), (Ad * Ad).sum()]
            R0 = Rt_full[:, :W]; Rd = Rt_full[:, d:d + W]
            B0 = R0 - R0.mean(axis=1, keepdims=True); Bd = Rd - Rd.mean(axis=1, keepdims=True)
            ay += [(B0 * Bd).sum(), (B0 * B0).sum(), (Bd * Bd).sum()]
        rxs.append(float(ax[0] / max(np.sqrt(ax[1] * ax[2]), 1e-30)))
        rys.append(float(ay[0] / max(np.sqrt(ay[1] * ay[2]), 1e-30)))
    gs = [float(np.sqrt(max(a, 0) * max(b, 0))) for a, b in zip(rxs, rys)]

    # 集中度（份额空间的逆 Simpson / 区数，与 top3）
    sh = np.zeros(C)
    for Rt in ST["Y"].values():
        tot = Rt.sum(axis=0); ok = tot > 0
        if ok.any():
            sh += (Rt[:, ok] / tot[ok]).sum(axis=1)
    sh = sh / max(sh.sum(), 1e-30)
    inv = 1.0 / max(float((sh ** 2).sum()), 1e-30)
    out = {"tag": tag, "G": C, "K": int(len(sel)), "fps": fps, "lags": lags,
           "lags_s": LAG_S, "noise": noise,
           "rho_x": rxs, "rho_y": rys, "g": gs,
           "M4a": per_lag["M4a"], "M2": per_lag["M2"], "MS": per_lag["MS"],
           "conc": {"eff_regions": inv, "ratio": inv / C,
                    "top3": float(np.sort(sh)[::-1][:3].sum())},
           "law_M4a": fit_law(lags, gs, per_lag["M4a"]),
           "law_M2": fit_law(lags, gs, per_lag["M2"]),
           "law_MS": fit_law(lags, gs, per_lag["MS"]),
           "n_records": len(ST["Y"])}
    return out


# ------------------------------------------------------------------ 装载
def load_d1():
    act, region_pos, ns, na = EC.load_geom()
    recs = []
    for s in range(ns):
        for j, xa, _ in EC.iter_subject(s, act):
            recs.append((f"s{s:02d}", f"s{s:02d}_a{j:02d}", np.array(xa, dtype=np.float32)))
    return recs, region_pos, 50.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "R21B_G21.json"))
    ap.add_argument("--dbs", default="D1,EgoTactile,STAG")
    a = ap.parse_args()
    t0 = time.time()
    want = [x.strip() for x in a.dbs.split(",") if x.strip()]
    res = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "authorization": "G21-1 + G21-2（作者 R21 指令）",
           "config": {"lag_s": LAG_S, "group_rule": "记录组（三库统一，故 D1 数值不可与协议口径 0.1493 直接比）",
                      "region_rule": "按平均质量排名切 G 个连续等数分组",
                      "alpha": 1e2, "dmax_rule": "max(lag) 帧；不足者剔除该记录",
                      "note": "D1 发布包无 sensel 几何映射 ⇒ 固定 4x5 几何网格不可实现，排名规则是唯一三库通用的规则"},
           "dbs": {}}

    if "D1" in want:
        recs, reg_idx, fps = load_d1()
        print(f"[D1] {len(recs)} records", flush=True)
        prof = np.zeros(recs[0][2].shape[0])
        for _g, _n, X in recs:
            prof += np.maximum(X.astype(np.float64), 0).mean(axis=1)
        mass = np.array([prof[idx].mean() for idx in reg_idx])
        out = {}
        for G in (3, 6, 9, 18):
            ri = reg_idx if G == 18 else merge_regions(reg_idx, mass, G)
            r = run_cfg(f"D1|G{G}", recs, ri, fps)
            if r:
                out[f"G{G}"] = r
                print(f"  [D1|G{G}] M4a {r['M4a'][0]:.4f}->{r['M4a'][-1]:.4f} "
                      f"Dinf {r['law_M4a']['D']:.4f} R2 {r['law_M4a']['r2']:.3f} "
                      f"conc {r['conc']['ratio']:.3f} {time.time()-t0:.0f}s", flush=True)
        # 噪声：仅 G=18
        for nz in (0.01, 0.03, 0.10):
            r = run_cfg(f"D1|G18|noise{nz}", recs, reg_idx, fps, noise=nz, seed=17)
            if r:
                out[f"G18_noise{nz}"] = r
                print(f"  [D1|noise {nz:.2f}] M4a0 {r['M4a'][0]:.4f} "
                      f"Dinf {r['law_M4a']['D']:.4f} R2 {r['law_M4a']['r2']:.3f} "
                      f"{time.time()-t0:.0f}s", flush=True)
        res["dbs"]["D1"] = out

    if "EgoTactile" in want:
        recs3, reg_idx = ND.load_egotactile()[0], ND.load_egotactile()[1]
        recs = [(g, f"{g}|{o}|{i}", X.astype(np.float32))
                for i, (g, o, X) in enumerate(recs3)]
        print(f"[EgoTactile] {len(recs)} records C={len(reg_idx)}", flush=True)
        prof = np.zeros(recs[0][2].shape[0])
        for _g, _n, X in recs:
            prof += np.maximum(X.astype(np.float64), 0).mean(axis=1)
        mass = np.array([prof[idx].mean() for idx in reg_idx])
        out = {}
        for G in (3, 6, 9, len(reg_idx)):
            ri = reg_idx if G == len(reg_idx) else merge_regions(reg_idx, mass, G)
            r = run_cfg(f"ego|G{G}", recs, ri, 15.0)
            if r:
                out[f"G{G}"] = r
                print(f"  [ego|G{G}] M4a {r['M4a'][0]:.4f}->{r['M4a'][-1]:.4f} "
                      f"Dinf {r['law_M4a']['D']:.4f} R2 {r['law_M4a']['r2']:.3f} "
                      f"conc {r['conc']['ratio']:.3f} {time.time()-t0:.0f}s", flush=True)
        res["dbs"]["EgoTactile"] = out

    if "STAG" in want:
        recs3, reg_idx, nv = ND.load_stag(nreg=18, seed=0)
        recs = [(g, f"{g}|{r}", X.astype(np.float32)) for g, r, X in recs3]
        print(f"[STAG] {len(recs)} records C={len(reg_idx)} valid={nv}", flush=True)
        prof = np.zeros(recs[0][2].shape[0])
        for _g, _n, X in recs:
            prof += np.maximum(X.astype(np.float64), 0).mean(axis=1)
        mass = np.array([prof[idx].mean() for idx in reg_idx])
        out = {}
        for G in (3, 6, 9, 18):
            ri = reg_idx if G == 18 else merge_regions(reg_idx, mass, G)
            r = run_cfg(f"stag|G{G}", recs, ri, 7.33)
            if r:
                out[f"G{G}"] = r
                print(f"  [stag|G{G}] M4a {r['M4a'][0]:.4f}->{r['M4a'][-1]:.4f} "
                      f"Dinf {r['law_M4a']['D']:.4f} R2 {r['law_M4a']['r2']:.3f} "
                      f"conc {r['conc']['ratio']:.3f} {time.time()-t0:.0f}s", flush=True)
        res["dbs"]["STAG"] = out

    res["elapsed_s"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

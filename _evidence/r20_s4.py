"""R20 / G19-1：S4 测量时间错位对照（只读，LOSO 22 折）。

问题：R19 的 Δ_total=+0.0376 是"实时测量"的贡献，还是"测量值的分布（握力水平、
受试者习惯）"的贡献？B7(const_input) 代数退化（≡B0）使它无法回答。S4 是唯一
不改模型族、不增数据就能切断帧级对应、同时保留"谁、做什么、典型分布"的对照。

**两个变体，必须分开报**：

- `B3test`：B3 的拟合是纯自重建 `W=argmin‖x−W x_sel‖²`，**完全不用 y**；循环平移
  保持每通道平方和与通道间叉积 ⇒ 设计 Gram 不变 ⇒ **W 与平移无关**。因此这一臂
  只改测试输入（喂 `x_{t−d}`，与 `y_t` 比较）。含义：*已部署解码器是否依赖实时对齐*。
- `B4both`：直接回归 18 区，训练与测试**同时**用 `(x_{t−d}, y_t)`。含义：*一个模型
  能否从错位数据里榨出任何可泛化信息*——这才是"测量无独立价值"的正确零假设。

**为什么 ≥5 s**：D1 为 50 Hz（324747 帧 / 462 记录 = 703 帧 ≈ 14.1 s，与二手文献一致），
5 s = 250 帧。脚本先输出 `rho_x(L)`（读数自相关）、`rho_y(L)`（区质量自相关）、
`rho_normx(L)`（总力度自相关），用于证明该 lag 上帧级对应确已断开。

**周期性控制**：除固定 lag 外，另加 5 个固定种子的**逐记录随机偏移**（幅度
U[5 s, N−5 s]、方向随机、循环），避免偏移恰与抓握节律同相。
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

NREG = 18
K = P.K_BUDGET
HZ = 50.0
S0_RUN = ROOT / "_runs" / "PB_S0_20261123"
ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0)

LAGS = [("L0", 0.0, 0), ("L1f", 0.02, 1), ("L100m", 0.1, 5), ("L500m", 0.5, 25),
        ("L2s", 2.0, 100), ("L5s", 5.0, 250), ("L10s", 10.0, 500)]
SEEDS = (11, 23, 37, 41, 53)
MIN_SHIFT = 250


def _roll(x, d):
    if not d:
        return x
    return np.roll(x, d, axis=1) if x.ndim > 1 else np.roll(x, d)


def _rand_off(seed, s, j, n):
    rng = np.random.default_rng(seed * 100003 + s * 1009 + j)
    hi = n - MIN_SHIFT
    d = MIN_SHIFT if hi <= MIN_SHIFT else int(rng.integers(MIN_SHIFT, hi + 1))
    return d if rng.random() < 0.5 else -d


def _corr_rows(A, B):
    Ac = A - A.mean(axis=1, keepdims=True)
    Bc = B - B.mean(axis=1, keepdims=True)
    sa = np.sqrt((Ac * Ac).sum(axis=1)); sb = np.sqrt((Bc * Bc).sum(axis=1))
    ok = (sa > 1e-12) & (sb > 1e-12)
    out = np.full(A.shape[0], np.nan)
    out[ok] = (Ac[ok] * Bc[ok]).sum(axis=1) / (sa[ok] * sb[ok])
    return out


def build_stats(act, region_pos, ns, na, cond_names):
    nc = len(cond_names)
    YY_s = np.zeros((ns, NREG, NREG)); Sy_s = np.zeros((ns, NREG)); N_s = np.zeros(ns)
    XY = np.zeros((ns, nc, EC.DIM, NREG))
    Sx_s = np.zeros((ns, EC.DIM))
    Rt_ok = np.zeros((ns, na, NREG)); N_ok = np.zeros((ns, na))
    rec_mean = np.zeros((ns, na, EC.DIM))
    rx_acc = np.zeros(nc); ry_acc = np.zeros(nc); rn_acc = np.zeros(nc); rxy_acc = np.zeros(nc)
    nrec_x = np.zeros(nc); nrec_y = np.zeros(nc); nrec_n = np.zeros(nc); nrec_xy = np.zeros(nc)

    for s in range(ns):
        for j, xa, _ in EC.iter_subject(s, act):
            Rt = P.region_mass(xa, region_pos)
            X = xa.astype(np.float64)
            n = X.shape[1]
            YY_s[s] += Rt @ Rt.T; Sy_s[s] += Rt.sum(axis=1); N_s[s] += n
            Sx_s[s] += X.sum(axis=1)
            rec_mean[s, j] = np.maximum(xa, 0.0).mean(axis=1)
            tot = Rt.sum(axis=0); ok = tot > 0
            Rt_ok[s, j] = Rt[:, ok].sum(axis=1); N_ok[s, j] = float(ok.sum())
            nrm_x, nrm_y = np.linalg.norm(X, axis=0), np.linalg.norm(Rt, axis=0)
            for ci, cname in enumerate(cond_names):
                d = _rand_off(int(cname[1:]), s, j, n) if cname.startswith("R") else LAGS[ci][2]
                Xs = _roll(X, d)
                XY[s, ci] += Xs @ Rt.T
                rx = _corr_rows(Xs, X); fin = np.isfinite(rx)
                if fin.any():
                    rx_acc[ci] += rx[fin].mean(); nrec_x[ci] += 1
                ry = _corr_rows(_roll(Rt, d), Rt); fin = np.isfinite(ry)
                if fin.any():
                    ry_acc[ci] += ry[fin].mean(); nrec_y[ci] += 1
                nx = _roll(nrm_x, d)
                if nx.std() > 1e-12 and nrm_x.std() > 1e-12:
                    rn_acc[ci] += float(np.corrcoef(nx, nrm_x)[0, 1]); nrec_n[ci] += 1
                if nrm_x.std() > 1e-12 and nrm_y.std() > 1e-12:
                    rxy_acc[ci] += float(np.corrcoef(nrm_x, nrm_y)[0, 1]); nrec_xy[ci] += 1

    ac = {cond_names[ci]: {
        "rho_x": float(rx_acc[ci] / max(nrec_x[ci], 1)),
        "rho_y": float(ry_acc[ci] / max(nrec_y[ci], 1)),
        "rho_normx": float(rn_acc[ci] / max(nrec_n[ci], 1)),
        "rho_normx_normy": float(rxy_acc[ci] / max(nrec_xy[ci], 1)),
        "n_records": int(nrec_x[ci])} for ci in range(nc)}
    return {"YY_s": YY_s, "Sy_s": Sy_s, "N_s": N_s, "XY": XY, "Sx_s": Sx_s,
            "Rt_ok": Rt_ok, "N_ok": N_ok, "rec_mean": rec_mean, "autocorr": ac}


import r19_a0 as A0            # noqa: E402  复用 R19 的份额口径 m4a（逐位可比）


def m4a(Rt_by_act, Rh_by_act):
    return float(A0.m4a_of(Rt_by_act, Rh_by_act)["M4a"])


def _fit(G, B, alpha):
    Gf = G.copy(); n = Gf.shape[0]
    Gf[np.arange(n), np.arange(n)] += alpha
    return np.linalg.solve(Gf, B)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "R20A_S4.json"))
    ap.add_argument("--layouts", default="region1,freq")
    a = ap.parse_args()

    t0 = time.time()
    act, region_pos, ns, na = EC.load_geom()
    saved = json.loads((S0_RUN / "folds.json").read_text(encoding="utf-8"))
    cond_names = [c[0] for c in LAGS] + [f"R{sd}" for sd in SEEDS]
    print(f"[geom] ns={ns} na={na} conds={len(cond_names)}", flush=True)

    print("[data] 单趟统计（12 个平移条件）…", flush=True)
    ST = build_stats(act, region_pos, ns, na, cond_names)
    print(f"[data] {int(ST['N_s'].sum())} frames  {time.time()-t0:.0f}s", flush=True)
    print("[autocorr] " + "  ".join(
        f"{c}:x={ST['autocorr'][c]['rho_x']:+.3f}/y={ST['autocorr'][c]['rho_y']:+.3f}"
        for c in ("L0", "L1f", "L100m", "L500m", "L2s", "L5s", "L10s")), flush=True)

    ok_l = 0
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        h = ST["rec_mean"][train].mean(axis=(0, 1)); h = h / float(h.mean())
        Lr = P.layout_region1(h, region_pos)
        ref = np.array(saved[s_star]["layouts"]["region1"])
        ok_l += int(set(Lr.tolist()) == set(ref.tolist()))
    print(f"[anchor] layout {ok_l}/{ns}", flush=True)
    if ok_l != ns:
        print("ANCHOR-FAIL: 布局重建不一致，中止", flush=True)
        return 3

    G = EC.build_grams(); Gv, Nv = G["G_S0"], G["N_S0"]
    layouts_req = [x.strip() for x in a.layouts.split(",") if x.strip()]
    per_subject, alpha_rec = [], []

    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        tr = np.array(train)
        Aug = Gv[tr].sum(axis=0)
        chunks = EC.chunks_of(train, 5)
        nfr = [int(Nv[c].sum()) for c in chunks]

        num = ST["Rt_ok"][tr].sum(axis=0); den = ST["N_ok"][tr].sum(axis=0)
        m_act = num / np.maximum(den, 1.0)[:, None]
        m_pop = num.sum(axis=0) / max(float(den.sum()), 1.0)

        Rt_by_act, X_by_act = {}, {}
        for j, xa, _ in EC.iter_subject(s_star, act):
            Rt_by_act[j] = P.region_mass(xa, region_pos)
            X_by_act[j] = xa.astype(np.float64)
        nfd = {j: Rt_by_act[j].shape[1] for j in Rt_by_act}
        SHT = {j: [(_rand_off(int(c[1:]), s_star, j, nfd[j]) if c.startswith("R") else LAGS[ci][2])
                   for ci, c in enumerate(cond_names)] for j in nfd}

        row = {"subject": s_star,
               "B0": m4a(Rt_by_act, {j: np.repeat(m_pop[:, None], nfd[j], 1) for j in nfd}),
               "B1": m4a(Rt_by_act, {j: np.repeat(m_act[j][:, None], nfd[j], 1) for j in nfd})}

        YY = ST["YY_s"][tr].sum(axis=0); Sy = ST["Sy_s"][tr].sum(axis=0)
        YYch = [float(np.trace(ST["YY_s"][ch].sum(axis=0))) for ch in chunks]
        for lname in layouts_req:
            sel = np.asarray(saved[s_star]["layouts"][lname], dtype=int)
            alpha3, _, _ = EC.select_hyper(
                Aug, np.array([Gv[c].sum(axis=0) for c in chunks]), sel, nfr,
                ALPHAS, mode="alpha", penalize_intercept=True)
            Wb = EC.fit_from_gram(Aug, sel, alpha3, penalize_intercept=True)

            idx = np.append(sel, EC.DIM)
            Gd = Aug[np.ix_(idx, idx)]
            Gdh = [Gv[list(ch)].sum(axis=0)[np.ix_(idx, idx)] for ch in chunks]

            Bfull, Bchunk = {}, {}
            for ci in range(len(cond_names)):
                XYc = ST["XY"][tr, ci].sum(axis=0)
                B = np.zeros((K + 1, NREG)); B[:K] = XYc[sel, :]; B[K] = Sy
                Bfull[ci] = B
                lst = []
                for ch in chunks:
                    XYh = ST["XY"][ch, ci].sum(axis=0)
                    Bh = np.zeros((K + 1, NREG)); Bh[:K] = XYh[sel, :]
                    Bh[K] = ST["Sy_s"][ch].sum(axis=0)
                    lst.append(Bh)
                Bchunk[ci] = lst

            for ci, cname in enumerate(cond_names):
                Rh3 = {}
                for j in Rt_by_act:
                    Rh3[j] = P.region_mass(
                        EC.predict(Wb, sel, _roll(X_by_act[j], SHT[j][ci])), region_pos)
                row[f"B3test|{lname}|{cname}"] = m4a(Rt_by_act, Rh3)

                best, ba = np.inf, ALPHAS[0]
                for al in ALPHAS:
                    e = 0.0
                    for k2, _ch in enumerate(chunks):
                        Gc = Gd - Gdh[k2]
                        Bc = Bfull[ci] - Bchunk[ci][k2]
                        W = _fit(Gc, Bc, al)
                        e += float(np.trace(W.T @ Gdh[k2] @ W)
                                   - 2 * np.trace(W.T @ Bchunk[ci][k2]) + YYch[k2])
                    if e < best:
                        best, ba = e, al
                W = _fit(Gd, Bfull[ci], ba)
                Rh4 = {}
                for j in Rt_by_act:
                    Xs = _roll(X_by_act[j], SHT[j][ci])[sel, :]
                    Rh4[j] = np.maximum(W[:K].T @ Xs + W[K][:, None], 0.0)
                row[f"B4both|{lname}|{cname}"] = m4a(Rt_by_act, Rh4)
                row[f"a4|{lname}|{cname}"] = ba

        per_subject.append(row)
        print(f"[fold {s_star:2d}] B0={row['B0']:.4f} B1={row['B1']:.4f} "
              + " ".join(f"{c}:{row[f'B3test|{layouts_req[0]}|{c}']:.4f}/{row[f'B4both|{layouts_req[0]}|{c}']:.4f}"
                         for c in ("L0", "L5s", "L10s"))
              + f"  {time.time()-t0:.0f}s", flush=True)

    keys = [k for k in per_subject[0] if k != "subject"]
    summ = {}
    for k in keys:
        v = np.array([r.get(k, np.nan) for r in per_subject], dtype=float)
        f = v[np.isfinite(v)]
        summ[k] = {"mean": float(f.mean()) if f.size else float("nan"),
                   "sd": float(f.std(ddof=1)) if f.size > 1 else float("nan"), "n": int(f.size)}

    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "authorization": "G19-1 (S4 only)",
           "anchor": {"layout": f"{ok_l}/{ns}"},
           "config": {"hz": HZ, "lags": LAGS, "seeds": list(SEEDS), "min_shift": MIN_SHIFT,
                      "layouts": layouts_req, "cv": f"LOSO {ns}", "k": K,
                      "note": "B3 纯自重建（拟合不用 y）⇒ 设计 Gram 平移不变；B4 训练+测试同步平移"},
           "autocorr": ST["autocorr"], "table": summ, "per_subject": per_subject,
           "elapsed_s": round(time.time() - t0, 1)}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

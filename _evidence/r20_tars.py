"""R20：AATS 改进——**尾部对齐的正则选择**（TARS），只读，LOSO 22 折。

证据链：R20 预算扫描显示 (a) 风险在 k=2→4 之间**非单调上升**（0.1755→0.1776）；
(b) 留一时 24.5%（hot|18）的单点移除会**改善** M4a。共同嫌疑：
**α 由均方误差 CV 选出，而被报告的指标是 CVaR 尾部**（R19 已证 M2 与 M4a
对同一模型给出相反排序）。

唯一有证据支持的算法改动：把 α 的选择准则从"留出块的均方 SSE"换成
"留出块的尾部 CVaR"。**不新增模型族、不新增数据、不改 k、不改指标。**

预注册判据
- `T1` TARS 使 k=18 的 M4a 下降 ≥ 1 MDD ⇒ 有效；
- `T2` TARS 消除 k=2→4 的非单调（argmin_k 不再是 2）⇒ 机制成立；
- `T3` 若 TARS 在**所有** k 上都不优于均方准则 ⇒ 机制不成立，撤回，并如实记录。

**准则—指标耦合**：α 的尾部准则与最终指标同源，是轻度循环。故同时报 `M2`（均方，
**未被优化**）作旁观指标：若 TARS 让 M2 变差而 M4a 变好，只能说明"优化目标换了"，
不能说明"模型更好"。此限制原样写进结论。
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
ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3)
KS = (2, 3, 4, 8, 18, 36)
STRIDE = 3                      # 内层尾部打分的帧抽样（仅用于选 α，不影响最终指标）


def fit(Aug, sel, alpha, XY, Sy):
    """输入=选点读数（+截距），目标=18 区质量。

    `Aug` 是 **361 个 sensel** 的 Gram，它的前 18 列不是 18 个区；
    目标侧交叉矩必须来自流式统计 `XY`（361×18）与 `Sy`。取错会静默退化成
    "用前 18 个 sensel 当目标"，指标 ~0.24 而不报错。
    """
    sel = np.asarray(sel, int)
    idx = np.append(sel, EC.DIM)
    G = Aug[np.ix_(idx, idx)].copy()
    B = np.zeros((len(idx), NREG))
    B[:-1] = XY[sel, :]
    B[-1] = Sy
    d = np.arange(G.shape[0]); G[d, d] += alpha
    return np.linalg.solve(G, B), G, B


def tail_score(pairs, min_n=60):
    Ms = []
    for Rt, Rh in pairs:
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
        Ms.append(np.array([P.cvar_tail(L[r], min_n) for r in range(L.shape[0])]))
    if not Ms:
        return np.inf
    return float(np.mean([np.nanmean(M) for M in Ms]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "R20I_TARS.json"))
    a = ap.parse_args()
    t0 = time.time()
    act, region_pos, ns, na = EC.load_geom()
    G = EC.build_grams(); Gv, Nv = G["G_S0"], G["N_S0"]

    print("[data] 流式统计…", flush=True)
    ST = A0.build_stats(act, region_pos, ns, na, 1)
    print("[data] 抽样帧缓存（stride=%d）…" % STRIDE, flush=True)
    XS, RS = {}, {}
    for s in range(ns):
        for j, xa, _ in EC.iter_subject(s, act):
            Xc = np.asarray(xa[:, ::STRIDE], dtype=np.float64)
            XS[(s, j)] = Xc
            RS[(s, j)] = P.region_mass(xa[:, ::STRIDE], region_pos)
    hh = np.zeros((ns, na, EC.DIM))
    for (s, j) in XS:
        hh[s, j] = XS[(s, j)].mean(axis=1)
    print(f"[data] {time.time()-t0:.0f}s", flush=True)

    rows = []
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        tr = np.array(train)
        Aug = Gv[tr].sum(axis=0)
        Gch = [Gv[list(c)].sum(axis=0) for c in EC.chunks_of(train, 5)]
        chunks = EC.chunks_of(train, 5)
        h = hh[tr].mean(axis=(0, 1)); h = h / h.max()
        XYt = ST["XY_s"][tr].sum(axis=0); Syt = ST["Sy_s"][tr].sum(axis=0)

        Xte = {j: XS[(s_star, j)] for j in range(na) if (s_star, j) in XS}
        Rte = {j: RS[(s_star, j)] for j in Xte}

        for k in KS:
            sel = np.argsort(-h)[:k]
            sc_tail, sc_mse = {}, {}
            for al in ALPHAS:
                ts, ms = [], 0.0
                for ci, ch in enumerate(chunks):
                    Ac = Aug - Gch[ci]
                    XYc = XYt - ST["XY_s"][ch].sum(axis=0)
                    Syc = Syt - ST["Sy_s"][ch].sum(axis=0)
                    W, Gc, Bc = fit(Ac, sel, al, XYc, Syc)
                    ms += float(np.trace(W.T @ Gc @ W) - 2 * np.trace(W.T @ Bc))
                    pairs = []
                    for s in ch:
                        for j in range(na):
                            if (s, j) not in XS:
                                continue
                            pairs.append((RS[(s, j)],
                                          np.maximum(W[:-1].T @ XS[(s, j)][sel, :]
                                                     + W[-1][:, None], 0.0)))
                    ts.append(tail_score(pairs))
                sc_tail[al] = float(np.mean(ts)); sc_mse[al] = ms
            a_mse = min(sc_mse, key=lambda z: sc_mse[z])
            a_tail = min(sc_tail, key=lambda z: sc_tail[z])
            Wm, _, _ = fit(Aug, sel, a_mse, XYt, Syt)
            Wt, _, _ = fit(Aug, sel, a_tail, XYt, Syt)
            Rh = {}
            for nm, W in (("mse", Wm), ("tail", Wt)):
                Rh[nm] = {j: np.maximum(W[:-1].T @ Xte[j][sel, :] + W[-1][:, None], 0.0)
                          for j in Xte}
            mm = A0.m4a_of(Rte, Rh["mse"]); tt = A0.m4a_of(Rte, Rh["tail"])
            rows.append({"subject": s_star, "k": k, "a_mse": a_mse, "a_tail": a_tail,
                         "M4a_mse": float(mm["M4a"]), "M4a_tail": float(tt["M4a"]),
                         "M2_mse": float(mm["M2"]), "M2_tail": float(tt["M2"])})
        print(f"[fold {s_star:2d}] " + " ".join(
            f"k{r['k']}:{r['M4a_mse']:.3f}/{r['M4a_tail']:.3f}" for r in rows[-len(KS):])
            + f"  {time.time()-t0:.0f}s", flush=True)

    cell = {}
    for k in KS:
        sub = [r for r in rows if r["k"] == k]
        d = np.array([r["M4a_mse"] - r["M4a_tail"] for r in sub])
        cell[str(k)] = {
            "M4a_mse": float(np.mean([r["M4a_mse"] for r in sub])),
            "M4a_tail": float(np.mean([r["M4a_tail"] for r in sub])),
            "delta": float(d.mean()), "n_pos": int((d > 0).sum()), "n": len(sub),
            "M2_mse": float(np.mean([r["M2_mse"] for r in sub])),
            "M2_tail": float(np.mean([r["M2_tail"] for r in sub])),
            "same_alpha_frac": float(np.mean([r["a_mse"] == r["a_tail"] for r in sub]))}
    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "authorization": "G20-3 (TARS pilot)", "config": {
               "ks": KS, "alphas": ALPHAS, "inner_stride": STRIDE,
               "note": "内层尾部打分用 1/3 抽样帧；最终指标用全帧"},
           "cell": cell, "rows": rows, "elapsed_s": round(time.time() - t0, 1)}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k in KS:
        c = cell[str(k)]
        print(f"  k={k:>3} mse={c['M4a_mse']:.4f} tail={c['M4a_tail']:.4f} "
              f"Δ={c['delta']:+.4f} ({c['n_pos']}/{c['n']}) "
              f"M2 {c['M2_mse']:.4f}->{c['M2_tail']:.4f}", flush=True)
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

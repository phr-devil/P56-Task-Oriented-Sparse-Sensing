"""R20：AATS 改进之二——**按均方边际剪枝**（PMP）能否改善尾部风险？

动机：R20 的留一证据显示 hot|18 中有 **24.5%** 的单点移除会改善 M4a（reg|18 为 6.8%），
即 18 个"最热"的点里有净负贡献者。可部署的问题：能否只用**训练侧**信号把它们找出来？

做法（全部只用训练侧，不看测试）：
1. 训练侧闭式留出 SSD：`SSE(S) − SSE(S\\i)`，i 遍历当前集合；
2. 按该均方边际从"最不该留"（ΔSSE 最小/为负）依次移除 r ∈ {1,2,3} 个；
3. 在留出受试者上比较 `M4a(S)` 与 `M4a(S_r)`。

判据
- `P1` 若 r=1..3 中任一使 M4a 显著下降 ⇒ 剪枝有效，可作 AATS 组件；
- `P2` 若全部不降 ⇒ 均方边际与尾部边际**不同向**，剪枝不可用（与 TARS 同向的负结论）。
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
K0 = 18
RS = (1, 2, 3)


def fit(Aug, sel, alpha, XY, Sy):
    sel = np.asarray(sel, int)
    idx = np.append(sel, EC.DIM)
    G = Aug[np.ix_(idx, idx)].copy()
    B = np.zeros((len(idx), NREG)); B[:-1] = XY[sel, :]; B[-1] = Sy
    d = np.arange(G.shape[0]); G[d, d] += alpha
    return np.linalg.solve(G, B), G, B


def sse(G, B, W):
    return float(np.trace(W.T @ G @ W) - 2 * np.trace(W.T @ B))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "R20J_PRUNE.json"))
    a = ap.parse_args()
    t0 = time.time()
    act, region_pos, ns, na = EC.load_geom()
    ST = A0.build_stats(act, region_pos, ns, na, 1)
    G = EC.build_grams(); Gv, Nv = G["G_S0"], G["N_S0"]

    rows = []
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        tr = np.array(train)
        Aug = Gv[tr].sum(axis=0)
        chunks = EC.chunks_of(train, 5)
        Gch = [Gv[list(c)].sum(axis=0) for c in chunks]
        XYt = ST["XY_s"][tr].sum(axis=0); Syt = ST["Sy_s"][tr].sum(axis=0)
        h = ST["rec_mean"][tr].mean(axis=(0, 1)); h = h / h.max()

        Rt_by_act, X_by_act = {}, {}
        for j, xa, _ in EC.iter_subject(s_star, act):
            Rt_by_act[j] = P.region_mass(xa, region_pos)
            X_by_act[j] = np.asarray(xa, dtype=np.float64)

        def alpha_of(sel):
            best, ba = np.inf, ALPHAS[0]
            for al in ALPHAS:
                e = 0.0
                for ci in range(len(chunks)):
                    Ac = Aug - Gch[ci]
                    XYc = XYt - ST["XY_s"][chunks[ci]].sum(axis=0)
                    Syc = Syt - ST["Sy_s"][chunks[ci]].sum(axis=0)
                    W, Gc, Bc = fit(Ac, sel, al, XYc, Syc)
                    e += sse(Gc, Bc, W)
                if e < best:
                    best, ba = e, al
            return ba

        def ev(sel, al):
            W, _, _ = fit(Aug, sel, al, XYt, Syt)
            Rh = {j: np.maximum(W[:-1].T @ X_by_act[j][np.asarray(sel, int), :]
                                + W[-1][:, None], 0.0) for j in Rt_by_act}
            r = A0.m4a_of(Rt_by_act, Rh)
            return float(r["M4a"]), float(r["M2"]), Rh

        base = np.argsort(-h)[:K0]
        al0 = alpha_of(base)
        m0, m20, _ = ev(base, al0)
        rec = {"subject": s_star, "M4a": m0, "M2": m20, "alpha": al0}

        # 训练侧均方边际：ΔSSE(i) = SSE(S) − SSE(S\i)（用训练全量、同一 α）
        Wf, Gf, Bf = fit(Aug, base, al0, XYt, Syt)
        sse_full = sse(Gf, Bf, Wf)
        marg = {}
        for s_i in base:
            sb = np.array([x for x in base if x != s_i], int)
            W, Gc, Bc = fit(Aug, sb, al0, XYt, Syt)
            marg[int(s_i)] = sse(Gc, Bc, W) - sse_full   # >0 ⇒ 去掉后更差 ⇒ 有用
        order = sorted(marg, key=lambda z: marg[z])      # 最没用（ΔSSE 最小/负）在前
        rec["marg_min"] = float(min(marg.values()))
        rec["marg_n_negative"] = int(sum(v < 0 for v in marg.values()))
        for r in RS:
            sel = np.array([x for x in base if x not in set(order[:r])], int)
            al = alpha_of(sel)
            m1, m21, _ = ev(sel, al)
            rec[f"M4a_r{r}"] = m1; rec[f"M2_r{r}"] = m21; rec[f"dM4a_r{r}"] = m1 - m0
        rows.append(rec)
        print(f"[fold {s_star:2d}] base={m0:.4f} r1={rec['M4a_r1']:.4f} "
              f"r2={rec['M4a_r2']:.4f} r3={rec['M4a_r3']:.4f} "
              f"neg_marg={rec['marg_n_negative']}/{K0}  {time.time()-t0:.0f}s", flush=True)

    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "authorization": "G20-3b (mean-marginal pruning)", "k0": K0, "rows": rows}
    cell = {}
    for r in RS:
        d = np.array([x[f"dM4a_r{r}"] for x in rows])
        m2d = np.array([x[f"M2_r{r}"] - x["M2"] for x in rows])
        cell[f"r{r}"] = {"M4a": float(np.mean([x[f"M4a_r{r}"] for x in rows])),
                         "dM4a": float(d.mean()), "n_pos": int((d > 0).sum()), "n": len(d),
                         "dM2": float(m2d.mean())}
    out["cell"] = cell
    out["n_negative_marginal_mean"] = float(np.mean([x["marg_n_negative"] for x in rows]))
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in RS:
        c = cell[f"r{r}"]
        print(f"  r={r} M4a={c['M4a']:.4f} Δ={c['dM4a']:+.4f} ({c['n_pos']}/{c['n']}) "
              f"ΔM2={c['dM2']:+.4f}")
    print(f"  训练侧负边际点数（均值）: {out['n_negative_marginal_mean']:.2f}/{K0}")
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

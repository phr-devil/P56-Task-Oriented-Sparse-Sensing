"""R21 / 时空联合逆设计：风险是否可分解为 "布局项 + 采样项 x 布局权重"？

## 要检验的结构（这是本轮唯一的算法性命题）

延迟律 `m(tau) = m(0) + (1 - g(tau)) * Dinf` 里的两个量分别依赖不同东西：
- `m(0)` 与 `Dinf` 依赖**布局 S**（选哪些节点）；
- `g(tau)` 只依赖**过程的时间自相关**，与 S 无关（S 只决定"看哪一块皮肤"，不决定
  "皮肤多快变化"）。

若成立，则任意布局在任意采样间隔下的风险是**可分的**：

    m(S, T) = m(S, 0) + Dinf(S) * h(T),    h(T) = E_tau[1 - g(tau; T)]

`h(T)` 可由数据的时间自相关**独立算出**（与 S 无关，只需 T 的分布）。于是
"选点"与"选采样率"从两个耦合的搜索退化成一个**一维乘积项**：
布局只需报两个数 `m(S,0)` 与 `Dinf(S)`，采样策略只需报一个数 `h(T)`。

**可证伪的三条预测**：
1. `h(T)` 跨布局一致（同一 T 下，归一化后的风险增量 `(m(S,T)-m(S,0))/Dinf(S)` 与 S 无关）。
2. 布局排序随 T 变化：T 越大，`Dinf` 越重要 ⇒ 最优布局会移动；`Dinf(S)` 小的布局
   （节点冗余、覆盖集中）在大 T 下相对占优。
3. 给定容差 eps 与成本预算，最小 (k, T) 可由 `(m(S,0), Dinf(S), h(T))` 三元组直接查表。

## 反证条件（写死，跑之前定）

- 若预测 1 的跨布局偏离 > 15%（相对 `Dinf`），则"可分"不成立，逆设计退化为二维搜索。
- 若预测 2 的秩相关在 T 的整个范围上 > 0.95，则布局与 T 无关，"联合优化"没有内容。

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
import r19_a0 as A0            # noqa: E402
import r20_budget as B20       # noqa: E402

NREG = 18
K = P.K_BUDGET
HZ = 50.0
S0_RUN = ROOT / "_runs" / "PB_S0_20261123"
ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0)
LAGF = [0, 2, 5, 12, 25, 50, 120]
RAND_SEEDS = (7, 19, 31)


def _roll(x, d):
    return x if not d else (np.roll(x, d, axis=1) if x.ndim > 1 else np.roll(x, d))


def build(act, region_pos, ns, na, lags):
    nl = len(lags)
    YY_s = np.zeros((ns, NREG, NREG)); Sy_s = np.zeros((ns, NREG)); N_s = np.zeros(ns)
    XY = np.zeros((ns, nl, EC.DIM, NREG))
    rec_mean = np.zeros((ns, na, EC.DIM))
    rx = np.zeros((ns, nl, 3)); ry = np.zeros((ns, nl, 3))
    for s in range(ns):
        for j, xa, _ in EC.iter_subject(s, act):
            X = xa.astype(np.float64)
            n = X.shape[1]
            W = n - max(lags)
            if W < 60:
                continue
            Rt = P.region_mass(xa, region_pos)[:, :W]
            YY_s[s] += Rt @ Rt.T; Sy_s[s] += Rt.sum(axis=1); N_s[s] += W
            rec_mean[s, j] = np.maximum(xa, 0.0).mean(axis=1)
            X0 = X[:, :W]
            A0c = X0 - X0.mean(axis=1, keepdims=True)
            B0c = Rt - Rt.mean(axis=1, keepdims=True)
            for li, d in enumerate(lags):
                Xd = X[:, d:d + W]
                Rt_full = P.region_mass(xa, region_pos)
                Rd = Rt_full[:, d:d + W]
                XY[s, li] += Xd @ Rt.T
                Ad = Xd - Xd.mean(axis=1, keepdims=True)
                rx[s, li] += [(A0c * Ad).sum(), (A0c * A0c).sum(), (Ad * Ad).sum()]
                Bd = Rd - Rd.mean(axis=1, keepdims=True)
                ry[s, li] += [(B0c * Bd).sum(), (B0c * B0c).sum(), (Bd * Bd).sum()]
    return {"YY_s": YY_s, "Sy_s": Sy_s, "N_s": N_s, "XY": XY, "rec_mean": rec_mean,
            "rx": rx, "ry": ry}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "R21C_DESIGN.json"))
    a = ap.parse_args()
    t0 = time.time()
    act, region_pos, ns, na = EC.load_geom()
    saved = json.loads((S0_RUN / "folds.json").read_text(encoding="utf-8"))
    nl = len(LAGF)
    print(f"[geom] ns={ns} na={na} lags={LAGF}", flush=True)
    ST = build(act, region_pos, ns, na, LAGF)
    print(f"[data] {int(ST['N_s'].sum())} frames {time.time()-t0:.0f}s", flush=True)

    G = EC.build_grams(); Gv, Nv = G["G_S0"], G["N_S0"]

    KS = (8, 18, 36)
    per_subj = []
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        tr = np.array(train)
        Aug = Gv[tr].sum(axis=0)
        h = ST["rec_mean"][tr].mean(axis=(0, 1)); h = h / float(h.mean())
        # 布局：热 k / 覆盖轮转 k / QR 辨识最优 18 / 随机（3 种子）
        lays = {}
        for k in KS:
            lays[f"hot{k}"] = B20.lay_hotk(h, k)
            lays[f"reg{k}"] = B20.lay_regk(h, region_pos, k)
        lays["dopt18"] = np.asarray(EC.greedy_dopt(Aug[:EC.DIM, :EC.DIM], K), dtype=int)
        rng = np.random.default_rng(0)
        for sd in RAND_SEEDS:
            lays[f"rand18s{sd}"] = np.sort(rng.choice(EC.DIM, K, replace=False))

        Rt_by_act, X_by_act = {}, {}
        for j, xa, _ in EC.iter_subject(s_star, act):
            X = xa.astype(np.float64)
            W = X.shape[1] - max(LAGF)
            if W < 60:
                continue
            Rt_by_act[j] = P.region_mass(xa, region_pos)[:, :W]
            X_by_act[j] = X
        row = {"subject": s_star}
        for name, sel in lays.items():
            sel = np.asarray(sel, dtype=int)
            Aug_s = Aug
            alpha3, _, _ = EC.select_hyper(
                Aug_s, np.array([Gv[c].sum(axis=0) for c in EC.chunks_of(train, 5)]),
                sel, [int(Nv[c].sum()) for c in EC.chunks_of(train, 5)],
                ALPHAS, mode="alpha", penalize_intercept=True)
            Wb = EC.fit_from_gram(Aug_s, sel, alpha3, penalize_intercept=True)
            for li, d in enumerate(LAGF):
                Rh = {j: P.region_mass(EC.predict(Wb, sel,
                                                  X_by_act[j][:, d:d + Rt_by_act[j].shape[1]]),
                                       region_pos) for j in Rt_by_act}
                row[f"{name}|{li}"] = float(A0.m4a_of(Rt_by_act, Rh)["M4a"])
        per_subj.append(row)
        kk = f"hot18|{nl-1}"
        print(f"[fold {s_star:2d}] hot18 L0={row['hot18|0']:.4f} Lmax={row[kk]:.4f} "
              f"hot8 L0={row['hot8|0']:.4f} reg36 L0={row['reg36|0']:.4f} "
              f"{time.time()-t0:.0f}s", flush=True)

    names = [k for k in per_subj[0] if k != "subject"]
    lays = sorted({k.split("|")[0] for k in names})
    agg = {L: [float(np.mean([r[f"{L}|{li}"] for r in per_subj])) for li in range(nl)]
           for L in lays}

    # 逐 lag 的公共 g（受试者等权的合并相关）
    rxs = [float(np.mean(ST["rx"][:, li, 0] / np.maximum(
        np.sqrt(ST["rx"][:, li, 1] * ST["rx"][:, li, 2]), 1e-30))) for li in range(nl)]
    rys = [float(np.mean(ST["ry"][:, li, 0] / np.maximum(
        np.sqrt(ST["ry"][:, li, 1] * ST["ry"][:, li, 2]), 1e-30))) for li in range(nl)]
    gs = [float(np.sqrt(max(x, 0) * max(y, 0))) for x, y in zip(rxs, rys)]

    # 逐布局拟合 (m0, Dinf)
    fit = {}
    x = 1.0 - np.asarray(gs, float)
    for L in lays:
        m = np.asarray(agg[L], float)
        m0 = float(m[0])
        c = np.arange(nl) > 0
        D = float((x[c] @ (m[c] - m0)) / max(x[c] @ x[c], 1e-30))
        pred = m0 + x * D
        fit[L] = {"m0": m0, "Dinf": D, "r2": float(
            1 - ((m - pred) ** 2).sum() / max(((m - m.mean()) ** 2).sum(), 1e-30)),
            "resid": [float(v) for v in (m - pred)],
            "curve": [float(v) for v in m]}

    # 预测 1：归一化增量跨布局是否一致
    dev = {}
    for L in lays:
        c = np.arange(nl) > 0
        hS = (np.asarray(agg[L], float)[c] - fit[L]["m0"]) / max(fit[L]["Dinf"], 1e-30)
        dev[L] = [float(v) for v in hS]
    hmean = np.mean([dev[L] for L in lays], axis=0)
    spread = {L: float(np.max(np.abs(np.asarray(dev[L]) - hmean))
                       / max(np.max(np.abs(hmean)), 1e-30)) for L in lays}

    # 预测 2：布局排序随 T 的变化（kendall tau vs T=0 排序）
    ranks = {}
    base = np.argsort(np.asarray(agg[lays[0]], float))
    order0 = [lays[i] for i in np.argsort([agg[L][0] for L in lays])]
    for li in range(nl):
        order = [L for L in sorted(lays, key=lambda L: agg[L][li])]
        ranks[li] = order
    def kendall(a, b):
        n = len(a); s = 0
        pos = {v: i for i, v in enumerate(b)}
        for i in range(n):
            for j in range(i + 1, n):
                s += 1 if (a[i] < a[j]) == (pos[a[i]] < pos[a[j]]) else -1
        return s / (n * (n - 1) / 2)
    tau = [float(kendall(ranks[0], ranks[li])) for li in range(nl)]

    # 预测 3：逆设计表（给定 T 的 h，反解最小 k）
    hT = {f"{int(s*1000)}ms": float(1.0 - gg) for s, gg in
          zip([l / HZ for l in LAGF], gs)}

    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "authorization": "G21 范围内的本地 CPU 拟合与设计分析（作者 R21 指令第 3/5 条）",
           "config": {"lag_frames": LAGF, "lag_s": [l / HZ for l in LAGF],
                      "k_grid": list(KS), "layouts": lays, "cv": f"LOSO {ns}",
                      "alpha": "逐折内层 5 折选，全 lag 固定",
                      "predeclared_refutation": {
                          "sep_dev_gt_15pct": "可分不成立，逆设计退化为二维搜索",
                          "tau_gt_0.95_all_T": "布局与 T 无关，联合优化无内容"}},
           "g": gs, "rho_x": rxs, "rho_y": rys, "h_of_T": hT,
           "curves": agg, "fits": fit, "normalized_increment": dev,
           "spread_vs_mean": spread,
           "order_by_lag": {str(li): ranks[li] for li in range(nl)},
           "kendall_vs_T0": tau,
           "per_subject": per_subj,
           "elapsed_s": round(time.time() - t0, 1)}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

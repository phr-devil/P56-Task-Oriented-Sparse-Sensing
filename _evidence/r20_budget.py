"""R20：代表性预算实验（k = 4/8/18/36 + 密集曲线）与四个充分性轴。

问题：传感器数量增加，究竟改善**观测充分性**（多久能看到信号）、**测量充分性**
（每次看到多少质量）、**辨识充分性**（k 个读数能确定多少未测部分），还是**功能恢复
风险**（CVaR 尾部）？R18C 只测了"质量捕获"一个轴，且没回答"风险是否随 k 单调"。

四个轴：
- `obs`   = P(至少一个选点 sensel 读数 > 0)               观测充分性
- `cap`   = 选点所覆盖区的质量 / 全区质量                   测量充分性
- `ident` = 1 − SSE(用选点重建**未选** sensel)/SSE0        辨识充分性（闭式，仅用 Gram）
- `risk`  = `M4a`（ACT-EQ + 区内 18 区等权 CVaR₉₀）         功能恢复风险

**模型必须与 R19 的 B4 同一方程**：输入 = 选点读数（含截距），目标 = 18 区质量。
设计 Gram 取自 361×361 的 `Aug`，但**目标侧交叉矩 `Xᵀy` 必须来自流式统计**——
直接取 `Aug[:k,:18]` 等于把前 18 个 sensel 当目标（首版的方向性错误，指标会静默
退化到 ~0.196，且不报错）。

四条选点规则（只用训练侧热度/协方差）：`hotk` / `regk`（k=18 逐位等于 `region1`）/
`doptk`（贪心主元）/ `randk`（3 固定种子）。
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
K_REQ = (4, 8, 18, 36)
K_DENSE = (1, 2, 3, 4, 6, 8, 12, 18, 24, 30, 36, 48, 60, 90, 120)
RAND_SEEDS = (7, 19, 31)
S2R = None


def lay_hotk(h, k):
    return np.argsort(-h)[:k]


def lay_regk(h, region_pos, k):
    order = [np.argsort(-h[r]) for r in region_pos]
    rh = np.array([h[r].max() for r in region_pos])
    rank = np.argsort(-rh)
    cnt = np.zeros(len(region_pos), dtype=int)
    sel = []
    while len(sel) < k:
        for r in rank:
            if len(sel) >= k:
                break
            if cnt[r] < len(order[r]):
                sel.append(int(region_pos[r][order[r][cnt[r]]])); cnt[r] += 1
    return np.array(sel)


def design(Aug, sel):
    idx = np.append(np.asarray(sel, int), EC.DIM)
    return Aug[np.ix_(idx, idx)]


def cross(sel, XY, Sy):
    B = np.zeros((len(sel) + 1, NREG))
    B[:-1] = XY[np.asarray(sel, int), :]
    B[-1] = Sy
    return B


def fit(G, B, alpha):
    Gf = G.copy(); d = np.arange(Gf.shape[0]); Gf[d, d] += alpha
    return np.linalg.solve(Gf, B)


def cv_alpha(Aug, Ach, sel, XY, Sy, XYch, Sych):
    G = design(Aug, sel); B = cross(sel, XY, Sy)
    Gch = [design(x, sel) for x in Ach]
    Bch = [cross(sel, xy, sy) for xy, sy in zip(XYch, Sych)]
    best, ba = np.inf, ALPHAS[0]
    for al in ALPHAS:
        e = 0.0
        for h in range(len(Ach)):
            W = fit(G - Gch[h], B - Bch[h], al)
            e += float(np.trace(W.T @ Gch[h] @ W) - 2 * np.trace(W.T @ Bch[h]))
        if e < best:
            best, ba = e, al
    return ba


def ident_field(Aug, sel):
    sel = np.asarray(sel, int)
    un = np.setdiff1d(np.arange(EC.DIM), sel)
    if un.size == 0:
        return 1.0
    Gss = Aug[np.ix_(sel, sel)].copy()
    d = np.arange(Gss.shape[0])
    Gss[d, d] += 1e-6 * max(float(np.trace(Gss)) / max(len(sel), 1), 1e-9)
    diag_u = Aug[np.ix_(un, un)][np.diag_indices(un.size)]
    Bsu = Aug[np.ix_(sel, un)]
    sse = float(np.sum(diag_u - np.sum(Bsu * np.linalg.solve(Gss, Bsu), axis=0)))
    N = float(Aug[EC.DIM, EC.DIM])
    mu = Aug[EC.DIM, un] / max(N, 1.0)
    sse0 = float(np.sum(diag_u - N * mu * mu))
    return float(1.0 - sse / max(sse0, 1e-12))


def mass_stats(Rt_by_act, Xa_by_act, sel):
    sel = np.asarray(sel, int)
    regs = np.unique(S2R[sel])
    n_obs = n_tot = 0
    cap_num = cap_den = 0.0
    for j in Rt_by_act:
        Rt = Rt_by_act[j]; X = Xa_by_act[j]
        tot = Rt.sum(axis=0); ok = tot > 0
        n_obs += int((X[sel, :] > 0).any(axis=0).sum()); n_tot += X.shape[1]
        cap_num += float(Rt[np.ix_(regs, np.where(ok)[0])].sum())
        cap_den += float(tot[ok].sum())
    return (n_obs / max(n_tot, 1)), (cap_num / max(cap_den, 1e-12))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "R20B_BUDGET.json"))
    a = ap.parse_args()
    global S2R
    t0 = time.time()

    act, region_pos, ns, na = EC.load_geom()
    S2R = np.zeros(EC.DIM, dtype=int)
    for r, pos in enumerate(region_pos):
        S2R[np.asarray(pos, int)] = r
    saved = json.loads((S0_RUN / "folds.json").read_text(encoding="utf-8"))
    G = EC.build_grams(); Gv, Nv = G["G_S0"], G["N_S0"]

    print("[data] 流式统计（XY/Sy/YY + 训练侧热度）…", flush=True)
    ST = A0.build_stats(act, region_pos, ns, na, 1)
    print(f"[data] {int(ST['N_s'].sum())} frames  {time.time()-t0:.0f}s", flush=True)

    rows = {f"{r}|{k}": [] for r in ("hot", "reg", "dopt", "rand") for k in K_DENSE}
    loo_rec = []
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        tr = np.array(train)
        Aug = Gv[tr].sum(axis=0)
        chunks = EC.chunks_of(train, 5)
        Ach = [Gv[c].sum(axis=0) for c in chunks]
        XY = ST["XY_s"][tr].sum(axis=0); Sy = ST["Sy_s"][tr].sum(axis=0)
        XYch = [ST["XY_s"][c].sum(axis=0) for c in chunks]
        Sych = [ST["Sy_s"][c].sum(axis=0) for c in chunks]

        h = ST["rec_mean"][tr].mean(axis=(0, 1)); h = h / float(h.mean())
        Dopt = EC.greedy_dopt(Aug[:EC.DIM, :EC.DIM], max(K_REQ))

        Rt_by_act, Xa_by_act = {}, {}
        for j, xa, _ in EC.iter_subject(s_star, act):
            Rt_by_act[j] = P.region_mass(xa, region_pos)
            Xa_by_act[j] = np.asarray(xa, dtype=np.float64)

        for rule in ("hot", "reg", "dopt", "rand"):
            for k in K_DENSE:
                if rule == "dopt" and k > len(Dopt):
                    continue
                if rule == "rand":
                    sels = [np.random.default_rng(sd * 1000 + k).choice(EC.DIM, k, replace=False)
                            for sd in RAND_SEEDS]
                elif rule == "hot":
                    sels = [lay_hotk(h, k)]
                elif rule == "reg":
                    sels = [lay_regk(h, region_pos, k)]
                else:
                    sels = [Dopt[:k]]
                m4, ob, cp, idf = [], [], [], []
                for sel in sels:
                    al = cv_alpha(Aug, Ach, sel, XY, Sy, XYch, Sych)
                    W = fit(design(Aug, sel), cross(sel, XY, Sy), al)
                    Rh = {j: np.maximum(W[:-1].T @ Xa_by_act[j][np.asarray(sel, int), :]
                                        + W[-1][:, None], 0.0) for j in Rt_by_act}
                    m4.append(float(A0.m4a_of(Rt_by_act, Rh)["M4a"]))
                    o, c = mass_stats(Rt_by_act, Xa_by_act, sel)
                    ob.append(o); cp.append(c); idf.append(ident_field(Aug, sel))
                rows[f"{rule}|{k}"].append({
                    "subject": s_star, "M4a": float(np.mean(m4)),
                    "M4a_seed_sd": float(np.std(m4, ddof=1)) if len(m4) > 1 else 0.0,
                    "obs": float(np.mean(ob)), "cap": float(np.mean(cp)),
                    "ident": float(np.mean(idf))})

        for rule in ("hot", "reg"):
            for k in (18, 36):
                base = lay_hotk(h, k) if rule == "hot" else lay_regk(h, region_pos, k)
                al0 = cv_alpha(Aug, Ach, base, XY, Sy, XYch, Sych)
                W0 = fit(design(Aug, base), cross(base, XY, Sy), al0)
                Rh0 = {j: np.maximum(W0[:-1].T @ Xa_by_act[j][base, :] + W0[-1][:, None], 0.0)
                       for j in Rt_by_act}
                m0 = float(A0.m4a_of(Rt_by_act, Rh0)["M4a"])
                share = {int(sv): float(sum(Rt_by_act[j][S2R[sv], :].sum() for j in Rt_by_act))
                         for sv in base}
                tot = float(sum(Rt_by_act[j].sum() for j in Rt_by_act))
                for s_drop in base:
                    sb = np.array([x for x in base if x != s_drop], dtype=int)
                    al = cv_alpha(Aug, Ach, sb, XY, Sy, XYch, Sych)
                    W = fit(design(Aug, sb), cross(sb, XY, Sy), al)
                    Rh = {j: np.maximum(W[:-1].T @ Xa_by_act[j][sb, :] + W[-1][:, None], 0.0)
                          for j in Rt_by_act}
                    loo_rec.append({"subject": s_star, "rule": rule, "k": k,
                                    "sensel": int(s_drop),
                                    "dM4a_drop": float(A0.m4a_of(Rt_by_act, Rh)["M4a"]) - m0,
                                    "share": share[int(s_drop)] / max(tot, 1e-12)})
        print(f"[fold {s_star:2d}] hot4={rows['hot|4'][-1]['M4a']:.4f} "
              f"hot18={rows['hot|18'][-1]['M4a']:.4f} reg18={rows['reg|18'][-1]['M4a']:.4f} "
              f"hot36={rows['hot|36'][-1]['M4a']:.4f} {time.time()-t0:.0f}s", flush=True)

    summ = {}
    for key, lst in rows.items():
        if not lst:
            continue
        summ[key] = {f: {"mean": float(np.mean([r[f] for r in lst])),
                         "sd": float(np.std([r[f] for r in lst], ddof=1))}
                     for f in ("M4a", "obs", "cap", "ident")}

    loo_sum = {}
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    for rule in ("hot", "reg"):
        for k in (18, 36):
            sub = [r for r in loo_rec if r["rule"] == rule and r["k"] == k]
            if not sub:
                continue
            dm = np.array([r["dM4a_drop"] for r in sub])
            sh = np.array([r["share"] for r in sub])
            loo_sum[f"{rule}|{k}"] = {
                "n": len(sub), "mean_drop": float(dm.mean()),
                "median_drop": float(np.median(dm)),
                "frac_drop_worse": float((dm > 0).mean()),
                "spearman_share_vs_drop": float(np.corrcoef(rk(dm), rk(sh))[0, 1])
                if dm.std() > 0 and sh.std() > 0 else None}

    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "authorization": "G20-1 (budget scan k in {4,8,18,36} + dense curve)",
           "config": {"k_req": K_REQ, "k_dense": K_DENSE,
                      "rules": ["hot", "reg", "dopt", "rand"], "rand_seeds": RAND_SEEDS,
                      "cv": f"LOSO {ns}", "model": "direct ridge 18-region (B4 equation)",
                      "alpha_grid": ALPHAS,
                      "note": "regk@18 逐位等于 region1，可与 R19 的 B4|region1 对锚"},
           "table": summ, "per_subject": rows, "loo_summary": loo_sum,
           "loo": loo_rec, "elapsed_s": round(time.time() - t0, 1)}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

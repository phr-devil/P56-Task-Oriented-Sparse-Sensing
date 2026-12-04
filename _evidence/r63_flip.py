# -*- coding: utf-8 -*-
"""R63-A | 结构先验何时由"辅助"转为"干扰"：可观测性的定量条件

问题：R62 发现"去掉运动链"在 k≥10 反而更好（−1.1%~−3.3%），而 k=1 保留链条有 1.4% 好处。
本脚本把这条单折观察升级为**受控的定量关系**：

  把链门控带来的逐关节误差变化 Δ%（gchain vs 主配置）回归到该关节的**软覆盖率** cov
  （cov = 该关节注意力落在已读区域上的质量，由读出掩码决定，随预算单调升），
  并显式控制 **关节类型**（关节固定效应）与 **姿态/受试者**（受试者固定效应），
  避免"远端关节本来就更难 + 远端关节覆盖率更低"这类混淆。

产出：
  - Δ% 对 cov 的偏效应（含 95% CI，受试者级 cluster bootstrap）
  - 符号翻转的临界覆盖率 cov*
  - 远端 vs 近端、已覆盖 vs 未覆盖的分层表
  - 单调性检查：Δ% 是否随 cov 单调降（若是，则"链强度应随可观测性衰减"得到直接支持）
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
import r63_japi3 as J3  # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KS = [1, 2, 4, 10, 20, 36, 72]
DISTAL = set(J3.DIRJ)


def pk(z, k):
    for key in ("pk%d" % k, "p%d" % k, "k%d" % k):
        if key in z.files:
            return z[key].astype(np.float64)
    return None


def measure_cov(ds, tr, te, meanE, tag, threads=4):
    """逐关节软覆盖率 (7,14)：模型在 center 布局下 cov 的均值。"""
    torch.set_num_threads(threads)
    prior = torch.from_numpy(J3.build_prior(ds, tr))
    net = J3.JAPI(w=32, ablate="ionly", rgrid=3)
    sd = torch.load(os.path.join(DEST, "JAPI3_%s.pt" % tag), map_location="cpu")
    net.load_state_dict(sd, strict=False)
    net.refine = False
    net.eval()
    out = np.zeros((len(KS), J3.NJ), np.float32)
    for i, k in enumerate(KS):
        x, rr, _, _ = J3.make_batch(ds, te[:512], k / 72.0, "center",
                                    np.random.RandomState(0), meanE)
        with torch.no_grad():
            tok, g, _ = net.trunk(x)
            att = torch.einsum("bnd,kd->bkn", tok, net.q) / (net.d ** 0.5)
            att = att + net.lb[None] + net.kq[None, :, 0:1] * rr[:, None, :]
            aw = torch.softmax(att, -1)
            cov = torch.einsum("bkn,bn->bk", aw, rr)
        out[i] = cov.mean(0).numpy()
    return out


def per_cell_errors(ds, files, k):
    """返回 dict[(fold, subject)] -> (14,) 逐关节平均误差（该预算）。"""
    rows = {}
    for f, path in files.items():
        z = np.load(path)
        te = z["te"]
        P = pk(z, k)
        gt, vis = ds.J[te], ds.V[te]
        e = np.linalg.norm(P - gt, axis=-1)                 # (n,14)
        sub = np.asarray(ds.sid)[te]
        for s in np.unique(sub):
            m = sub == s
            rows[(f, int(s))] = np.nanmean(e[m], axis=0)
    return rows


def fit_ols(y, X, w=None):
    w = np.ones(len(y)) if w is None else w
    Xw = X * np.sqrt(w)[:, None]
    yw = y * np.sqrt(w)
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    pred = X @ beta
    ss_res = float(np.sum(w * (y - pred) ** 2))
    ss_tot = float(np.sum(w * (y - np.average(y, weights=w)) ** 2))
    return beta, 1 - ss_res / max(ss_tot, 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alt", default="gchain", choices=["gchain", "gchain_o", "nochain"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    ds = L.Data()
    folds = ds.folds(5, 0)
    tr0, te0 = folds[0]
    meanE = SP.region_energy(ds.P[tr0]).mean(0)
    cov = measure_cov(ds, tr0, te0, meanE, "m_f0s0", a.threads)
    print("cov per joint (rows=k, cols=joints):")
    for i, k in enumerate(KS):
        print("  k=%-3d" % k, " ".join("%.2f" % v for v in cov[i]))

    main_files, alt_files = {}, {}
    for f in range(5):
        pm = os.path.join(DEST, "pred_m_f%ds0.npz" % f)
        if not os.path.exists(pm):
            continue
        if a.alt == "gchain":
            pa = os.path.join(DEST, "pred_a_gchain_f%d.npz" % f)
        elif a.alt == "gchain_o":
            pa = os.path.join(DEST, "pred_go_f%d.npz" % f)
        else:
            pa = os.path.join(DEST, "pred_a_nochain.npz") if f == 0 else ""
        if not pa or not os.path.exists(pa):
            continue
        main_files[f] = pm
        alt_files[f] = pa
    print("folds with both preds:", sorted(main_files))

    # ---- 逐 (fold, subject, joint, k) 的相对变化 ----
    rec = []          # (y=delta_pct, cov, joint, subject, fold, k)
    for k in KS:
        em = per_cell_errors(ds, main_files, k)
        ea = per_cell_errors(ds, alt_files, k)
        for key in em:
            if key not in ea:
                continue
            f, s = key
            for j in range(J3.NJ):
                if not np.isfinite(em[key][j]) or em[key][j] <= 0:
                    continue
                rec.append(((ea[key][j] / em[key][j] - 1) * 100, float(cov[KS.index(k), j]),
                            j, s, f, k))
    rec = np.array(rec, dtype=object)
    y = np.array([r[0] for r in rec], float)
    c = np.array([r[1] for r in rec], float)
    jj = np.array([r[2] for r in rec], int)
    ss = np.array([r[3] for r in rec], int)
    kk = np.array([r[5] for r in rec], int)
    print("n cells:", len(y))

    # ---- 受控回归：Δ% ~ cov + 关节FE + 受试者FE ----
    sj = np.unique(ss)
    s_idx = {v: i for i, v in enumerate(sj)}
    X = [np.ones(len(y)), c]
    for j in range(1, J3.NJ):
        X.append((jj == j).astype(float))
    for s in sj[1:]:
        X.append((ss == s).astype(float))
    X = np.stack(X, 1)
    beta, r2 = fit_ols(y, X)
    slope = float(beta[1])
    print("OLS Δ%% = %.3f + %.3f*cov  (+ joint/subject FE)   R2=%.3f" % (beta[0], slope, r2))

    # 受试者级 cluster bootstrap（只重抽受试者，保留关节×预算结构）
    rng = np.random.RandomState(0)
    sl = []
    for _ in range(a.boot):
        pick = rng.choice(sj, len(sj), replace=True)
        idx = np.concatenate([np.where(ss == s)[0] for s in pick])
        b, _ = fit_ols(y[idx], X[idx])
        sl.append(float(b[1]))
    sl = np.array(sl)
    ci = [float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))]
    print("slope %.3f  95%% CI [%.3f, %.3f]  P(slope<0)=%.3f"
          % (slope, ci[0], ci[1], float((sl < 0).mean())))

    # ---- 分箱表：按 cov 十分位 ----
    qs = np.quantile(c, np.linspace(0, 1, 6))
    bins = []
    for i in range(5):
        m = (c >= qs[i]) & (c <= qs[i + 1] if i == 4 else c < qs[i + 1])
        if m.sum() < 10:
            continue
        bins.append({"cov_lo": float(qs[i]), "cov_hi": float(qs[i + 1]),
                     "n": int(m.sum()), "delta_pct": float(y[m].mean()),
                     "sd": float(y[m].std())})
        print("  cov [%.2f,%.2f) n=%-5d Δ%%=%+.2f (sd %.2f)"
              % (qs[i], qs[i + 1], m.sum(), y[m].mean(), y[m].std()))

    # ---- 聚合到 (关节, 预算) 单元：降噪后重做一次 ----
    from collections import defaultdict
    agg = defaultdict(list)
    for i in range(len(y)):
        agg[(int(jj[i]), int(kk[i]))].append(float(y[i]))
    Jl, Kl, Cv, Dv, Nn = [], [], [], [], []
    for (j, k), vs in agg.items():
        Jl.append(j); Kl.append(k); Cv.append(float(cov[KS.index(k), j]))
        Dv.append(float(np.mean(vs))); Nn.append(len(vs))
    Jl, Kl = np.array(Jl), np.array(Kl)
    Cv, Dv, Nn = np.array(Cv), np.array(Dv), np.array(Nn)
    X2 = [np.ones(len(Dv)), Cv]
    for j in range(1, J3.NJ):
        X2.append((Jl == j).astype(float))
    X2 = np.stack(X2, 1)
    b2, r22 = fit_ols(Dv, X2, Nn)
    # Spearman(cov, Δ) 在 (关节×预算) 单元上
    def spearman(u, v):
        ru = np.argsort(np.argsort(u)).astype(float)
        rv = np.argsort(np.argsort(v)).astype(float)
        return float(np.corrcoef(ru, rv)[0, 1])
    rho = spearman(Cv, Dv)
    print("AGG: n_units=%d  Δ%%=%.3f%+.3f*cov  R2=%.3f  Spearman rho=%.3f"
          % (len(Dv), b2[0], b2[1], r22, rho))
    agg_tab = {}
    for k in KS:
        m = Kl == k
        if m.any():
            agg_tab["k%d" % k] = {"cov_mean": float(Cv[m].mean()),
                                  "delta_pct": float(np.average(Dv[m], weights=Nn[m]))}
            print("  k=%-3d cov %.2f  Δ%%(agg) %+.2f" % (k, Cv[m].mean(),
                                                          np.average(Dv[m], weights=Nn[m])))

    # ---- 分层：远端/近端、按 k ----
    strat = {}
    for k in KS:
        m = kk == k
        if not m.any():
            continue
        md = np.array([j in DISTAL for j in jj])
        strat["k%d" % k] = {
            "all": float(y[m].mean()), "distal": float(y[m & md].mean()),
            "proximal": float(y[m & ~md].mean()),
            "cov_mean": float(c[m].mean()),
            "fraction_improved": float((y[m] < 0).mean())}

    res = {"alt": a.alt, "n_cells": int(len(y)), "folds": sorted(main_files),
           "cov_by_k_joint": {("k%d" % k): [round(float(v), 3) for v in cov[i]]
                              for i, k in enumerate(KS)},
           "cov_joint_mean": {J3.JN[j]: round(float(c[jj == j].mean()), 3) for j in range(J3.NJ)},
           "ols_slope_per_unit_cov": slope, "ols_slope_ci95": ci,
           "ols_intercept": float(beta[0]), "ols_r2": r2,
           "prob_slope_negative": float((sl < 0).mean()),
           "sign_flip_cov": float(-beta[0] / slope) if slope != 0 else None,
           "bins": bins, "by_k": strat,
           "agg": {"n_units": int(len(Dv)), "slope": float(b2[1]), "intercept": float(b2[0]),
                   "r2": r22, "spearman_cov_delta": rho, "by_k": agg_tab}}
    with open(os.path.join(DEST, "FLIP_%s.json" % a.alt), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved FLIP_%s.json" % a.alt)


if __name__ == "__main__":
    main()

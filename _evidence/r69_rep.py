# -*- coding: utf-8 -*-
r"""R69 · T4-b 设计侧的 4 重内层复现 → 选择噪声与集成收缩（零新算力）。

设计侧 `JAPI3_sn_f{F}i{j}` 的 4 个内层模型各自只评估**互不相交**的受试者组
（21/20/20/20，本脚本实证），因此 E69 落盘的逐受试者误差可以按受试者归属
拆成 4 个**独立复现**的设计侧统计量。这给出：
  * 候选级噪声的**直接估计**（模型间方差），而不是用受试者内标准误代理；
  * 一个"先平均再惩罚"的集成选择器 ens(λ)：argmin [ mean_j W_j + λ·se_between ]。

对每个 k：报 greedy / mean / ens(λ) 的评估侧配对效应、TOST、MDD、
以及"模型间噪声 / 候选间散布"的比值（噪声地板）。
输出 REP69.json。
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r56_lib as L                 # noqa: E402
import r65_layout as LY             # noqa: E402
import r68_lib as B                 # noqa: E402
import r69_lib as K                 # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KS = ["k4", "k6", "k8", "k12", "k16"]
PERT = ["sh+1_+0", "sh-1_+0", "sh+0_+1", "sh+0_-1", "nz0.20"]
LAMS = [0.0, 0.5, 1.0, 2.0, 4.0]
TAU = 0.25
IFR = 400


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_e():
    out = {}
    for n in sorted(os.listdir(DEST)):
        if n.startswith("E69_f") and n.endswith(".json") and re.search(r"_f\d+\.json$", n):
            out[int(re.search(r"_f(\d+)\.json$", n).group(1))] = jl(os.path.join(DEST, n))
    return out


def subj_group(F, ds, nsub_expected=None):
    """返回与 Side.usid 同序的 inner-model 归属数组。"""
    grp = K.inner_groups(ds, F)
    tr, te = ds.folds(5, 0)[F]
    idxs = []
    for j, (itr, ite) in enumerate(grp):
        idx = ite
        if len(idx) > IFR:
            idx = LY.spread(idx, IFR)
        idxs.append(idx)
    allidx = np.concatenate(idxs)
    usid = np.unique(ds.sid[allidx])
    owner = {}
    for j, idx in enumerate(idxs):
        for s in np.unique(ds.sid[idx]):
            owner[int(s)] = j
    return np.array([owner[int(s)] for s in usid], int), usid


def vec(blk, cond):
    return np.array([np.nan if x is None else x for x in blk[cond]["per_sub"]], float)


def psub_worst(blk):
    M = np.vstack([vec(blk, c) for c in PERT if c in blk])
    return np.nanmax(M, 0)


def psub_mean(blk):
    M = np.vstack([vec(blk, c) for c in PERT if c in blk])
    return np.nanmean(M, 0)


def boot_ci(d, nboot=4000, seed=11):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return float("nan"), float("nan"), float("nan")
    rs = np.random.RandomState(seed)
    m = rs.choice(d, size=(nboot, len(d)), replace=True).mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_q(d, q=(5, 95), nboot=4000, seed=11):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    rs = np.random.RandomState(seed)
    m = rs.choice(d, size=(nboot, len(d)), replace=True).mean(1)
    return float(np.percentile(m, q[0])), float(np.percentile(m, q[1]))


def main():
    E = load_e()
    if not E:
        print("E69 未就绪")
        return
    ds = L.Data()
    own = {}
    for F in E:
        own[F], _ = subj_group(F, ds)

    out = {"tau": TAU, "lams": LAMS, "k": {}, "noise_floor": {}}

    for ktag in KS:
        rule, nf = {}, []
        for F in sorted(E):
            if ktag not in E[F]["k"]:
                continue
            full = E[F]["k"][ktag]["full"]
            g = own[F]
            jn = len(np.unique(g))
            # 每候选：4 个复现的 W（逐受试者最差的组内均值）
            Rw, Rm = [], []
            for c in full:
                w = psub_worst(c["D"])
                m = psub_mean(c["D"])
                Rw.append([float(np.nanmean(w[g == j])) for j in range(jn)])
                Rm.append([float(np.nanmean(m[g == j])) for j in range(jn)])
            Rw = np.array(Rw)
            Rm = np.array(Rm)
            Wm = Rw.mean(1)
            Wse = Rw.std(1, ddof=1) / np.sqrt(jn)
            Mm = Rm.mean(1)
            Mse = Rm.std(1, ddof=1) / np.sqrt(jn)
            Dn = np.array([c["D"]["nom"]["err"] for c in full])
            cls = np.where(Dn <= Dn.min() + TAU)[0]
            if len(cls) < 2:
                cls = np.argsort(Dn)[:2]
            i_nom = int(np.argmin(Dn))
            tw_nom = psub_worst(full[i_nom]["T"])
            tm_nom = psub_mean(full[i_nom]["T"])

            # 噪声地板：类内候选间散布 vs 复现标准误
            nf.append({"fold": F,
                       "spread_W": float(Wm[cls].max() - Wm[cls].min()),
                       "se_between_med": float(np.median(Wse[cls])),
                       "se_between_max": float(Wse[cls].max()),
                       "frac_se_over_spread": float(np.median(Wse[cls]) /
                                                    max(1e-9, Wm[cls].max() - Wm[cls].min())),
                       "n_class": int(len(cls))})

            cands = {"greedy": int(cls[np.argmin(Wm[cls])]),
                     "mean": int(cls[np.argmin(Mm[cls])])}
            for lam in LAMS:
                cands["ens%.1f" % lam] = int(cls[np.argmin((Wm + lam * Wse)[cls])])
                cands["ensm%.1f" % lam] = int(cls[np.argmin((Mm + lam * Mse)[cls])])

            for nm, i in cands.items():
                d_w = psub_worst(full[i]["T"]) - tw_nom
                d_m = psub_mean(full[i]["T"]) - tm_nom
                rule.setdefault(nm, []).append({
                    "fold": F, "idx": i, "is_nomopt": bool(i == i_nom),
                    "W_D": float(Wm[i]), "W_T": float(np.nanmean(psub_worst(full[i]["T"]))),
                    "d_worst": d_w.tolist(), "d_mean": d_m.tolist(),
                    "rep_spread": float(Rw[i].max() - Rw[i].min()),
                    "patches": full[i]["geom"]["patches"]})

        if not nf:
            continue
        agg = {}
        for nm, rows in rule.items():
            dw = np.concatenate([np.array(r["d_worst"], float) for r in rows])
            dm = np.concatenate([np.array(r["d_mean"], float) for r in rows])
            a1, l1, h1 = boot_ci(dw)
            a2, l2, h2 = boot_ci(dm)
            lo90, hi90 = boot_q(dw)
            agg[nm] = {"d_worst_px": a1, "ci": [l1, h1], "d_mean_px": a2, "ci_mean": [l2, h2],
                       "tost_ok": bool(lo90 > -0.25 and hi90 < 0.25), "ci90": [lo90, hi90],
                       "mdd_m1": B.mdd(dw, m=1)["mdd_m1"], "mdd_m55": B.mdd(dw, m=55)["mdd"],
                       "mdd55": B.mdd(dw, m=55)["mdd"],
                       "degenerate": bool(np.nanmax(np.abs(dw)) < 1e-12),
                       "pass_mdd": bool(B.mdd(dw, m=55)["mdd"] > 0
                                        and abs(a1) >= B.mdd(dw, m=55)["mdd"]),
                       "transfer_gap": float(np.mean([r["W_D"] - r["W_T"] for r in rows])),
                       "per_fold": [float(np.nanmean(r["d_worst"])) for r in rows],
                       "n_fold": len(rows),
                       "hit_nomopt": float(np.mean([r["is_nomopt"] for r in rows])),
                       "patches": float(np.mean([r["patches"] for r in rows]))}
        out["k"][ktag] = agg
        out["noise_floor"][ktag] = {
            "spread_W": float(np.mean([x["spread_W"] for x in nf])),
            "se_between_med": float(np.mean([x["se_between_med"] for x in nf])),
            "frac_se_over_spread": float(np.mean([x["frac_se_over_spread"] for x in nf])),
            "n_class": float(np.mean([x["n_class"] for x in nf]))}

    json.dump(out, open(os.path.join(DEST, "REP69.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    print("== 设计侧噪声地板（候选间散布 vs 4 复现标准误）==")
    print("k     n_cls  spread(W)  se_between(中位)  se/spread")
    for ktag in KS:
        nf = out["noise_floor"].get(ktag)
        if not nf:
            continue
        print("%-4s %6.1f %9.3f %14.3f %10.2f"
              % (ktag, nf["n_class"], nf["spread_W"], nf["se_between_med"], nf["frac_se_over_spread"]))

    print("\n== 选择规则（评估侧逐受试者配对；负 = 改善）==")
    print("k     rule      d_worst   CI95               TOST MDD55 迁移差 贴片")
    for ktag in KS:
        if ktag not in out["k"]:
            continue
        for nm in (["greedy", "mean"] + ["ens%.1f" % l for l in LAMS] +
                   ["ensm%.1f" % l for l in LAMS]):
            s = out["k"][ktag].get(nm)
            if not s:
                continue
            print("%-4s  %-8s %+7.3f  [%+.3f,%+.3f] %-4s %-5s %+7.3f %4.1f"
                  % (ktag, nm, s["d_worst_px"], s["ci"][0], s["ci"][1],
                     "Y" if s["tost_ok"] else "n", "Y" if s["pass_mdd"] else "n",
                     s["transfer_gap"], s["patches"]))
        print()
    print("saved REP69.json")


if __name__ == "__main__":
    main()

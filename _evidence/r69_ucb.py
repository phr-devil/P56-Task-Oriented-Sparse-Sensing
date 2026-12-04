# -*- coding: utf-8 -*-
r"""R69 · T4-a 胜者诅咒与收缩式鲁棒选择（零新算力，全部复用 E69）。

诊断（§2 已给出）：设计侧的"类内最差最小"增益平均 −0.08…−0.69 px/折，
但评估侧平均 ≈0 ⇒ 选中效应（winner's curse）吃掉了全部名义增益。

本脚本检验三种**同一候选池、同一类**下的选择规则：
  greedy   : argmin (W_D)                         —— ECR-w（现状）
  ucb(λ)   : argmin (W_D + λ·se_D)                —— 方差惩罚（本脚本主张）
  mean     : argmin (M_D)                          —— 均值口径（低方差）
  ucbmean(λ): argmin (M_D + λ·se_M)
其中 W_D = 逐受试者跨扰动最差的均值，se_D 为其受试者级标准误（n=81）。
选择只用设计侧；评估侧只用于读数（逐受试者配对，n=21）。

输出 UCB69.json。
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r68_lib as B                 # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KS = ["k4", "k6", "k8", "k12", "k16"]
PERT = ["sh+1_+0", "sh-1_+0", "sh+0_+1", "sh+0_-1", "nz0.20"]
LAMS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
TAU = 0.25


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_e():
    out = {}
    for n in sorted(os.listdir(DEST)):
        if n.startswith("E69_f") and n.endswith(".json") and re.search(r"_f\d+\.json$", n):
            out[int(re.search(r"_f(\d+)\.json$", n).group(1))] = jl(os.path.join(DEST, n))
    return out


def vec(blk, cond):
    return np.array([np.nan if x is None else x for x in blk[cond]["per_sub"]], float)


def psub_worst(blk):
    M = np.vstack([vec(blk, c) for c in PERT if c in blk])
    return np.nanmax(M, 0)


def psub_mean(blk):
    M = np.vstack([vec(blk, c) for c in PERT if c in blk])
    return np.nanmean(M, 0)


def stat(v):
    v = v[np.isfinite(v)]
    n = len(v)
    sd = float(np.std(v, ddof=1))
    return float(np.mean(v)), sd / np.sqrt(n), n


def boot_ci(d, nboot=4000, seed=11):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return float("nan"), float("nan"), float("nan")
    rs = np.random.RandomState(seed)
    m = rs.choice(d, size=(nboot, len(d)), replace=True).mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def tost(d, margin=0.25, alpha=0.05):
    """返回 TOST 是否在 margin 内等价（双侧 90% CI 落在 ±margin）。"""
    a, lo, hi = boot_ci(d)
    lo90 = float(np.percentile(_bm(d), 5))
    hi90 = float(np.percentile(_bm(d), 95))
    return bool(lo90 > -margin and hi90 < margin), lo90, hi90


def _bm(d, nboot=4000, seed=11):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    rs = np.random.RandomState(seed)
    return rs.choice(d, size=(nboot, len(d)), replace=True).mean(1)


def main():
    E = load_e()
    if not E:
        print("E69 未就绪")
        return
    out = {"tau": TAU, "lams": LAMS, "k": {}}

    for ktag in KS:
        rule = {}          # rule -> list of fold-level dict
        for F in sorted(E):
            if ktag not in E[F]["k"]:
                continue
            full = E[F]["k"][ktag]["full"]
            sw = [psub_worst(c["D"]) for c in full]
            sm = [psub_mean(c["D"]) for c in full]
            W = np.array([stat(x)[0] for x in sw])
            SE = np.array([stat(x)[1] for x in sw])
            M = np.array([stat(x)[0] for x in sm])
            SEM = np.array([stat(x)[1] for x in sm])
            Dn = np.array([c["D"]["nom"]["err"] for c in full])
            cls = np.where(Dn <= Dn.min() + TAU)[0]
            if len(cls) < 2:
                cls = np.argsort(Dn)[:2]
            i_nom = int(np.argmin(Dn))
            tw_nom = psub_worst(full[i_nom]["T"])
            tw_nom_mean = psub_mean(full[i_nom]["T"])

            cands = {"greedy": cls[np.argmin(W[cls])],
                     "mean": cls[np.argmin(M[cls])]}
            for lam in LAMS:
                cands["ucb%.2f" % lam] = cls[np.argmin((W + lam * SE)[cls])]
                cands["ucbm%.2f" % lam] = cls[np.argmin((M + lam * SEM)[cls])]

            for nm, i in cands.items():
                i = int(i)
                tw = psub_worst(full[i]["T"])
                d_w = tw - tw_nom
                d_m = psub_mean(full[i]["T"]) - tw_nom_mean
                rule.setdefault(nm, []).append({
                    "fold": F, "idx": i, "is_nomopt": bool(i == i_nom),
                    "W_D": float(W[i]), "se_D": float(SE[i]), "M_D": float(M[i]),
                    "W_T": float(np.nanmean(tw)),
                    "d_worst": d_w.tolist(), "d_mean": d_m.tolist(),
                    "sel_bias": float(W[i] - np.nanmean(tw)),
                    "sel_bias_m": float(M[i] - np.nanmean(psub_mean(full[i]["T"]))),
                    "patches": full[i]["geom"]["patches"]})

        agg = {}
        for nm, rows in rule.items():
            dw = np.concatenate([np.array(r["d_worst"], float) for r in rows])
            dm = np.concatenate([np.array(r["d_mean"], float) for r in rows])
            a1, l1, h1 = boot_ci(dw)
            a2, l2, h2 = boot_ci(dm)
            ok, lo90, hi90 = tost(dw)
            md1 = B.mdd(dw, m=1)["mdd_m1"]
            md55 = B.mdd(dw, m=55)["mdd"]
            agg[nm] = {
                "d_worst_px": a1, "ci": [l1, h1], "d_mean_px": a2, "ci_mean": [l2, h2],
                "tost_ok": ok, "ci90": [lo90, hi90],
                "mdd_m1": md1, "mdd_m55": md55,
                "pass_mdd": bool(abs(a1) >= md55),
                "sel_bias_px": float(np.mean([r["sel_bias"] for r in rows])),
                "sel_bias_mean_px": float(np.mean([r["sel_bias_m"] for r in rows])),
                "per_fold_d_worst": [float(np.nanmean(r["d_worst"])) for r in rows],
                "n_fold": len(rows),
                "hit_nomopt": float(np.mean([r["is_nomopt"] for r in rows])),
                "patches": float(np.mean([r["patches"] for r in rows]))}
        out["k"][ktag] = agg

    json.dump(out, open(os.path.join(DEST, "UCB69.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    # ------------------------------------------------ 打印
    print("== 选择规则对比（评估侧逐受试者配对；负 = 改善）==")
    print("k     rule       d_worst   CI95                d_mean   TOST  |d|>=MDD55  选中偏差  贴片")
    for ktag in KS:
        if ktag not in out["k"]:
            continue
        rows = out["k"][ktag]
        for nm in (["greedy", "mean"] + ["ucb%.2f" % l for l in LAMS] + ["ucbm%.2f" % l for l in LAMS]):
            s = rows.get(nm)
            if not s:
                continue
            print("%-4s  %-8s %+7.3f  [%+.3f,%+.3f]  %+6.3f  %-5s  %-9s  %+7.3f  %4.1f"
                  % (ktag, nm, s["d_worst_px"], s["ci"][0], s["ci"][1], s["d_mean_px"],
                     "Y" if s["tost_ok"] else "n", "Y" if s["pass_mdd"] else "n",
                     s["sel_bias_px"], s["patches"]))
        print()

    print("== 选中偏差（设计侧 W_D − 评估侧 W_T，负 = 设计侧系统性高估）==")
    for ktag in KS:
        if ktag not in out["k"]:
            continue
        print("  %-4s " % ktag + "  ".join("%s %+.3f" % (nm, s["sel_bias_px"])
                                           for nm, s in out["k"][ktag].items()
                                           if nm in ("greedy", "mean", "ucb1.00", "ucbm1.00")))
    print("\nsaved UCB69.json")


if __name__ == "__main__":
    main()

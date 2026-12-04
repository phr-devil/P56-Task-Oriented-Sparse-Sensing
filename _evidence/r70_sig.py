# -*- coding: utf-8 -*-
r"""R70 · 任务 1：显著性口径修正（折作随机效应）。

R69 的 se = sd(5 折拼接的配对差)/√n，等价于假设"5 折是同一总体的 iid 样本"。
但**每折的评估模型不同**（`JAPI3_rep_m_f{F}`），折间效应量的差异是真随机效应。
这里给三套 se 并重算 MDD：
  se_pool   ：R69 口径（拼接）
  se_re     ：随机效应（折为簇）——Var = mean(s_F²/n_F)/F + τ̂²/F，τ̂² = max(0, var(折均值) − mean(s_F²/n_F))
  se_clust  ：自助（先抽折、再抽折内受试者），只作交叉核对
判据：|Δ| ≥ MDD 且 95% CI 不含 0 ⇒ 可宣告；MDD 用 m = 家族比较数。

输出 r62_out/SIG70.json
"""
import json
import os
import sys

import numpy as np
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DEST = os.path.join(HERE, "r62_out")

PERT = ["sh+1_+0", "sh-1_+0", "sh+0_+1", "sh+0_-1", "nz0.20"]
UNSEEN = ["sh+1_+1", "sh-1_-1", "sh+2_+0", "sh-2_+0", "sh+0_+2", "nz0.30"]


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def psub(blk, cond):
    return np.array([np.nan if x is None else x for x in blk[cond]["per_sub"]], float)


def s_worst(blk, conds):
    M = np.vstack([psub(blk, c) for c in conds if c in blk])
    return np.nanmax(M, 0)


def z(p):
    return NormalDist().inv_cdf(p)


def mdd_of(se, m, alpha=0.05, power=0.8):
    return (z(1 - alpha / (2 * m)) + z(power)) * se


def re_stats(per_fold):
    """per_fold: list of 1-D 配对差数组。返回随机效应 se 与 τ̂²。"""
    v = [float(np.var(d, ddof=1) / len(d)) for d in per_fold if len(d) > 1]
    mu = [float(np.mean(d)) for d in per_fold if len(d) > 1]
    F = len(v)
    if F < 2:
        return float("nan"), float("nan"), float("nan")
    vin = float(np.mean(v))
    tau2 = max(0.0, float(np.var(mu, ddof=1)) - vin)
    return float(np.sqrt(vin / F + tau2 / F)), tau2, vin


def boot_cluster(per_fold, nboot=4000, seed=7):
    rng = np.random.default_rng(seed)
    F = len(per_fold)
    ms = []
    for _ in range(nboot):
        pick = rng.integers(0, F, F)
        acc = []
        for i in pick:
            d = per_fold[i]
            acc.append(d[rng.integers(0, len(d), len(d))].mean())
        ms.append(np.mean(acc))
    ms = np.array(ms)
    return float(ms.mean()), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))


def contrast(per_fold, m, label):
    d = np.concatenate([x for x in per_fold if len(x)])
    mu = float(np.mean(d))
    se_pool = float(np.std(d, ddof=1) / np.sqrt(len(d)))
    se_re, tau2, vin = re_stats(per_fold)
    _, lo, hi = boot_cluster(per_fold)
    mdd_pool = mdd_of(se_pool, m)
    mdd_re = mdd_of(se_re, m)
    return {"label": label, "mu": mu, "n": int(len(d)), "n_fold": len(per_fold),
            "per_fold": [float(np.mean(x)) for x in per_fold],
            "se_pool": se_pool, "se_re": se_re, "tau2": tau2, "var_within": vin,
            "ci_cluster": [lo, hi], "m": m,
            "mdd_pool": mdd_pool, "mdd_re": mdd_re,
            "pass_pool": bool(abs(mu) >= mdd_pool and (lo > 0 or hi < 0)),
            "pass_re": bool(abs(mu) >= mdd_re and (lo > 0 or hi < 0)),
            "inflation": float(se_re / se_pool) if se_pool > 0 else float("nan")}


def load_e():
    import re
    out = {}
    for n in sorted(os.listdir(DEST)):
        if re.match(r"E69_f\d+\.json$", n):
            out[int(re.search(r"_f(\d+)\.json$", n).group(1))] = jl(os.path.join(DEST, n))
    return out


def main():
    sel = jl(os.path.join(DEST, "SEL69.json"))["sel"]
    E = load_e()
    U = {}
    for F in range(5):
        p = os.path.join(DEST, "U69_f%d.json" % F)
        if os.path.exists(p):
            U[F] = jl(p)
    out = {"seen": {}, "unseen": {}}

    print("== 已见 5 扰动：折为随机效应 ==")
    print("  %-6s %-20s %7s %8s %8s %7s %8s %8s %s"
          % ("k", "方法", "Δ", "se_pool", "se_re", "τ̂²·10²", "MDD_pool", "MDD_re", "判"))
    for ktag in ("k4", "k6", "k8", "k12", "k16"):
        for meth in ("ecrw", "plainrob", "proxyL", "proxy", "base/energy", "base/task_strict"):
            pf = []
            for F in range(5):
                if ktag not in sel or str(F) not in sel[ktag] or meth not in sel[ktag][str(F)]:
                    continue
                s = sel[ktag][str(F)]
                full = E[F]["k"][ktag]["full"]
                A = full[s[meth]["idx"]]["T"]
                B = full[s["nomopt"]["idx"]]["T"]
                pf.append(s_worst(A, PERT) - s_worst(B, PERT))
            if not pf:
                continue
            r = contrast(pf, 55, "%s|%s" % (ktag, meth))
            out["seen"]["%s|%s" % (ktag, meth)] = r
            print("  %-6s %-20s %+7.3f %8.3f %8.3f %7.2f %8.3f %8.3f %s/%s"
                  % (ktag, meth, r["mu"], r["se_pool"], r["se_re"], 100 * r["tau2"],
                     r["mdd_pool"], r["mdd_re"],
                     "P" if r["pass_pool"] else "·", "R" if r["pass_re"] else "·"))
        print()

    if U:
        print("== 未见 6 扰动：折为随机效应 ==")
        print("  %-6s %-20s %7s %8s %8s %7s %8s %8s %s"
              % ("k", "方法", "Δ", "se_pool", "se_re", "τ̂²·10²", "MDD_pool", "MDD_re", "判"))
        for ktag in ("k4", "k12"):
            for meth in ("plainrob", "ecrw", "proxyL", "proxy", "base/task_strict"):
                pf = []
                for F in U:
                    s = sel[ktag][str(F)]
                    if meth not in s:
                        continue
                    ku = U[F]["k"][ktag]
                    def get(l):
                        key = ",".join(str(int(x)) for x in l)
                        return ku[key] if key in ku else None
                    a = get(s[meth]["layout"])
                    b = get(s["nomopt"]["layout"])
                    if a is None or b is None:
                        continue
                    def w(o):
                        M = np.vstack([np.array([np.nan if x is None else x for x in o[c]["per_sub"]], float)
                                       for c in UNSEEN if c in o])
                        return np.nanmax(M, 0)
                    pf.append(w(a["T"]) - w(b["T"]))
                if not pf:
                    continue
                r = contrast(pf, 55, "%s|%s|unseen" % (ktag, meth))
                out["unseen"]["%s|%s" % (ktag, meth)] = r
                print("  %-6s %-20s %+7.3f %8.3f %8.3f %7.2f %8.3f %8.3f %s/%s"
                      % (ktag, meth, r["mu"], r["se_pool"], r["se_re"], 100 * r["tau2"],
                         r["mdd_pool"], r["mdd_re"],
                         "P" if r["pass_pool"] else "·", "R" if r["pass_re"] else "·"))

    json.dump(out, open(os.path.join(DEST, "SIG70.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("\nsaved SIG70.json")


if __name__ == "__main__":
    main()

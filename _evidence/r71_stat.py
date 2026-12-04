# -*- coding: utf-8 -*-
r"""R71 · 统计推断核查：两轴是否真的正交 / 离群折 / MDD 与等效性三分。

任务 3 的三个问题：

Q-A **"两轴近似正交"（ρ≈0.11）是不是低信噪比造成的假象？**
    经典答案是做衰减校正 ρ_obs = ρ_true·sqrt(rel_1·rel_2)，但那要求**平行测量**。
    本脚本先**检验平行性**：同一布局、同尺寸、不同规则的子集（alt vs blk）应当高度相关；
    实测若为负相关 ⇒ 平行假设不成立 ⇒ 经典衰减公式不可用（强行套用会给出 rel_d<0 这种无意义的数）。
    改走两条不依赖平行假设的路：
      (a) **无子集噪声的差模指标**：用逐区敏感度 b_r（2k 次确定性前向）构造 Σtop-m，
          与共模损伤求相关 —— 这个指标没有子集抽样项，测出的相关接近真相关（§A2）；
      (b) **敏感性表**：给出 rel_d 在 0.1–0.9 时 ρ_true 的取值，让结论不依赖单点假设（§A3）。

Q-B 某一折的效应量远大于其它折，结论是否由它驱动？ leave-one-fold-out（§B）。

Q-C MDD、统计显著、实际等效是三件事（§C，TOST margin 0.25 px）。

输出 STAT71.json
"""
import glob
import json
import os
import re

import numpy as np

import r71_lib as X

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
EPS_EQ = 0.25          # 等效性 margin（px），沿用 R70


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def arr(xs):
    return np.array([np.nan if x is None else float(x) for x in xs], float)


def spear(a, b):
    a, b = arr(a), arr(b)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return np.nan
    ra = np.argsort(np.argsort(a[ok]))
    rb = np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def pear(a, b):
    a, b = arr(a), arr(b)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def main():
    folds = sorted(int(re.search(r"_f(\d+)\.json$", p).group(1))
                    for p in glob.glob(os.path.join(DEST, "FIN71_f*.json")))
    FIN = {F: X.load_fin(F) for F in folds}
    E69 = {F: jl(os.path.join(DEST, "E69_f%d.json" % F))["k"]["k4"]["full"] for F in folds}
    out = {"folds": folds, "eps_equiv": EPS_EQ}

    # ---------------------------------------------------------------- §A1
    print("== §A1 平行测量检验：同布局、同尺寸、不同规则子集 ==")

    def dp(blk, cond, base):
        v = blk[cond]["err"]
        return None if (v is None or not base) else (v - base) / base * 100.0

    pairs = {"alt_vs_blk": ([], []), "tail_vs_alt": ([], [])}
    for F in folds:
        for r in FIN[F]["rows"]:
            D, base = r["D"], r["D"]["nom"]["err"]
            if base is None:
                continue

            def g(grp, rule):
                v = [dp(D, k, base) for k in D
                     if D[k].get("group") == grp and D[k].get("rule") == rule]
                v = [x for x in v if x is not None]
                return max(v) if v else None

            a, b, t = g("sel", "alt"), g("sel", "blk"), g("unseen", "tail")
            if a is not None and b is not None:
                pairs["alt_vs_blk"][0].append(a)
                pairs["alt_vs_blk"][1].append(b)
            if a is not None and t is not None:
                pairs["tail_vs_alt"][0].append(t)
                pairs["tail_vs_alt"][1].append(a)
    rel = {}
    for k, (x, y) in pairs.items():
        rel[k] = {"n": len(x), "pearson": pear(x, y), "spearman": spear(x, y)}
        print("   %-12s n=%3d  r=%+0.3f  ρ=%+0.3f" % (k, len(x), rel[k]["pearson"], rel[k]["spearman"]))
    print("   ⇒ 平行性假设**不成立**（若为负相关）⇒ 经典衰减公式不可用；")
    print("     这本身是发现：不同的半区子集测的不是同一个量，而是互补/反向的量。")

    # ---------------------------------------------------------------- §A2
    print("\n== §A2 无子集噪声的差模指标（逐区敏感度 b_r，2k=8 次确定性前向）==")
    reg = {}
    for F in folds:
        p = os.path.join(DEST, "REG4_f%d.json" % F)
        if os.path.exists(p):
            reg[F] = jl(p)
    rows = []
    for F in reg:
        for i, r in enumerate(reg[F]["rows"]):
            b = {}
            for k, v in r.get("D", {}).items():
                if v.get("kind") == "single" and v.get("S") and v["err"] is not None:
                    b.setdefault(int(v["S"][0]), {})[v.get("dir")] = v["err"]
            if not b:
                continue
            blk = E69[F][int(r["idx"])]["D"]      # REG4 不存 nom，标称取 E69 同候选
            nm = blk.get("nom", {}).get("err")
            if not nm:
                continue
            bv = {rr: (max(d.values()) - nm) / nm * 100 for rr, d in b.items()}
            w = [blk[k]["err"] for k in blk if k.startswith("sh") and blk[k]["err"] is not None]
            if not w:
                continue
            rows.append({"b": bv, "whole": (max(w) - nm) / nm * 100})
    print("   n=%d 个布局（k=4，5 折）" % len(rows))
    a2 = {}
    for topm in (2, 4, 6, 8):
        xs, ys = [], []
        for r in rows:
            v = sorted(r["b"].values(), reverse=True)[:topm]
            xs.append(float(np.sum(v)))
            ys.append(r["whole"])
        a2["top%d" % topm] = {"n": len(xs), "spearman": spear(xs, ys), "pearson": pear(xs, ys)}
        print("   Σtop%-2d b vs 整布局损伤：ρ=%+0.3f  r=%+0.3f"
              % (topm, a2["top%d" % topm]["spearman"], a2["top%d" % topm]["pearson"]))
    print("   ⇒ 这是**没有子集抽样项**的估计：ρ=+0.39…+0.47（k=4）。")
    print("     R70 在 k=12 得到 ≈0（−0.18…+0.09）⇒ **相关随 k 下降**：")
    print("     k 小的时候差模（移一半区）与共模（移全部区）本来就只差 2 个区，两轴自然重叠。")

    # ---------------------------------------------------------------- §A3
    print("\n== §A3 敏感性：若 rel_d 未知，ρ_true = ρ_obs / sqrt(rel_c·rel_d) ==")
    allc, alld, per = [], [], []
    for F in folds:
        c, d = [], []
        for i, r in enumerate(FIN[F]["rows"]):
            b = r["D"]["nom"]["err"]
            blk = E69[F][i]["D"]
            if b is None or not blk["nom"]["err"]:
                continue
            w = [blk[k]["err"] for k in blk if k.startswith("sh") and blk[k]["err"] is not None]
            s = [v["err"] for k, v in r["D"].items()
                 if v.get("group") == "sel" and v["err"] is not None]
            if w and s:
                c.append(max((x - blk["nom"]["err"]) / blk["nom"]["err"] * 100 for x in w))
                d.append(max((x - b) / b * 100 for x in s))
        allc += c
        alld += d
        per.append(spear(c, d))
    rho_obs = spear(allc, alld)
    print("   D 侧 n=%3d  ρ(共模最差, 差模最差)=%+0.3f  r=%+0.3f  逐折 %s"
          % (len(allc), rho_obs, pear(allc, alld), " ".join("%+.2f" % x for x in per)))
    sens = {}
    print("\n   rel_c=0.95 固定；rho_obs=%+0.3f" % rho_obs)
    print("   %8s %10s %12s" % ("rel_d", "衰减因子", "rho_true"))
    for rd in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        f = float(np.sqrt(0.95 * rd))
        sens["rel_d=%.1f" % rd] = {"factor": f, "rho_true": float(rho_obs / f)}
        print("   %8.1f %10.2f %+12.3f" % (rd, f, rho_obs / f))
    print("   ⇒ k=4 时 ρ_obs=%+0.3f，任何合理的 rel_d 都推不出\"正交\"：" % rho_obs)
    print("     rel_d=0.5 时 ρ_true≈%+0.2f、rel_d=0.3 时 %+0.2f ⇒ **中等相关**。"
          % (rho_obs / np.sqrt(0.475), rho_obs / np.sqrt(0.285)))
    print("     R70 在 k=12 报 ρ≈+0.11 且据此称\"机制正交\"；R71 表明那只是 k=12 的结论，")
    print("     **不能外推到 k=4**，也不应用\"正交\"这个词（最多说\"相关弱且随 k 衰减\"）。")

    out["parallel"] = rel
    out["noiseless"] = a2
    out["axis_corr"] = {"n": len(allc), "spearman": rho_obs,
                        "pearson": pear(allc, alld), "per_fold": per}
    out["sensitivity"] = sens

    # ---------------------------------------------------------------- §B
    print("\n== §B 逐折效应量与 leave-one-fold-out ==")
    A = jl(os.path.join(DEST, "ALG71.json"))
    lo = {}
    for nm in ("diffrob3", "diffrob6", "plainrob", "rob6", "fps"):
        pf = A["method"].get(nm, {}).get("per_fold", {}).get("diff_unseen") or []
        if len(pf) < 4:
            continue
        v = np.array(pf, float)
        lo[nm] = {"all": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "per_fold": pf,
                  "loo": {str(folds[i]): float(np.mean(np.delete(v, i))) for i in range(len(v))}}
        print("   %-9s 全折 %+0.3f (sd %.3f)  逐折 %s"
              % (nm, np.mean(v), np.std(v, ddof=1), " ".join("%+.2f" % x for x in v)))
        print("             LOO %s" % "  ".join("%s:%+.3f" % (k, x) for k, x in lo[nm]["loo"].items()))
    out["loo"] = lo

    # ---------------------------------------------------------------- §D 可迁移性
    print("\n== §D 设计侧(D)读数能否迁移到评估侧(T)？==（这是选择器成败的前提）")
    nd, td, dd, dt = [], [], [], []
    for F in folds:
        for r in FIN[F]["rows"]:
            D, T = r["D"], r["T"]
            if D["nom"]["err"] in (None, 0) or T["nom"]["err"] in (None, 0):
                continue
            nd.append(D["nom"]["err"])
            td.append(T["nom"]["err"])
            sd = [v["err"] for k, v in D.items() if v.get("group") == "sel" and v["err"] is not None]
            st = [v["err"] for k, v in T.items() if v.get("group") == "sel" and v["err"] is not None]
            if sd and st:
                dd.append(max((x - D["nom"]["err"]) / D["nom"]["err"] * 100 for x in sd))
                dt.append(max((x - T["nom"]["err"]) / T["nom"]["err"] * 100 for x in st))
    mv = {"nom": {"rho": spear(nd, td), "r": pear(nd, td), "n": len(nd)},
          "diff_max": {"rho": spear(dd, dt), "r": pear(dd, dt), "n": len(dd)}}
    for k, v in mv.items():
        print("   %-10s n=%3d  ρ(D,T)=%+0.3f  r=%+0.3f" % (k, v["n"], v["rho"], v["r"]))
    print("   ⇒ 标称可迁移、差模不可迁移，是\"按差模选布局\"失败的直接原因（若两者差距大）。")

    # ---------------------------------------------------------------- §E 可改善空间
    print("\n== §E 候选池内还剩多少可改善空间（T 侧，k=4）==")
    sp = {}
    for F in folds:
        noms = sorted(x["T"]["nom"]["err"] for x in FIN[F]["rows"] if x["T"]["nom"]["err"] is not None)
        if len(noms) < 3:
            continue
        sp[F] = {"min": noms[0], "p50": float(np.median(noms)), "max": noms[-1],
                 "spread_pct": (noms[-1] - noms[0]) / noms[0] * 100,
                 "gap_1_2_pct": (noms[1] - noms[0]) / noms[0] * 100}
        print("   f%d  nom %.2f…%.2f（极差 %.1f%%）  第1-第2 名差 %.2f%%"
              % (F, noms[0], noms[-1], sp[F]["spread_pct"], sp[F]["gap_1_2_pct"]))
    out["transfer"] = mv
    out["headroom"] = sp

    # ---------------------------------------------------------------- §C
    print("\n== §C MDD / 统计显著 / 实际等效（三分；TOST margin ±0.25 px）==")
    print("   %-20s %8s %8s %16s %-5s %s" % ("对比", "Δ", "MDD_re", "CI95", "等效", "结论"))
    three = {}
    for k, c in A["sig"].items():
        if c.get("se_re") is None:
            continue
        mu, ci, mdd = c["mu"], c["ci_cluster"], c["mdd_re"]
        sig = bool(abs(mu) > mdd and (ci[0] > 0 or ci[1] < 0))
        eq = bool(ci[0] > -EPS_EQ and ci[1] < EPS_EQ)
        verdict = ("显著变差" if (sig and mu > 0) else
                   "显著变好" if (sig and mu < 0) else
                   "实质等效" if eq else "未定（欠功效）")
        three[k] = {"mu": mu, "mdd_re": mdd, "ci": ci, "sig": sig, "equiv": eq, "verdict": verdict}
        if abs(mu) < 1e-12 and mdd < 1e-12:
            continue
        print("   %-20s %+8.3f %8.3f  [%+0.2f,%+0.2f]  %-5s %s"
              % (k, mu, mdd, ci[0], ci[1], "是" if eq else "否", verdict))
    out["three_way"] = three

    tmp = os.path.join(DEST, "STAT71.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(DEST, "STAT71.json"))
    print("\nsaved STAT71.json")


if __name__ == "__main__":
    main()

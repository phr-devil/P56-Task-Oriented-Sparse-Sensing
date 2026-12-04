# -*- coding: utf-8 -*-
r"""R70 · 风险轴分解：共模（整布局位移）vs 差模（半区位移）。

核心问题：R67–R69 的 5 个扰动条件**全是整布局位移**（共模）。若贴片失效在物理上是
**部分**的（脱落/滑动只影响少数区），那么"鲁棒重排"优化的是一条与物理风险近乎正交的轴。

本脚本用 PART70（k4 全 34 候选 × 3 个半区条件，两端）× E69（共模）× U69（未见共模）：
  §1 两条轴的排序一致性（逐折 + 合并）
  §2 各方法在**新轴**上的配对效应（同一批选择，换读数量）
  §3 两轴增益的相关性（"鲁棒收益"是否轴特异）
  §4 名义最优是否本来就是差模最优

输出 PARTANA70.json
"""
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DEST = os.path.join(HERE, "r62_out")

import r69_rep as R          # noqa: E402
import r70_sig as SG         # noqa: E402

PERT = ["sh+1_+0", "sh-1_+0", "sh+0_+1", "sh+0_-1", "nz0.20"]
PT = ["pt0.5_-1_+0", "pt0.5_+1_+0", "pt0.5_+0_+1"]
UNSEEN = ["sh+1_+1", "sh-1_-1", "sh+2_+0", "sh-2_+0", "sh+0_+2", "nz0.30"]
METHODS = ["nomopt", "ecrw", "ecrm", "plainrob", "proxyL", "proxy",
           "base/task_plain", "base/task_strict", "base/energy"]


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def sw(blk, conds):
    M = np.vstack([np.array([np.nan if x is None else x for x in blk[c]["per_sub"]], float)
                   for c in conds if c in blk])
    return np.nanmax(M, 0)


def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(a[ok])),
                             np.argsort(np.argsort(b[ok])))[0, 1])


def main():
    folds = sorted(int(re.search(r"_f(\d+)_", p).group(1))
                   for p in glob.glob(os.path.join(DEST, "PART70_f*_k4.json")))
    if not folds:
        print("PART70 未就绪")
        return
    out = {"folds": folds, "k": 4}

    # ---------------- §1 两轴排序一致性 ----------------
    print("== §1 共模 vs 差模：34 个候选的排序一致性（k=4）==")
    print("  折  侧   whole 均值  partial 均值   差     ρ      r     argmin(w/p)")
    per = {"D": [], "T": []}
    for F in folds:
        E = jl(os.path.join(DEST, "E69_f%d.json" % F))["k"]["k4"]["full"]
        P = jl(os.path.join(DEST, "PART70_f%d_k4.json" % F))["rows"]
        for side in ("D", "T"):
            w = [float(np.mean(sw(E[i][side], PERT))) for i in range(len(E))]
            p = [float(np.mean(sw(P[i][side], PT))) for i in range(len(P))]
            per[side].append((w, p))
            print("  %d   %s  %8.3f  %10.3f  %+6.3f  %+0.3f  %+0.3f   %d/%d"
                  % (F, side, np.mean(w), np.mean(p), np.mean(p) - np.mean(w),
                     rho(w, p), np.corrcoef(w, p)[0, 1], int(np.argmin(w)), int(np.argmin(p))))
    for side in ("D", "T"):
        w = np.concatenate([a for a, b in per[side]])
        p = np.concatenate([b for a, b in per[side]])
        out["axis_%s" % side] = {"rho_pooled": rho(w, p), "r_pooled": float(np.corrcoef(w, p)[0, 1]),
                                 "rho_per_fold": [rho(a, b) for a, b in per[side]],
                                 "rho_within_median": float(np.median([rho(a, b) for a, b in per[side]])),
                                 "whole_mean": float(np.mean(w)), "part_mean": float(np.mean(p))}
        print("  ==> %s 侧合并（n=%d）：ρ=%+0.3f  r=%+0.3f  逐折 ρ 中位 %+0.3f"
              % (side, len(w), rho(w, p), np.corrcoef(w, p)[0, 1],
                 float(np.median(out["axis_%s" % side]["rho_per_fold"]))))

    # ---------------- §2 各方法在新轴上的效应 ----------------
    print("\n== §2 同一批选择，换成差模读数（相对 nomopt，负 = 更好）==")
    sel = jl(os.path.join(DEST, "SEL69.json"))["sel"]["k4"]
    print("  %-20s %9s %9s %9s %9s" % ("方法", "共模Δ", "差模Δ", "未见Δ", "选中间"))
    out["methods"] = {}
    for m in METHODS:
        dw, dp, du, idxs = [], [], [], []
        for F in folds:
            if m not in sel[str(F)]:
                continue
            E = jl(os.path.join(DEST, "E69_f%d.json" % F))["k"]["k4"]["full"]
            P = jl(os.path.join(DEST, "PART70_f%d_k4.json" % F))["rows"]
            i, i0 = sel[str(F)][m]["idx"], sel[str(F)]["nomopt"]["idx"]
            dw.append(float(np.mean(sw(E[i]["T"], PERT) - sw(E[i0]["T"], PERT))))
            dp.append(float(np.mean(sw(P[i]["T"], PT) - sw(P[i0]["T"], PT))))
            idxs.append(i)
            pu = os.path.join(DEST, "U69_f%d.json" % F)
            if os.path.exists(pu):
                U = jl(pu)["k"]["k4"]

                def g(ix):
                    key = ",".join(str(int(x)) for x in P[ix]["layout"])
                    return U.get(key)
                a, b = g(i), g(i0)
                if a and b:
                    du.append(float(np.mean(sw(a["T"], UNSEEN) - sw(b["T"], UNSEEN))))
        if not dw:
            continue
        out["methods"][m] = {"d_whole": float(np.mean(dw)), "d_part": float(np.mean(dp)),
                             "d_unseen": float(np.mean(du)) if du else None,
                             "d_part_per_fold": [float(np.mean(x)) for x in dp]}
        print("  %-20s %+9.3f %+9.3f %9s   %s"
              % (m, np.mean(dw), np.mean(dp),
                 ("%+0.3f" % np.mean(du)) if du else "-",
                 ",".join(str(x) for x in idxs)))

    # ---------------- §3 两轴增益的相关 ----------------
    print("\n== §3 两轴增益是否一致（方法层面，n=%d）==" % len(out["methods"]))
    ms = [m for m in out["methods"] if out["methods"][m]["d_whole"] is not None]
    a = [out["methods"][m]["d_whole"] for m in ms]
    b = [out["methods"][m]["d_part"] for m in ms]
    out["gain_axis"] = {"rho": rho(a, b), "r": float(np.corrcoef(a, b)[0, 1]), "n": len(ms)}
    print("  ρ(共模Δ, 差模Δ) = %+0.3f   r = %+0.3f"
          % (out["gain_axis"]["rho"], out["gain_axis"]["r"]))
    for m in ms:
        print("    %-20s 共模 %+0.3f  差模 %+0.3f  %s"
              % (m, out["methods"][m]["d_whole"], out["methods"][m]["d_part"],
                 "同向" if out["methods"][m]["d_whole"] * out["methods"][m]["d_part"] > 0 else "反向"))

    # ---------------- §4 名义最优是不是差模最优 ----------------
    print("\n== §4 逐折：差模最优是否就是名义最优 ==")
    hit = 0
    tot = 0
    for F in folds:
        P = jl(os.path.join(DEST, "PART70_f%d_k4.json" % F))["rows"]
        for side in ("D", "T"):
            p = [float(np.mean(sw(P[i][side], PT))) for i in range(len(P))]
            hit += int(np.argmin(p) == 0)
            tot += 1
    out["part_opt_is_nom"] = {"hit": hit, "n": tot}
    print("  argmin(差模) == 名义最优：%d/%d 个 (折,端)" % (hit, tot))

    json.dump(out, open(os.path.join(DEST, "PARTANA70.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("\nsaved PARTANA70.json")


if __name__ == "__main__":
    main()

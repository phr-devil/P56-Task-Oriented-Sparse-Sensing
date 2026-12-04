# -*- coding: utf-8 -*-
r"""R70 · 未见差模条件验证（回答"diffrob 是否只是拟合了它自己那 3 个条件"）。

PART70 的 3 个半区条件既用于**选择**又用于**评估**（同向同子集），因此它检验的是
"设计侧→评估侧的迁移"，不是"对新子集的泛化"。
PART2 用**不同的种子（新子集）+ 不同方向（含横向 −1）**重测同一批候选池，
对每个方法沿用 `ALG70.json` 里已选出的 idx，直接测它们的差模泛化。

输出 ALG3.json
"""
import glob
import json
import os
import re

import numpy as np

import r70_sig as SG

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def sw(blk, conds):
    M = np.vstack([np.array([np.nan if x is None else x for x in blk[c]["per_sub"]], float)
                   for c in conds if c in blk])
    return np.nanmax(M, 0)


def main():
    folds2 = sorted(int(re.search(r"_f(\d+)_k4\.json$", p).group(1))
                    for p in glob.glob(os.path.join(DEST, "PART2_f*_k4.json")))
    if not folds2:
        raise SystemExit("PART2 缺失")
    A = jl(os.path.join(DEST, "ALG70.json"))
    print("== 未见差模条件验证（PART2：新子集 + 新方向，%d 折）==" % len(folds2))
    print("   已测差模条件：S=rand(500+…)、方向 (−1,0)/(+1,0)/(0,+1)")
    print("   未见差模条件：S=rand(900+…)、方向 (−1,0)/(+1,0)/(0,−1)")
    print("\n  %-18s %10s %10s  %s" % ("方法", "已测差模Δ", "未见差模Δ", "逐折（未见）"))

    out = {"folds": folds2, "method": {}, "sig": {}}
    for nm, rec in A["method"].items():
        idxs = dict(zip(rec.get("folds") or [], rec.get("idx") or []))
        pf, pf_seen = [], []
        for F in folds2:
            if F not in idxs:
                continue
            P2 = jl(os.path.join(DEST, "PART2_f%d_k4.json" % F))["rows"]
            P1 = jl(os.path.join(DEST, "PART70_f%d_k4.json" % F))["rows"]
            i = int(idxs[F])
            # nomopt 的 idx 在各折为 0（ALG70 已核）；显式用 ALG70 的 nomopt 行
            i_nom = int(dict(zip(A["method"]["nomopt"]["folds"],
                                 A["method"]["nomopt"]["idx"]))[F])
            c2 = ["pt0.5_%+d_%+d" % (dr, dc) for dr, dc in ((-1, 0), (1, 0), (0, -1))]
            c1 = ["pt0.5_%+d_%+d" % (dr, dc) for dr, dc in ((-1, 0), (1, 0), (0, 1))]
            a, b = P2[i], P2[i_nom]
            if a["D"] and b["D"]:
                pf.append(sw(a["T"], c2) - sw(b["T"], c2))
            a1, b1 = P1[i], P1[i_nom]
            pf_seen.append(float(np.mean(sw(a1["T"], c1) - sw(b1["T"], c1))))
        if not pf:
            continue
        pfm = [float(np.mean(x)) for x in pf]
        if len(pf) >= 3:
            c = SG.contrast(pf, 55, "%s|unseen_diff" % nm)
        else:
            c = {"label": "%s|unseen_diff" % nm, "mu": float(np.mean(pfm)),
                 "per_fold": pfm, "n_fold": len(pfm), "se_re": None, "mdd_re": None,
                 "pass_re": False, "note": "n_fold<3"}
        out["method"][nm] = {"seen_diff": float(np.mean(pf_seen)) if pf_seen else None,
                             "unseen_diff": c["mu"], "per_fold": pfm,
                             "n_fold": c["n_fold"],
                             "se_re": c.get("se_re"), "mdd_re": c.get("mdd_re"),
                             "ci": c.get("ci_cluster"), "pass_re": c.get("pass_re")}
        out["sig"][nm] = c
        print("  %-18s %+10.3f %+10.3f  %s%s"
              % (nm, np.mean(pf_seen) if pf_seen else float("nan"), c["mu"],
                 " ".join("%+.2f" % x for x in pfm),
                 ("  MDD_re %.3f %s" % (c["mdd_re"], "PASS" if c.get("pass_re") else ""))
                 if c.get("mdd_re") else ""))

    json.dump(out, open(os.path.join(DEST, "ALG3.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved ALG3.json")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
r"""R71 · 逆向设计工具（终版）：精度 — 共模可靠性 — 差模可靠性 — 读出数 — 贴片数。

与 R69 的 `DESIGN69` 的差别：多一列**差模可靠性**（未见规则 tail/mix 的逐受试者最差），
并且把"设计期前向成本"作为显式一列（这是 diffrob 唯一可能赢的地方）。

口径：
  * 选择只在设计侧（400 帧 × 4 内层模型）进行；
  * 评估只用评估侧（2000 帧 × 留出折模型），受试者与设计侧不交叠；
  * 差模轴只在 k=4 可用（R70/R71 只在 k=4 建了逐候选差模库），其它 k 只报共模；
  * 贴片数 = 读出数 = k；设计期前向 = 选择器对每个候选要算的条件数 × 候选数。

输出 DESIGN71.json
"""
import glob
import json
import os
import re

import numpy as np

import r71_lib as X

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
EPS = [12.0, 13.0, 14.0, 15.0, 16.0, 18.0]


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def a1(xs):
    return np.array([np.nan if x is None else float(x) for x in xs], float)


def worst_pf(blk, keys):
    M = [a1(blk[k]["per_sub"]) for k in keys if k in blk and blk[k]["per_sub"]]
    if not M:
        return None
    return np.nanmax(np.vstack(M), 0)


def main():
    folds = sorted(int(re.search(r"_f(\d+)\.json$", p).group(1))
                   for p in glob.glob(os.path.join(DEST, "FIN71_f*.json")))
    FIN = {F: X.load_fin(F) for F in folds}
    print("   越界丢区条件已剔除：%d 个" % sum(FIN[F]["n_dropped_conds"] for F in folds))
    A = jl(os.path.join(DEST, "ALG71.json"))

    rows = []
    print("== 逆向设计表（k=4，%d 折，评估侧逐受试者）==" % len(folds))
    print("  %-10s %4s %9s %9s %9s %8s %8s %s"
          % ("选择器", "前向", "标称", "共模worst", "差模worst", "满足14", "满足16", "贴片"))
    for nm, rec in A["method"].items():
        idxs = dict(zip(A["folds"], rec["idx"]))
        acc = {"nom": [], "common": [], "diff": [], "sat14": [], "sat16": []}
        for F in folds:
            r = FIN[F]["rows"][int(idxs[F])]
            T = r["T"]
            E = jl(os.path.join(DEST, "E69_f%d.json" % F))["k"]["k4"]["full"]
            ET = E[int(idxs[F])]["T"]                 # 共模读数在 E69
            base = a1(T["nom"]["per_sub"])
            wk = [k for k in ET if k.startswith("sh")]
            dk = [k for k in T if T[k].get("group") in ("unseen", "sel")]
            cw = worst_pf(ET, wk)
            dw = worst_pf(T, dk)
            acc["nom"].append(float(np.nanmean(base)))
            acc["common"].append(float(np.nanmean(cw)) if cw is not None else np.nan)
            acc["diff"].append(float(np.nanmean(dw)) if dw is not None else np.nan)
            both = np.fmax(cw, dw) if (cw is not None and dw is not None) else cw
            if both is None:
                acc["sat14"].append(float("nan"))
                acc["sat16"].append(float("nan"))
                continue
            ok = np.isfinite(both)
            acc["sat14"].append(float(np.mean(both[ok] <= 14.0)) if ok.any() else np.nan)
            acc["sat16"].append(float(np.mean(both[ok] <= 16.0)) if ok.any() else np.nan)
        g = lambda k: float(np.nanmean(acc[k]))
        rows.append({"method": nm, "cost_fwd": A["cost"].get(nm, 0),
                     "nom": g("nom"), "common_worst": g("common"), "diff_worst": g("diff"),
                     "sat14": g("sat14"), "sat16": g("sat16"), "k": 4,
                     "per_fold": {k: acc[k] for k in acc}})
        print("  %-10s %4d %9.3f %9.3f %9.3f %7.1f%% %7.1f%% %8d"
              % (nm, A["cost"].get(nm, 0), g("nom"), g("common"), g("diff"),
                 100 * g("sat14"), 100 * g("sat16"), 4))

    # 设计期总成本（34 候选/折 × 5 折）
    print("\n  设计期前向总量（34 候选 × %d 折）：" % len(folds))
    for r in rows:
        if r["cost_fwd"]:
            print("    %-10s %4d × 34 × %d = %5d 次"
                  % (r["method"], r["cost_fwd"], len(folds), r["cost_fwd"] * 34 * len(folds)))

    out = {"folds": folds, "eps": EPS, "rows": rows,
           "note": "差模轴仅在 k=4 有逐候选库；k≥8 的差模需 2k 次/候选，本轮预算未覆盖"}
    tmp = os.path.join(DEST, "DESIGN71.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(DEST, "DESIGN71.json"))
    print("\nsaved DESIGN71.json")


if __name__ == "__main__":
    main()

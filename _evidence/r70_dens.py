# -*- coding: utf-8 -*-
r"""R70 · 任务 5：固定 k、固定形状、只平移位置的控制实验分析。

关键设计：`blk2x6` 在 r0 = 2/4/6/8 时**内部密度完全相同（2.67）且不会触发越界裁剪**
（r0=0/10 时 ±1 行会裁掉一半区域，`r68_lib.shift_set` 静默丢弃 ⇒ 那是"丢失"不是"位移"，
单列排除）。因此这 4 个点是"位置效应"的干净对照。

同时给出 `disp`（密度 0）与块状布局（密度 2.67）的对比。

输出 DENSANA70.json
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


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def pct(x, nom):
    return (x - nom) / nom * 100.0


def clean_bounds(lay):
    """±1 行位移不越界 ⇒ 没有静默丢弃。"""
    rows = [r // 6 for r in lay]
    return min(rows) >= 1 and max(rows) <= 10


def main():
    folds = sorted(int(re.search(r"_f(\d+)\.json$", p).group(1))
                   for p in glob.glob(os.path.join(DEST, "DENS70_f*.json")))
    if not folds:
        print("DENS70 未就绪")
        return
    rows = []
    for F in folds:
        d = jl(os.path.join(DEST, "DENS70_f%d.json" % F))
        for r in d["rows"]:
            lay = [int(x) for x in r["layout"]]
            for side in ("D", "T"):
                b = r[side]
                nm = b["nom"]["err"]
                rows.append({"fold": F, "name": r["name"], "side": side, "layout": lay,
                             "density": r["density"], "n_neigh": r["n_neigh"],
                             "mean_row": r["mean_row"], "clean": clean_bounds(lay),
                             "wup": pct(b["sh-1_+0"]["err"], nm),
                             "wdn": pct(b["sh+1_+0"]["err"], nm),
                             "pup": pct(b["pt0.5_-1_+0"]["err"], nm),
                             "pdn": pct(b["pt0.5_+1_+0"]["err"], nm),
                             "nom": nm})
    out = {"n": len(rows)}

    print("== §1 位置扫描（blk2x6，密度恒为 2.67，只平移 r0）==")
    print("  仅保留不触发越界裁剪的 r0∈{2,4,6,8}")
    print("  r0  行均值  共模up   共模dn   差模up   差模dn   （D / T 两侧并列）")
    for r0 in (2, 4, 6, 8):
        nm = "blk2x6@%d" % r0
        sel = [r for r in rows if r["name"] == nm]
        if not sel:
            continue
        g = lambda k: np.mean([r[k] for r in sel if r["side"] == "T"])
        print("  %2d   %4.1f    %+6.2f    %+6.2f    %+6.2f    %+6.2f"
              % (r0, sel[0]["mean_row"], g("wup"), g("wdn"), g("pup"), g("pdn")))
    sc = [r for r in rows if r["name"].startswith("blk2x6@") and r["clean"] and r["side"] == "T"]
    w = [max(r["wup"], r["wdn"]) for r in sc]
    out["position_sweep"] = {"n": len(sc), "wmax_min": float(np.min(w)),
                             "wmax_max": float(np.max(w)),
                             "range_pct": float(np.max(w) - np.min(w))}
    print("  ⇒ 同一形状/同一密度、只平移位置：共模最差在 %.2f–%.2f%% 间变化（跨度 %.2f pp）"
          % (np.min(w), np.max(w), np.max(w) - np.min(w)))

    print("\n== §2 密度效应：块状（2.67）vs 散点（0.00）==")
    for nm in ("blk2x6@4", "blk6x2@0,2", "blk3x4@6", "disp@0"):
        sel = [r for r in rows if r["name"] == nm and r["side"] == "T"]
        if not sel:
            continue
        r = sel[0]
        print("  %-12s 密度 %.2f 邻区 %2d | 共模 %+6.2f / %+6.2f | 差模 %+6.2f / %+6.2f"
              % (nm, r["density"], r["n_neigh"], r["wup"], r["wdn"], r["pup"], r["pdn"]))

    print("\n== §3 越界裁剪的污染（掩码语义缺陷）==")
    for nm in ("blk2x6@0", "blk2x6@10"):
        sel = [r for r in rows if r["name"] == nm and r["side"] == "T"]
        if sel:
            r = sel[0]
            print("  %-12s clean=False  共模 %+6.2f / %+6.2f  差模 %+6.2f / %+6.2f"
                  "  ← 含 6/12 区被静默丢弃" % (nm, r["wup"], r["wdn"], r["pup"], r["pdn"]))
    print("  对照：候选池 34 个布局里，5 个条件合计被裁剪的区域数 0.00–0.06 个/候选"
          "（0–2/34 候选非零）⇒ 主实验不受影响；块状边界布局受影响 50%。")

    out["rows"] = rows
    json.dump(out, open(os.path.join(DEST, "DENSANA70.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("\nsaved DENSANA70.json")


if __name__ == "__main__":
    main()

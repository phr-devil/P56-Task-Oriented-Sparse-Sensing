# -*- coding: utf-8 -*-
r"""R68-G · 可靠性约束下的逆向设计工具（升级 R67 §4.2）

输入：RK68_f*.json（k ≤32 × 4 条件 × 4 序列 × 逐受试者）
输出：
  1) k*(ε) 表：条件 × 可靠性口径（mean/q90/worst）× ε 网格
  2) 等精度读出节省：同一 ε、同一条件下 energy 与 task_plain 的 k* 之比
  3) 具体布局：k* 对应区域的贴片分解（行带 × 列带 → 栅格坐标）+ 语义标签
  4) 适用边界：k≤32 内不可达的 (条件, ε) 组合

口径：受试者级 q90 用**五折拼接**（受试者互不重叠，共 102 人），
     同时报逐折中位数以显示折间差异。
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r68_lib as B               # noqa: E402
from r68_pool import patches      # noqa: E402

DEST = B.DEST
NC = B.NC


def jl(nm):
    p = os.path.join(DEST, nm)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def band(r):
    i, j = divmod(int(r), NC)
    return i, j


def patch_report(regs, meta=None):
    S = [int(x) for x in regs]
    groups = {}
    seen = set()
    for r in S:
        if r in seen:
            continue
        stack, comp = [r], []
        while stack:
            c = stack.pop()
            if c in seen:
                continue
            seen.add(c)
            comp.append(c)
            i, j = band(c)
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                i2, j2 = i + di, j + dj
                if 0 <= i2 < B.NR and 0 <= j2 < NC and i2 * NC + j2 in S:
                    stack.append(i2 * NC + j2)
        rows = sorted({band(x)[0] for x in comp})
        cols = sorted({band(x)[1] for x in comp})
        key = (rows[0], cols[0])
        groups[key] = {"regions": sorted(comp), "n": len(comp),
                       "row_band": [rows[0], rows[-1]], "col_band": [cols[0], cols[-1]],
                       "grid_rows": [rows[0] * 16, rows[-1] * 16 + 15],
                       "grid_cols": [cols[0] * 14, cols[-1] * 14 + 13],
                       "labels": ([meta[str(x)]["dominant"] for x in sorted(comp)]
                                  if meta else None)}
    return [groups[k] for k in sorted(groups)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", default="18,17,16,15,14,13,12.5,12,11.5,11")
    ap.add_argument("--out", default="DESIGN68.json")
    a = ap.parse_args()
    EPS = [float(x) for x in a.eps.split(",")]
    data = {}
    for F in range(5):
        d = jl("RK68_f%d.json" % F)
        if d:
            data[F] = d["per_fold"]["f%d" % F]
    if not data:
        raise SystemExit("RK68 缺失")
    conds = jl("RK68_f0.json")["conds"]
    seqs = sorted({s for d in data.values() for k in d["k"] for s in d["k"][k]})
    ks = sorted({int(k[1:]) for d in data.values() for k in d["k"]})

    # 逐受试者池化：cond -> seq -> k -> [err]
    pool = {c: {s: {} for s in seqs} for c in conds}
    for c in conds:
        for s in seqs:
            for k in ks:
                vals = []
                for F, d in data.items():
                    e = d["k"].get("k%d" % k, {}).get(s)
                    if not e:
                        continue
                    vals += [v for v in e["cond"][c]["per_sub"].values() if v is not None]
                if vals:
                    pool[c][s][k] = np.array(vals)

    modes = {"mean": lambda v: float(np.mean(v)),
             "q90": lambda v: float(np.percentile(v, 90)),
             "worst": lambda v: float(np.max(v))}
    res = {"eps": EPS, "conds": conds, "seqs": seqs, "ks": ks,
           "n_pooled_subj": int(len(pool[conds[0]][seqs[0]][ks[0]])), "kstar": {}}

    for c in conds:
        for mname, fn in modes.items():
            row = {}
            for s in seqs:
                curve = {k: fn(v) for k, v in pool[c][s].items()}
                row[s] = {"curve": {str(k): value for k, value in curve.items()},
                          "kstar": {}}
                for eps in EPS:
                    hit = [k for k in sorted(curve) if curve[k] <= eps]
                    row[s]["kstar"]["%g" % eps] = hit[0] if hit else None
            res["kstar"]["%s@%s" % (c, mname)] = row

    # 等精度节省
    sav = {}
    for c in conds:
        for mname in modes:
            row = res["kstar"]["%s@%s" % (c, mname)]
            if "energy" not in row or "task_plain" not in row:
                continue
            for eps in EPS:
                ke = row["energy"]["kstar"]["%g" % eps]
                kt = row["task_plain"]["kstar"]["%g" % eps]
                if ke and kt:
                    sav.setdefault("%s@%s" % (c, mname), {})["%g" % eps] = {
                        "k_energy": ke, "k_task": kt, "saving_pct": (1 - kt / ke) * 100}
    res["saving"] = sav

    # 布局（用 pooled 最优 k 的 task_plain 前缀；各折取中位）
    meta = None
    rg = jl("REGION67.json")
    if rg:
        meta = rg.get("regions")
    lay = {}
    for c in ("nom",):
        for mname in ("mean", "q90"):
            row = res["kstar"]["%s@%s" % (c, mname)]["task_plain"]["kstar"]
            for eps in EPS:
                k = row["%g" % eps]
                if not k:
                    continue
                seq = [int(x) for x in jl("ORD67_f0.json")["orders"]["task_plain"]]
                if len(seq) < k:
                    continue
                lay["%s@%s@%g" % (c, mname, eps)] = {
                    "k": k, "regions": seq[:k], "patches": patch_report(seq[:k], meta)}
    res["layout"] = lay

    # 适用边界
    res["boundary"] = {c: {m: [e for e in EPS
                               if res["kstar"]["%s@%s" % (c, m)]["energy"]["kstar"]["%g" % e] is None]
                           for m in modes} for c in conds}
    json.dump(res, open(os.path.join(DEST, a.out), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("池化受试者 %d" % res["n_pooled_subj"])
    for c in conds:
        for mname in ("mean", "q90"):
            row = res["kstar"]["%s@%s" % (c, mname)]
            print("%s@%-4s " % (c, mname) + " ".join(
                "%s:%s/%s" % (e, row["task_plain"]["kstar"]["%g" % e],
                              row["energy"]["kstar"]["%g" % e]) for e in EPS))
    for kk, v in sav.items():
        print("节省 %s " % kk + " ".join("%s:%d→%d(%.0f%%)" % (e, x["k_energy"], x["k_task"],
                                                             x["saving_pct"])
                                        for e, x in v.items()))
    print("边界（不可达）:", {c: res["boundary"][c]["q90"] for c in conds})


if __name__ == "__main__":
    main()

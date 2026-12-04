# -*- coding: utf-8 -*-
r"""R67-D · 传感器逆向设计工具

输入：目标误差 ε（像素）、受试者级可靠性口径（mean / q90 / max）、读出预算上限 k_max
输出：
  1) 满足 (ε, 可靠性口径) 的**最少读出区域数 k\***，以及每个折的取值（给出保守值 max_F k\*）
  2) 具体空间布局：区域号 → 行带×列带（压力栅格 192×84，区域 16×14），并合并成若干"贴片"
  3) 相对能量布局的**等精度读出节省**：1 − k\*_cand / k\*_energy
  4) 预算受限模式：给定 k，哪个序列的误差最低

口径纪律：k\* 只用 `union==k` 的行（贪心序列长度不足 k 的行作废，R65 坑 #12）。

产物：r62_out/DESIGN67.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r65_layout as LY                 # noqa: E402

DEST = LY.DEST
NRG = LY.NRG
EPS = [16.0, 15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.5]


def jload(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def per_subj(d, sid):
    fe = np.asarray(d["frame_err"], float)
    sid = np.asarray(sid)
    return {int(s): float(np.nanmean(fe[sid == s])) for s in np.unique(sid)}


def crit(vals, mode):
    if mode == "mean":
        return float(np.mean(vals))
    if mode == "q90":
        return float(np.percentile(vals, 90))
    if mode == "max":
        return float(np.max(vals))
    raise ValueError(mode)


def patches(regs, meta):
    """把区域列表合并成"行带 × 列带"的贴片（相邻行合并，列取并集）。"""
    rows = {}
    for r in regs:
        m = meta[str(int(r))]
        rows.setdefault(m["row"], set()).add(m["col"])
    out = []
    for i in sorted(rows):
        cols = sorted(rows[i])
        # 合并连续列
        segs, cur = [], [cols[0]]
        for c in cols[1:]:
            if c == cur[-1] + 1:
                cur.append(c)
            else:
                segs.append((cur[0], cur[-1]))
                cur = [c]
        segs.append((cur[0], cur[-1]))
        for (c0, c1) in segs:
            out.append({"row_band": i, "col_band": [c0, c1],
                        "grid_rows": [int(16 * i), int(16 * (i + 1))],
                        "grid_cols": [int(14 * c0), int(14 * (c1 + 1))],
                        "n": sum(1 for r in regs if meta[str(int(r))]["row"] == i
                                 and c0 <= meta[str(int(r))]["col"] <= c1)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xeval", default="XEVAL67_f%d.json")
    ap.add_argument("--orders", default="task_plain,task_lcb,task_q20,energy,task_strict,riskw")
    ap.add_argument("--eps", default=",".join("%g" % e for e in EPS))
    ap.add_argument("--rel", default="mean,q90,max")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out", default="DESIGN67.json")
    a = ap.parse_args()

    meta = jload(os.path.join(DEST, "REGION67.json"))
    EPSL = [float(x) for x in a.eps.split(",")]
    names = [x for x in a.orders.split(",") if x]
    folds = [int(x) for x in a.folds.split(",")]

    # ---- 载入：per_fold[k][order] = 逐受试者误差 ----
    data = {}
    ks_all = None
    for F in folds:
        fn = a.xeval % F if "%d" in a.xeval else a.xeval
        b = jload(os.path.join(DEST, fn))
        if not b:
            continue
        sid = b.get("subj")
        ks = sorted(int(k[1:]) for k in b["eval"])
        ks_all = ks if ks_all is None else sorted(set(ks_all) & set(ks))
        d = {}
        for k in ks:
            key = "k%d" % k
            row = {}
            for nm in names:
                kk = nm if "/" in nm else "g/" + nm
                if kk not in b["eval"][key]:
                    cand = [x for x in b["eval"][key] if x.endswith("/" + nm)]
                    kk = cand[0] if cand else kk
                if kk in b["eval"][key] and b["eval"][key][kk]["union"] == k:
                    row[nm] = per_subj(b["eval"][key][kk], sid)
            if row:
                d[k] = row
        data[F] = d

    if not data or not ks_all:
        raise SystemExit("没有可用评估文件：先跑 r65_xeval.py 产出 XEVAL67_f*.json")

    res = {"eps": EPSL, "rel_modes": a.rel.split(","), "ks_available": ks_all,
           "orders": names, "kstar": {}, "saving": {}, "layout": {}, "budget_mode": {}}

    # ---- 1) k*(ε)：逐折、逐序列、逐可靠性口径 ----
    for mode in a.rel.split(","):
        for eps in EPSL:
            ent = {}
            for nm in names:
                kf = []
                for F, d in data.items():
                    hit = None
                    for k in ks_all:
                        if k not in d or nm not in d[k]:
                            continue
                        if crit(list(d[k][nm].values()), mode) <= eps:
                            hit = k
                            break
                    kf.append(hit)
                got = [x for x in kf if x is not None]
                if not got:
                    ent[nm] = {"kstar_median": None, "kstar_max": None, "per_fold": kf,
                               "reachable": 0}
                    continue
                ent[nm] = {"kstar_median": float(np.median(got)), "kstar_max": int(max(got)),
                           "per_fold": kf, "reachable": len(got),
                           "mean_err_at_kstar": None}
            base = ent.get("energy", {}).get("kstar_median")
            for nm in ent:
                v = ent[nm].get("kstar_median")
                ent[nm]["saving_vs_energy_pct"] = (
                    None if (v is None or not base) else (1 - v / base) * 100)
            res["kstar"]["%s@%.1fpx" % (mode, eps)] = ent

    # ---- 2) 布局：在最严可行 (口径, ε) 上，取 task_lcb（回退 task_plain/task_strict）的中位 k* 前缀 ----
    tgt = None
    for mode in ("q90", "mean", "max"):
        for eps in sorted(EPSL, reverse=True):          # 由宽到严，取第一个可达者 = 最严可行规格
            e = res["kstar"].get("%s@%.1fpx" % (mode, eps))
            if not e:
                continue
            for nm in ("task_lcb", "task_plain", "task_strict"):
                if e.get(nm, {}).get("kstar_median"):
                    tgt = (nm, mode, eps, int(round(e[nm]["kstar_median"])))
                    break
            if tgt:
                break
        if tgt:
            break
    if tgt:
        nm, mode, eps_t, k = tgt
        lay = {}
        for F in data:
            o = None
            for cand in ("ORD67_f%d.json" % F, "ORD66_f%d.json" % F):
                c = jload(os.path.join(DEST, cand))
                if c and nm in c.get("orders", {}):
                    o = c["orders"][nm]
                    break
            if o:
                lay["f%d" % F] = {"k": k, "regions": [int(x) for x in o[:k]],
                                  "patches": patches([int(x) for x in o[:k]], meta["regions"]),
                                  "labels": [meta["regions"][str(int(x))]["dominant"]
                                             for x in o[:k]]}
        res["layout"] = {"order": nm, "rel_mode": mode, "eps": eps_t, "k": k, "per_fold": lay}
        # 布局共识：跨折出现次数 ≥3 的区域
        from collections import Counter
        cnt = Counter()
        for F in lay:
            cnt.update(lay[F]["regions"])
        res["saving"] = {"consensus_regions": [int(r) for r, c in cnt.most_common() if c >= 3],
                         "counts": {str(int(r)): int(c) for r, c in cnt.most_common()},
                         "note": "跨折出现≥3次的区域=稳健贴点；只在1–2折出现的=折间不稳"}

    # ---- 3) 预算受限：给定 k，谁的误差最低 ----
    for k in [x for x in ks_all if x in (1, 2, 3, 4, 6, 8, 12, 16, 20, 24)]:
        row = {}
        for nm in names:
            v = [np.mean(list(data[F][k][nm].values())) for F in data
                 if k in data[F] and nm in data[F][k]]
            if v:
                row[nm] = {"err_px_mean": float(np.mean(v)), "per_fold": [round(x, 2) for x in v]}
        if row:
            best = min(row, key=lambda x: row[x]["err_px_mean"])
            for nm in row:
                row[nm]["rel_vs_best_pct"] = (row[nm]["err_px_mean"]
                                              / row[best]["err_px_mean"] - 1) * 100
            res["budget_mode"]["k%d" % k] = {"best": best, "rows": row}

    json.dump(res, open(os.path.join(DEST, a.out), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # ---- 打印 ----
    for mode in a.rel.split(","):
        print("\n== 可靠性口径 = %s ==" % mode)
        print("  %-14s" % "ε(px)" + "".join("%18s" % n for n in names))
        for eps in EPSL:
            e = res["kstar"]["%s@%.1fpx" % (mode, eps)]
            line = "  %-14g" % eps
            for nm in names:
                v = e.get(nm, {})
                if v.get("kstar_median") is None:
                    line += "%18s" % "—"
                else:
                    line += "%18s" % ("%d (%+.0f%%)" % (v["kstar_median"],
                                                        v["saving_vs_energy_pct"] or 0))
            print(line)
    if res["layout"]:
        L = res["layout"]
        print("\n== 布局（%s @ %s ≤ %.1f px, k=%d）==" % (L["order"], L["rel_mode"], L["eps"], L["k"]))
        for F, v in L["per_fold"].items():
            print("  %s: 区域 %s" % (F, v["regions"]))
            for p in v["patches"]:
                print("      贴片 行 %2d (栅格 %3d-%3d) × 列 %d-%d (栅格 %2d-%2d)  %d 个区域"
                      % (p["row_band"], p["grid_rows"][0], p["grid_rows"][1],
                         p["col_band"][0], p["col_band"][1],
                         p["grid_cols"][0], p["grid_cols"][1], p["n"]))
        print("  跨折共识（≥3 折）: %s" % res["saving"].get("consensus_regions"))
    print("\n== 预算受限（给定 k 的最优序列）==")
    for k, v in res["budget_mode"].items():
        print("  %-4s best=%-10s %s" % (k, v["best"],
                                        "  ".join("%s:%.2f(%+.1f%%)"
                                                  % (n, r["err_px_mean"], r["rel_vs_best_pct"])
                                                  for n, r in v["rows"].items())))
    print("\nsaved %s" % a.out)


if __name__ == "__main__":
    main()

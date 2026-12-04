# -*- coding: utf-8 -*-
"""R62 | 五折（x 多种子）结果聚合

读 r62_out/JAPI3_*.json，按 tag 模式筛出主结果，输出：
  - 每个预算的 折均值、折标准差、种子间标准差
  - 与参照（R61 的 r61_out/FOLD5.json）的逐预算差额
  - 逐关节误差（跨折平均）
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
import r63_japi3 as J3  # noqa: E402

KS = [1, 2, 4, 10, 20, 36, 72]
JN = J3.JN


def collect(patterns):
    out = {}
    for p in patterns:
        for f in glob.glob(os.path.join(DEST, p)):
            try:
                d = json.load(open(f, encoding="utf-8"))
            except Exception:
                continue
            tg = d.get("tag")
            if not tg:
                continue
            out[tg] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", default="JAPI3_m_f*.json")
    ap.add_argument("--ref", default="")
    ap.add_argument("--out", default="FOLD5_R62.json")
    a = ap.parse_args()
    D = collect(a.patterns.split(","))
    if not D:
        print("no runs matched", a.patterns)
        return

    # 组织成 (fold, seed) -> budgets
    cell = {}
    for tg, d in D.items():
        if "fold" not in d:
            continue
        cell.setdefault((int(d["fold"]), int(d.get("seed", 0))), []).append(d)
    folds = sorted({f for f, s in cell})
    seeds = sorted({s for f, s in cell})

    res = {"runs": len(D), "folds": folds, "seeds": seeds, "budget": {},
           "params": int(next(iter(D.values()))["params"])}
    print("runs %d  folds %s  seeds %s  params %d"
          % (len(D), folds, seeds, res["params"]))
    print("  k     mean       sd_fold    sd_seed    n")
    for k in KS:
        per_fold = []
        per_seed_all = []
        pj = []
        for f in folds:
            vals = []
            for s in seeds:
                for d in cell.get((f, s), []):
                    b = d["budgets"].get("k%d" % k)
                    if b:
                        vals.append(b["err"])
                        if b.get("per_joint"):
                            pj.append([b["per_joint"][j] for j in JN])
            if vals:
                per_fold.append(np.mean(vals))
                per_seed_all.extend(vals)
        if not per_fold:
            continue
        m = float(np.mean(per_fold))
        sdf = float(np.std(per_fold, ddof=1)) if len(per_fold) > 1 else 0.0
        sds = float(np.std(per_seed_all, ddof=1)) if len(per_seed_all) > 1 else 0.0
        res["budget"]["k%d" % k] = {"mean": m, "sd_fold": sdf, "sd_both": sds,
                                    "n": len(per_seed_all),
                                    "per_fold": [float(x) for x in per_fold]}
        if pj:
            pm = np.mean(np.array(pj), 0)
            res["budget"]["k%d" % k]["per_joint"] = {JN[j]: float(pm[j]) for j in range(len(JN))}
        print("  %-4d %.5f    %.5f   %.5f   %d" % (k, m, sdf, sds, len(per_seed_all)))

    if a.ref and os.path.exists(a.ref):
        r = json.load(open(a.ref, encoding="utf-8"))
        rmap = {"k4": "0.05", "k10": "0.14", "k20": "0.28", "k36": "0.50", "k72": "1.00"}
        res["ref"] = {"path": a.ref, "mean": r.get("mean")}
        print("\n  vs 参照 %s" % os.path.basename(a.ref))
        for k, rk in rmap.items():
            if k in res["budget"] and rk in (r.get("mean") or {}):
                mm = res["budget"][k]["mean"]
                rr = r["mean"][rk]
                res["budget"][k]["ref"] = rr
                res["budget"][k]["vs_ref_pct"] = (mm / rr - 1) * 100
                print("  %-4s  %.5f vs %.5f  %+.2f%%" % (k, mm, rr, (mm / rr - 1) * 100))

    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()

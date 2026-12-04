# -*- coding: utf-8 -*-
"""R55 | 出表：全读出基线、稀疏策略（按预算）、信息保留率。"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "_evidence", "r55_out")


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUTD, "res_*.json"))):
        d = json.load(open(f))
        rows.append(d)
    return rows


def main():
    rows = load()
    full = [d for d in rows if d.get("policy", "full") == "full" and d["model"] == "cnx"]
    vit = [d for d in rows if d.get("policy", "full") == "full" and d["model"] == "vit"]
    pol = [d for d in rows if d.get("policy", "full") != "full"]
    out = {}
    cb = json.load(open(os.path.join(OUTD, "CONST_BASELINE_f0.json")))
    const = cb["const_normerr"]
    out["const_baseline"] = const
    if full:
        e = np.array([d["test_normerr"] for d in full])
        out["full"] = {"n": len(e), "mean": round(float(e.mean()), 5),
                       "sd": round(float(e.std(ddof=1)), 5), "folds": [d["fold"] for d in full],
                       "cell": round(float(np.mean([d["test_cell"] for d in full])), 2)}
    if vit:
        e = np.array([d["test_normerr"] for d in vit])
        out["vit_full"] = {"n": len(e), "mean": round(float(e.mean()), 5),
                           "sd": round(float(e.std(ddof=1)), 5) if len(e) > 1 else 0.0,
                           "folds": [d["fold"] for d in vit],
                           "cell": round(float(np.mean([d["test_cell"] for d in vit])), 2),
                           "best_ep": [d["best_ep"] for d in vit]}
    # 稀疏
    tab = {}
    for d in pol:
        key = "%s@%.3f" % (d["policy"], d["budget"])
        tab.setdefault(key, []).append(d)
    out["sparse"] = {}
    ref = out["full"]["mean"] if "full" in out else None
    for k, v in sorted(tab.items()):
        e = np.array([d["test_normerr"] for d in v])
        ret = (const - e.mean()) / (const - ref) if ref else float("nan")
        out["sparse"][k] = {"n": len(e), "mean": round(float(e.mean()), 5),
                            "sd": round(float(e.std(ddof=1)), 5) if len(e) > 1 else 0.0,
                            "folds": [d["fold"] for d in v],
                            "cell": round(float(np.mean([d["test_cell"] for d in v])), 2),
                            "retention": round(float(ret), 3),
                            "vs_full_pct": round(float((e.mean() / ref - 1) * 100), 1)}
    with open(os.path.join(OUTD, "R55_TABLE.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    # 打印
    print("const baseline %.5f" % const)
    if "full" in out:
        print("FULL cnx   n=%d  %.5f +- %.5f  cell %.2f" % (out["full"]["n"], out["full"]["mean"], out["full"]["sd"], out["full"]["cell"]))
    if "vit_full" in out:
        print("FULL vit   n=%d  %.5f +- %.5f  cell %.2f  best_ep %s" % (out["vit_full"]["n"], out["vit_full"]["mean"], out["vit_full"]["sd"], out["vit_full"]["cell"], out["vit_full"]["best_ep"]))
    for k, v in out["sparse"].items():
        print("%-16s n=%d %.5f +- %.5f cell %5.2f  vs_full %+6.1f%%  retention %+5.1f%%" %
              (k, v["n"], v["mean"], v["sd"], v["cell"], v["vs_full_pct"], v["retention"] * 100))


if __name__ == "__main__":
    main()

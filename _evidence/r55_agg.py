# -*- coding: utf-8 -*-
"""R55 | 汇总：跨折均值/标准差，配对比较。"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "_evidence", "r55_out")


def agg_baseline(model):
    rs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUTD, "res_%s_f*_s*.json" % model)))]
    rs = [r for r in rs if r.get("policy", "full") == "full"]
    if not rs:
        return None
    e = np.array([r["test_normerr"] for r in rs])
    c = np.array([r["test_cell"] for r in rs])
    byc = np.array([[r["by_cov"][str(k)] for k in (0, 1, 2)] for r in rs])
    return {"model": model, "folds": len(rs), "normerr_mean": round(float(e.mean()), 5),
            "normerr_sd": round(float(e.std(ddof=1)), 5) if len(e) > 1 else 0.0,
            "cell_mean": round(float(c.mean()), 2), "cell_sd": round(float(c.std(ddof=1)), 2) if len(c) > 1 else 0.0,
            "by_cov_mean": [round(float(x), 5) for x in byc.mean(0)],
            "per_fold": [round(float(x), 5) for x in e]}


def agg_sparse(model):
    fs = sorted(glob.glob(os.path.join(OUTD, "sparse_%s_f*_s*.json" % model)))
    if not fs:
        return None
    rs = [json.load(open(f)) for f in fs]
    keys = sorted(rs[0]["res"].keys())
    out = {"model": model, "folds": len(rs), "policies": {}}
    for k in keys:
        v = np.array([r["res"][k]["normerr"] for r in rs])
        out["policies"][k] = {"mean": round(float(v.mean()), 5),
                              "sd": round(float(v.std(ddof=1)), 5) if len(v) > 1 else 0.0,
                              "per_fold": [round(float(x), 5) for x in v]}
    return out


def agg_policy(model="cnx", budget_tag=None):
    """同预算下不同布局的重训练对照（policy != full）。"""
    fs = [f for f in sorted(glob.glob(os.path.join(OUTD, "res_%s_f*_s*_*.json" % model)))]
    if not fs:
        return None
    import re
    rows = {}
    for f in fs:
        d = json.load(open(f))
        pol = d.get("policy", "full")
        b = d.get("budget", 1.0)
        if pol == "full":
            continue
        key = "%s@%.3f" % (pol, b)
        rows.setdefault(key, []).append((d["fold"], d["test_normerr"], d["test_cell"]))
    out = {}
    for k, v in rows.items():
        e = np.array([x[1] for x in v])
        out[k] = {"folds": [int(x[0]) for x in v], "mean": round(float(e.mean()), 5),
                  "sd": round(float(e.std(ddof=1)), 5) if len(e) > 1 else 0.0,
                  "cell": round(float(np.mean([x[2] for x in v])), 2)}
    return out


if __name__ == "__main__":
    res = {}
    for m in ("cnx", "vit"):
        b = agg_baseline(m)
        s = agg_sparse(m)
        if b:
            res["baseline_" + m] = b
            print("BASELINE %-4s folds %d  normerr %.5f +- %.5f  cell %.2f" %
                  (m, b["folds"], b["normerr_mean"], b["normerr_sd"], b["cell_mean"]))
        if s:
            res["sparse_" + m] = s
            print("SPARSE %s folds %d" % (m, s["folds"]))
            for k, v in s["policies"].items():
                print("   %-12s %.5f +- %.5f" % (k, v["mean"], v["sd"]))
    pol = agg_policy("cnx")
    if pol:
        res["policy_cnx"] = pol
        print("POLICY (retrained under layout)")
        for k, v in sorted(pol.items()):
            print("   %-16s %.5f +- %.5f  cell %.2f  folds %s" % (k, v["mean"], v["sd"], v["cell"], v["folds"]))
    with open(os.path.join(OUTD, "R55_AGG.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

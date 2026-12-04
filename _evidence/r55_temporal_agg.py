# -*- coding: utf-8 -*-
"""R55 | 汇总：鲁棒单模型下的分配策略、时序持久性与填补方式（五折 / 两预算）"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "_evidence", "r55_out")


def load(pat):
    return [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(OUTD, pat)))]


def agg_policies(recs):
    out = {}
    for r in recs:
        k = r["k"]
        for pol, v in r["res"].items():
            out.setdefault((k, pol), []).append((r["fold"], v["normerr"], v["cell"]))
    tab = {}
    for (k, pol), v in out.items():
        e = np.array([x[1] for x in v])
        c = np.array([x[2] for x in v])
        tab.setdefault(k, {})[pol] = {
            "n": len(v), "folds": [int(x[0]) for x in v],
            "mean": round(float(e.mean()), 5),
            "sd": round(float(e.std(ddof=1)), 5) if len(e) > 1 else 0.0,
            "cell": round(float(c.mean()), 2),
            "vals": [round(float(x[1]), 5) for x in v],
        }
    return tab


def paired(a, b):
    """同折配对差 a-b 的均值/sd/t"""
    d = a - b
    if len(d) < 2:
        return None
    return {"diff": round(float(d.mean()), 5), "sd": round(float(d.std(ddof=1)), 5),
            "t": round(float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), 2)}


def main():
    recs = load("temporal_cnx_f*_s0_k*.json")
    tab = agg_policies(recs)
    out = {"n_temporal_runs": len(recs), "by_budget": tab}

    # 配对比较（中心先验为参照）
    for k, d in tab.items():
        if "center" not in d:
            continue
        base = np.array(d["center"]["vals"])
        out.setdefault("paired_vs_center", {})[k] = {}
        for pol, v in d.items():
            if pol == "center" or len(v["vals"]) != len(base):
                continue
            out["paired_vs_center"][k][pol] = paired(np.array(v["vals"]), base)

    # 填补方式
    fills = load("fill_f*_b*.json")
    ft = {}
    for r in fills:
        k = r["k"]
        for key, v in r["res"].items():
            ft.setdefault((k, key), []).append((r["fold"], v["normerr"]))
    out["fill"] = {}
    for (k, key), v in ft.items():
        e = np.array([x[1] for x in v])
        out["fill"].setdefault(k, {})[key] = {"n": len(v), "mean": round(float(e.mean()), 5),
                                              "vals": [round(float(x[1]), 5) for x in v]}

    # 鲁棒单模型 vs 全输入端到端
    rob = [json.load(open(f, encoding="utf-8")) for f in
           sorted(glob.glob(os.path.join(OUTD, "res_cnx_f*_randmask20.json")))]
    if rob:
        e = np.array([r["test_normerr"] for r in rob])
        out["randmask_full_input"] = {"n": len(rob), "mean": round(float(e.mean()), 5),
                                      "sd": round(float(e.std(ddof=1)), 5) if len(e) > 1 else 0.0,
                                      "vals": [round(float(x), 5) for x in e]}
    aux = [json.load(open(f, encoding="utf-8")) for f in
           sorted(glob.glob(os.path.join(OUTD, "res_cnx_f*_randmask20_aux10.json")))]
    if aux:
        e = np.array([r["test_normerr"] for r in aux])
        out["aux10_full_input"] = {"n": len(aux), "mean": round(float(e.mean()), 5),
                                   "vals": [round(float(x), 5) for x in e]}

    with open(os.path.join(OUTD, "R55_TEMPORAL_AGG.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    for k, d in sorted(tab.items()):
        print("=== 预算 k=%d (%.1f%%) ===" % (k, 100 * k / 72))
        for pol, v in sorted(d.items(), key=lambda x: x[1]["mean"]):
            print("  %-11s %.5f +- %.5f  cell %5.2f  n=%d" % (pol, v["mean"], v["sd"], v["cell"], v["n"]))
    if "randmask_full_input" in out:
        print("全输入端到端（鲁棒模型）%.5f" % out["randmask_full_input"]["mean"])
    if "aux10_full_input" in out:
        print("全输入端到端（+重建辅助）%.5f" % out["aux10_full_input"]["mean"])
    for k, d in sorted(out.get("fill", {}).items()):
        print("=== 填补 k=%d ===" % k)
        for key, v in sorted(d.items(), key=lambda x: x[1]["mean"]):
            print("  %-16s %.5f (n=%d)" % (key, v["mean"], v["n"]))


if __name__ == "__main__":
    main()

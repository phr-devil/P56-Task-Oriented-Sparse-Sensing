# -*- coding: utf-8 -*-
"""R65-A · 复现性归因：把"跨批次差异"拆成可证伪的候选原因。

判据（先定后算，避免事后挑解释）：
  H1 并发/负载      : 同代码、同 threads、不同并发 → 预测逐位相同？
  H2 线程数         : 同代码、同 seed、仅 threads 不同 → 预测不同？
  H3 代码版本       : 参数量不同（R63 加入 dh 改变 RNG 消费）→ 预测必然不同？
  H4 算子确定性开关 : --det（interop=1 + use_deterministic_algorithms）是否改变数值？

输出：每个对比的 max|Δ|（逐元素，像素单位）与各预算相对差。
若 H1 的 max|Δ| == 0 且 H2 的 max|Δ| > 0，则"并发导致不可复现"被否证，
真正可控因素是线程数（配置项），而不是机器负载（环境噪声）。

产物：r62_out/DET_R65.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
KS = [1, 2, 4, 10, 20, 36, 72]


def load(tag):
    j = json.load(open(os.path.join(DEST, "JAPI3_%s.json" % tag), encoding="utf-8"))
    z = np.load(os.path.join(DEST, "pred_%s.npz" % tag))
    return j, z


def cmp(a, b):
    ja, za = load(a)
    jb, zb = load(b)
    row = {"a": a, "b": b,
           "params_a": ja.get("params"), "params_b": jb.get("params"),
           "threads_a": ja.get("env", {}).get("intra"), "threads_b": jb.get("env", {}).get("intra"),
           "det_a": ja.get("det"), "det_b": jb.get("det"),
           "budgets": {}}
    for k in KS:
        key = "pk%d" % k
        if key not in za or key not in zb:
            continue
        d = float(np.abs(za[key].astype(np.float64) - zb[key].astype(np.float64)).max())
        ea = ja["budgets"]["k%d" % k]["err"]
        eb = jb["budgets"]["k%d" % k]["err"]
        row["budgets"]["k%d" % k] = {"max_abs": d, "err_a": ea, "err_b": eb,
                                     "rel_pct": (eb / ea - 1.0) * 100.0,
                                     "bit_equal": d == 0.0}
    # 全预算逐位统计
    allzero = all(v["bit_equal"] for v in row["budgets"].values())
    row["all_bit_equal"] = bool(allzero)
    row["max_abs_all"] = max(v["max_abs"] for v in row["budgets"].values()) if row["budgets"] else None
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="rep_m_f0")
    ap.add_argument("--out", default="DET_R65.json")
    a = ap.parse_args()

    pairs = [
        ("H1_concurrency", "det5_a", "det5_b"),
        ("H1_concurrency", "det5_a", "det5_c"),
        ("H1_concurrency", "det5_a", "rep_m_f0"),      # 3 并发(本批 6 进程) vs 历史 5 并发
        ("H4_det_switch", "det5_a", "rep_m_f0"),
        ("H2_threads", "det5_a", "det3_a"),
        ("H2_threads", "det3_a", "det3_b"),
        ("H3_codever", "rep_m_f0", "m_f0s0"),
    ]
    out = {"base": a.base, "tests": []}
    seen = set()
    for name, x, y in pairs:
        if not (os.path.exists(os.path.join(DEST, "JAPI3_%s.json" % x)) and
                os.path.exists(os.path.join(DEST, "JAPI3_%s.json" % y))):
            print("skip (missing)", x, y, flush=True)
            continue
        r = cmp(x, y)
        r["hypothesis"] = name
        key = (name, x, y)
        if key in seen:
            continue
        seen.add(key)
        out["tests"].append(r)
        print("%-15s %-10s vs %-10s  threads %s/%s det %s/%s  params %s/%s  max|Δ|=%.4e  %s"
              % (name, x, y, r["threads_a"], r["threads_b"], r["det_a"], r["det_b"],
                 r["params_a"], r["params_b"], r["max_abs_all"],
                 "逐位相同" if r["all_bit_equal"] else "不同"), flush=True)
        print("     rel%%: " + "  ".join("%s %+.2f%%" % (k, v["rel_pct"])
                                        for k, v in r["budgets"].items()), flush=True)

    # 组内散布（3 个同配置副本）—— 若逐位相同则 sd=0
    for grp, tags in (("det5", ["det5_a", "det5_b", "det5_c"]),
                      ("det3", ["det3_a", "det3_b", "det3_c"])):
        if not all(os.path.exists(os.path.join(DEST, "JAPI3_%s.json" % t)) for t in tags):
            continue
        js = [json.load(open(os.path.join(DEST, "JAPI3_%s.json" % t), encoding="utf-8"))
              for t in tags]
        row = {}
        for k in KS:
            vals = [j["budgets"]["k%d" % k]["err"] for j in js]
            row["k%d" % k] = {"vals": vals, "sd": float(np.std(vals)), "range": float(max(vals) - min(vals))}
        out["spread_" + grp] = row
        print("%s 组内 3 副本 sd = %s" % (grp, {k: round(v["sd"], 8) for k, v in row.items()}),
              flush=True)

    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()

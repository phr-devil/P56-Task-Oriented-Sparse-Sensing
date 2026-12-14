# -*- coding: utf-8 -*-
"""R77-B · §8 统一统计汇总（把四份结果文件汇成一张可审判的表）。

原则
----
1. **预定义**比较族（families），先声明再看数；每族内部用 Holm 校正。
2. 只报三类量：绝对误差（px）、相对损伤（%）、主体级配对差（px + CI）。
   **不混不同分母**：px 差的相对化一律以该条件的名义误差为分母并显式写出来。
3. 等效/非劣判据**预先固定**：`TOL_PX = 0.5`、`TOL_REL = 0.02`。
   `|Δ| ≤ 0.5 px 且 |Δ|/nominal ≤ 2%` 判"等效"；否则报方向。
4. 固定 OOF 不确定性与重训不确定性分开：前者是 bootstrap CI（`ci`），
   后者是跨种子 sd（`seed_sd`，来自 topology 的 by-k 曲线）。

用法
----
>>> python r77b_stats.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r77_stats as ST              # noqa: E402

DEST = os.path.join(HERE, "r62_out")
TOL_PX = 0.5
TOL_REL = 0.02


def _load(name):
    p = os.path.join(DEST, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def verdict(mean_px, nominal_px, ci=None):
    if mean_px is None:
        return None
    rel = (mean_px / nominal_px) if nominal_px else None
    if abs(mean_px) <= TOL_PX and (rel is None or abs(rel) <= TOL_REL):
        v = "等效（落在预设容差内）"
    elif mean_px > 0:
        v = "前者更差"
    else:
        v = "前者更好"
    ci_excl = None
    if ci:
        ci_excl = (ci["lo"] > 0) or (ci["hi"] < 0)
    return {"delta_px": mean_px, "rel_pct": (100 * rel) if rel is not None else None,
            "ci": ci, "ci_excludes_zero": ci_excl, "verdict": v}


def family_topology(t):
    if not t:
        return None
    fam = {}
    tests = t.get("paired_tests", {})
    curves = t.get("summary", {}).get("curves", {})
    for pair, d in tests.items():
        a = pair.split("_minus_")[0]
        for k, v in d.get("by_k", {}).items():
            nom = curves.get(a, {}).get(k, {}).get("mean")
            fam["%s|k%s" % (pair, k)] = verdict(v["mean_px"], nom, v.get("ci"))
    # 跨种子 sd（重训不确定性）
    seed_sd = {}
    for v, d in curves.items():
        seed_sd[v] = {k: d[k]["sd"] for k in d if isinstance(d[k], dict)}
    hol = ST.holm([(k, tests[k2]["overall"]["p_t"])
                   for k2 in tests for k in [k2]
                   if tests[k2].get("overall", {}).get("p_t") is not None]) if tests else []
    return {"family": "拓扑与预处理（energy 布局，主体级配对）",
            "cells": fam, "holm": hol,
            "curves": curves,
            "seed_sd": seed_sd,
            "note": "L0=legacy+全局归一化（仅历史复现）；L1=legacy+训练折独立；"
                    "A1=anatomical+训练折独立；I1=independent+训练折独立"}


def family_decoders(d):
    if not d:
        return None
    fam = {}
    nominal = {}
    for r in d.get("rows", []):
        nominal["%s|%s|k%s" % (r["decoder"], r["kind"], r["k"])] = r["err_px"]
    hol_in = []
    for cell, sub in d.get("paired", {}).items():
        kind, k = cell.rsplit("_k", 1)
        for name, v in sub.items():
            a = name.split("_minus_")[0]
            nom = nominal.get("%s|%s|k%s" % (a, kind, k))
            key = "%s|%s" % (cell, name)
            fam[key] = verdict(v["mean_px"], nom, v.get("ci"))
            if v.get("p_t") is not None:
                hol_in.append((key, v["p_t"]))
    return {"family": "解码器架构（同算子、同 k、同布局、同外折）",
            "cells": fam, "holm": ST.holm(hol_in) if hol_in else [],
            "note": "只报 ridge/mlp 配对；cnn/gcnn 若跑过会自动出现在 rows 里"}


def family_granularity(d, decoder="mlp"):
    if not d or not d.get("kind_paired"):
        return None
    fam, hol_in = {}, []
    nominal = {}
    for r in d.get("rows", []):
        nominal["%s|%s|k%s" % (r["decoder"], r["kind"], r["k"])] = r["err_px"]
    for cell, v in d["kind_paired"].items():
        dec, rest = cell.split("|", 1)
        if dec != decoder:
            continue
        hi, tail = rest.split("_minus_", 1)
        lo, k = tail.rsplit("_k", 1)
        nom = nominal.get("%s|%s|k%s" % (decoder, hi, k))
        fam[cell] = verdict(v["mean_px"], nom, v.get("ci"))
        if v.get("p_t") is not None:
            hol_in.append((cell, v["p_t"]))
    return {"family": "测量粒度（同区域数 k，只有读数形式在变；解码器=%s）" % decoder,
            "cells": fam, "holm": ST.holm(hol_in) if hol_in else [],
            "note": "C-R 口径；同一布局（训练折能量 top-k），所以只有粒度变"}


def family_perturbation(p, decoder="japi"):
    if not p:
        return None
    fam, hol_in = {}, []
    tab = p.get("table", {})
    nom = {k.split("|")[2]: v["err_px"] for k, v in tab.items()
           if k.startswith(decoder + "|normal|")}
    for key, v in p.get("paired", {}).items():
        d_, cond, k = key.split("|")
        if d_ != decoder:
            continue
        fam[key] = verdict(v["mean_damage_px"], nom.get(k), v.get("ci"))
        if v.get("p_t") is not None:
            hol_in.append((key, v["p_t"]))
    return {"family": "扰动损伤（相对同折同 k 的 normal，解码器=%s）" % decoder,
            "cells": fam, "holm": ST.holm(hol_in) if hol_in else [],
            "ordering": {k: v for k, v in p.get("ordering", {}).items() if k.startswith(decoder)}}


def main():
    t = _load("R77B_TOPO.json") or _load("R77B_TOPO_SMOKE.json")
    d = _load("R77B_DECODERS.json")
    p = _load("R77B_PERT.json")
    c = _load("R77B_C3.json")
    out = {
        "version": "r77b-stats-v1",
        "tolerance": {"px": TOL_PX, "rel": TOL_REL,
                      "rule": "|Δ|<=0.5px 且 |Δ|/nominal<=2% 判等效（预先固定）"},
        "families": {
            "F1_topology": family_topology(t),
            "F2_decoders": family_decoders(d),
            "F3_granularity": family_granularity(d, "mlp"),
            "F4_perturbation": family_perturbation(p, "japi"),
        },
        "sources": {"topo": bool(t), "dec": bool(d), "pert": bool(p), "c3": bool(c)},
        "definitions": {
            "px": "主体等权欧氏误差的配对差（正 = 前者更差）",
            "ci": "主体级 bootstrap CI（固定 OOF 预测；不含重训方差）",
            "seed_sd": "跨种子 sd（重训不确定性），见 F1.seed_sd",
            "holm": "族内 Holm 校正后的 p",
            "no_mixed_denominator": "相对化分母一律是该条件下的名义误差，且已写出",
        },
    }
    if c:
        out["c3_headline"] = c.get("summary")
    pth = os.path.join(DEST, "R77B_STATS.json")
    with open(pth, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", pth)
    for k, v in out["families"].items():
        print(k, "cells:", len(v["cells"]) if v else 0)


if __name__ == "__main__":
    main()

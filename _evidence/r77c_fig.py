# -*- coding: utf-8 -*-
"""R77-C · 版本化绘图入口（FIGDATA77C + 面板 PNG）。

只画**有真实数据**的面板；缺数据就写 `status: pending`，不画假图。
与 R76 的 FIGDATA72 完全隔离（后者逐位未动），R77-B 的 FIGDATA77 也不覆盖。
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEST = os.path.join(HERE, "r62_out")
REL = os.path.join(HERE, "..", "_release")


def _load(name):
    p = os.path.join(DEST, name)
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def build():
    d = {"version": "figdata77c-v1",
         "note": ("R76 的 FIGDATA72.json 逐位未动；R77-B 的 FIGDATA77.json 未覆盖；"
                  "本文件只装 R77-C 新增结果"),
         "units": {"err": "px（主体等权，可见关节）",
                   "bedpress": "原生单位（质心坐标），不与 SLP 比较"},
         "definitions": {
             "R0": "名义误差（干净测量）",
             "damage": "R_h − R_0（同一主体、同一布局）",
             "tost": "双单侧检验，裕度 0.30 px（预先固定）"}}

    j = _load("R77C_JOINT.json")
    if j:
        d["B1_joint"] = {"status": "ready", "data": {
            "budgets": j["budgets"],
            "methods": list(j["summary"][str(j["budgets"][0])]),
            "err_px": {B: {m: j["summary"][B][m]["err_px"]["mean"] for m in j["summary"][B]}
                       for B in j["summary"]},
            "sd_px": {B: {m: j["summary"][B][m]["err_px"]["sd"] for m in j["summary"][B]}
                      for B in j["summary"]},
            "scalars": {B: {m: j["summary"][B][m]["scalars"] for m in j["summary"][B]}
                        for B in j["summary"]},
            "zero_info_px": float(np.mean([c["zero_info_px"] for c in j["cells"]]))}}
    else:
        d["B1_joint"] = {"status": "pending"}

    t = _load("R77C_TRANSFER.json")
    if t:
        d["B2_transfer"] = {"status": "ready", "data": {
            "spearman": {k: v["mean"] for k, v in t["spearman"].items()},
            "topk_overlap": {k: v["mean"] for k, v in t["topk_overlap"].items()},
            "gap_pct": {k: v["gap_pct"] for k, v in t["verdict"].items()}}}
    else:
        d["B2_transfer"] = {"status": "pending"}

    s = _load("R77C_STATS.json") or _load("R77C_STATS_TOPO.json")
    if s and s.get("topology"):
        cells = {}
        for lay, fam in s["topology"]["families"].items():
            for n, v in fam["cells"].items():
                cells[n] = {"mean": v["mean_px"], "lo": v["ci"]["lo"], "hi": v["ci"]["hi"],
                            "tost": v["tost"].get("p_tost"), "equiv": v["tost"].get("equiv")}
        d["B3_equivalence"] = {"status": "ready",
                               "data": {"margin_px": s["margin_px"], "cells": cells}}
    else:
        d["B3_equivalence"] = {"status": "pending"}

    if s and s.get("joint"):
        cells = {}
        for fam, v in s["joint"]["families"].items():
            for n, c in v["cells"].items():
                cells[n] = {"mean": c["mean_px"], "lo": c["ci"]["lo"], "hi": c["ci"]["hi"],
                            "p_holm": c.get("p_holm"), "claim": c.get("claim")}
        d["B3b_joint_equiv"] = {"status": "ready",
                                "data": {"margin_px": s["joint"]["margin"], "cells": cells}}
    else:
        d["B3b_joint_equiv"] = {"status": "pending"}

    i = _load("R77C_IACS.json")
    if i:
        d["B4_robust"] = {"status": "ready", "data": {
            "methods": list(i["summary"]),
            "nominal_px": {m: i["summary"][m]["nominal_px"]["mean"] for m in i["summary"]},
            "opt_worst_damage": {m: i["summary"][m]["opt_worst_damage"]["mean"]
                                 for m in i["summary"]},
            "test_worst_damage": {m: i["summary"][m]["test_worst_damage"]["mean"]
                                  for m in i["summary"]},
            "constraint_ok": {m: i["summary"][m]["constraint_ok_frac"] for m in i["summary"]},
            "H_opt": i["H_opt"], "H_test": i["H_test"], "eps_px": i["eps_px"]}}
    else:
        d["B4_robust"] = {"status": "pending"}

    b = _load("R77C_BEDPRESS.json")
    if b:
        d["B5_bedpress"] = {"status": "ready", "data": {
            "methods": list(b["summary"]),
            "err": {m: b["summary"][m]["err_px"] for m in b["summary"]},
            "sd": {m: b["summary"][m]["sd"] for m in b["summary"]},
            "budget": b["budget"], "grid": b["grid"]}}
    else:
        d["B5_bedpress"] = {"status": "pending"}

    sh = _load("R77C_SHARED_POS.json") or _load("R77C_SHARED.json")
    if sh:
        d["B6_decoders"] = {"status": "ready", "data": {
            "summary": sh["summary"], "position_effect": sh["position_effect"]}}
    else:
        d["B6_decoders"] = {"status": "pending"}
    return d


ORDER = ("energy", "uniform", "random", "greedy_fixed", "plain_ls",
         "random_search", "jago")


def render(outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    d = build()
    made = []

    b1 = d["B1_joint"]
    if b1["status"] == "ready":
        fig, axes = plt.subplots(1, len(b1["data"]["budgets"]),
                                 figsize=(4.6 * len(b1["data"]["budgets"]), 3.4),
                                 squeeze=False)
        for ax, B in zip(axes[0], b1["data"]["budgets"]):
            ms = [m for m in ORDER if m in b1["data"]["err_px"][str(B)]]
            v = [b1["data"]["err_px"][str(B)][m] for m in ms]
            e = [b1["data"]["sd_px"][str(B)][m] for m in ms]
            ax.barh(range(len(ms)), v, xerr=e, color="#4f7cac")
            ax.set_yticks(range(len(ms)))
            ax.set_yticklabels(ms, fontsize=8)
            ax.axvline(b1["data"]["zero_info_px"], ls="--", c="gray", lw=1)
            ax.set_xlabel("test error (px)")
            ax.set_title("B = %s scalars" % B, fontsize=9)
        p = os.path.join(outdir, "C1_joint.png")
        fig.tight_layout()
        fig.savefig(p, dpi=170)
        plt.close(fig)
        made.append(p)

    t = d["B2_transfer"]
    if t["status"] == "ready":
        fig, ax = plt.subplots(figsize=(5.4, 3.2))
        items = [(k, v) for k, v in t["data"]["gap_pct"].items() if "|value" in k]
        items.sort(key=lambda x: -x[1])
        ax.barh([k for k, _ in items][:14], [v for _, v in items][:14], color="#c0504d")
        ax.set_xlabel("transfer penalty vs own-granularity joint layout (%)")
        ax.set_title("single-region ranking is not a layout proxy", fontsize=9)
        p = os.path.join(outdir, "C2_transfer.png")
        fig.tight_layout()
        fig.savefig(p, dpi=170)
        plt.close(fig)
        made.append(p)

    b3 = d["B3_equivalence"]
    if b3["status"] == "ready":
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        keys = [k for k in b3["data"]["cells"] if "k12" in k]
        keys.sort()
        y = np.arange(len(keys))
        m = [b3["data"]["cells"][k]["mean"] for k in keys]
        lo = [b3["data"]["cells"][k]["mean"] - b3["data"]["cells"][k]["lo"] for k in keys]
        hi = [b3["data"]["cells"][k]["hi"] - b3["data"]["cells"][k]["mean"] for k in keys]
        ax.errorbar(m, y, xerr=[lo, hi], fmt="o", ms=3, lw=1, color="#333")
        ax.axvline(0, color="k", lw=0.8)
        for s in (-b3["data"]["margin_px"], b3["data"]["margin_px"]):
            ax.axvline(s, ls=":", color="#999")
        ax.set_yticks(y)
        ax.set_yticklabels(keys, fontsize=6)
        ax.set_xlabel("mean paired difference (px), dotted = ±margin")
        ax.set_title("B3 equivalence (TOST, margin pre-fixed)", fontsize=9)
        p = os.path.join(outdir, "C3_equivalence.png")
        fig.tight_layout()
        fig.savefig(p, dpi=170)
        plt.close(fig)
        made.append(p)

    b3b = d["B3b_joint_equiv"]
    if b3b["status"] == "ready":
        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        keys = sorted(b3b["data"]["cells"])
        y = np.arange(len(keys))
        m = [b3b["data"]["cells"][k]["mean"] for k in keys]
        lo = [b3b["data"]["cells"][k]["mean"] - b3b["data"]["cells"][k]["lo"] for k in keys]
        hi = [b3b["data"]["cells"][k]["hi"] - b3b["data"]["cells"][k]["mean"] for k in keys]
        col = ["#c0504d" if v > 0 else "#4f7cac" for v in m]
        ax.errorbar(m, y, xerr=[lo, hi], fmt="o", ms=3, lw=1, color="#333")
        for xi, yi, c in zip(m, y, col):
            ax.plot([xi], [yi], "o", ms=4, color=c)
        ax.axvline(0, color="k", lw=0.8)
        for v in (-b3b["data"]["margin_px"], b3b["data"]["margin_px"]):
            ax.axvline(v, ls=":", color="#999")
        ax.set_yticks(y)
        ax.set_yticklabels(keys, fontsize=6)
        ax.set_xlabel("JAGO minus baseline (px), negative = JAGO better")
        ax.set_title("B3b joint-optimisation family (TOST margin 0.30 px)", fontsize=9)
        p = os.path.join(outdir, "C6_joint_equiv.png")
        fig.tight_layout()
        fig.savefig(p, dpi=170)
        plt.close(fig)
        made.append(p)

    b4 = d["B4_robust"]
    if b4["status"] == "ready":
        fig, ax = plt.subplots(figsize=(5.4, 3.2))
        ms = b4["data"]["methods"]
        x = np.arange(len(ms))
        ax.bar(x - 0.2, [b4["data"]["nominal_px"][m] for m in ms], 0.4, label="nominal")
        ax.bar(x + 0.2, [b4["data"]["nominal_px"][m] + b4["data"]["opt_worst_damage"][m]
                         for m in ms], 0.4, label="worst-case (opt set)")
        ax.set_xticks(x)
        ax.set_xticklabels(ms, rotation=20, fontsize=7)
        ax.set_ylabel("px")
        ax.set_title("B4 robust design: nominal vs worst-case", fontsize=9)
        ax.legend(fontsize=7)
        p = os.path.join(outdir, "C4_robust.png")
        fig.tight_layout()
        fig.savefig(p, dpi=170)
        plt.close(fig)
        made.append(p)

    b5 = d["B5_bedpress"]
    if b5["status"] == "ready":
        fig, ax = plt.subplots(figsize=(4.6, 3.0))
        ms = [m for m in ("energy", "uniform", "random", "greedy_fixed", "jago")
              if m in b5["data"]["err"]]
        ax.bar(range(len(ms)), [b5["data"]["err"][m] for m in ms],
               yerr=[b5["data"]["sd"][m] for m in ms], color="#6a9f58")
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels(ms, rotation=20, fontsize=7)
        ax.set_ylabel("centroid error (native units)")
        ax.set_title("B5 BedPress external check (B=%d)" % b5["data"]["budget"], fontsize=9)
        p = os.path.join(outdir, "C5_bedpress.png")
        fig.tight_layout()
        fig.savefig(p, dpi=170)
        plt.close(fig)
        made.append(p)

    p = os.path.join(REL, "FIGDATA77C.json")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    print("wrote", p)
    for m in made:
        print("  fig", m)
    return made


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", default=None)
    a = ap.parse_args()
    if a.render:
        render(a.render)
    else:
        print(json.dumps({k: (v.get("status") if isinstance(v, dict) and "status" in v else "meta")
                          for k, v in build().items()}, ensure_ascii=False, indent=1))

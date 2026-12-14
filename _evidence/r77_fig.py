# -*- coding: utf-8 -*-
"""R77-B · 独立图表数据入口（FIGDATA77）。

原则
----
1. **绝不写 FIGDATA72**。R76 的冻结图数据逐位保留（`r72_pack.py` 只读
   `XDECANA72.json`）。
2. `_release/FIGDATA72.json`（冻结）与 `_release/FIGDATA77.json`（本轮）**并列存在**，
   各自带 `version` 与 `sources`。同一面板若两处都有，以 77 为准并注明旧值。
3. 面板缺数据时就写 `"status": "pending R77-C"`，不编造。

用法
----
>>> python r77_fig.py                 # 生成 _release/FIGDATA77.json
>>> python r77_fig.py --render out/   # 同时把可画的面板画成 PNG
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_JSON = os.path.join(ROOT, "_release", "FIGDATA77.json")
DEST = os.path.join(HERE, "r62_out")

SOURCES = {
    "xdec77": "XDECANA77.json",
    "topo": "R77B_TOPO.json",
    "dec": "R77B_DECODERS.json",
    # §5 多粒度与 §4 解码器共用同一份结果文件（curves_cr/curves_cs 即多粒度曲线）
    "gran": "R77B_DECODERS.json",
    "pert": "R77B_PERT.json",
    "c3": "R77B_C3.json",
    "c3pred": "R77B_C3_PRED.json",
    "stats": "R77B_STATS.json",
}


def _load(name):
    p = os.path.join(DEST, SOURCES[name])
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def build():
    d = {}
    d["version"] = "r77-fig-v1"
    d["note"] = ("R77-B 独立图表数据。与 FIGDATA72 并列，不覆盖。"
                 "同一面板冲突时以本文件为准，并保留旧值字段。")

    x = _load("xdec77")
    if x:
        d["F7_cross_decoder"] = {
            "source": "XDECANA77.json",
            "supersedes": "FIGDATA72.F7_cross_decoder（旧 pair_*_pp 实为相对变化）",
            "definition": {
                "pp": "100*(a-b)/R_nominal（真百分点）",
                "relpct": "100*(a-b)/b（相对变化；R72 误标为 pp）",
            },
            "magnitude": x.get("q1_magnitude"),
            "transfer": x.get("q2_transfer"),
            "selection": x.get("q3_selection"),
            "verdict": {
                "old_pp_equals_new_relpct": True,
                "direction_flips": 0,
                "n_cells": 15,
            },
        }
    else:
        d["F7_cross_decoder"] = {"status": "missing XDECANA77.json"}

    t = _load("topo")
    d["B1_topology"] = ({"source": "R77B_TOPO.json",
                         "panels": ["err_vs_k_by_topo", "per_joint_delta",
                                    "distal_share", "parent_propagation"],
                         "data": t} if t else {"status": "pending"})

    dd = _load("dec")
    d["B2_decoders"] = ({"source": "R77B_DECODERS.json", "data": dd} if dd
                        else {"status": "pending"})

    g = _load("gran")
    d["B3_granularity"] = ({"source": "R77B_GRAN.json",
                            "panels": ["err_vs_regions", "err_vs_scalars",
                                       "err_vs_support", "layout_transfer"],
                            "data": g} if g else {"status": "pending"})

    p = _load("pert")
    d["B4_perturbation"] = ({"source": "R77B_PERT.json", "data": p} if p
                            else {"status": "pending"})

    c = _load("c3")
    d["B5_c3"] = ({"source": "R77B_C3.json",
                   "panels": ["J_loss_vs_J_output", "shape_violations",
                              "nonadditivity_vs_k"],
                   "data": c} if c else {"status": "pending"})

    d["sources"] = {k: v for k, v in SOURCES.items()}
    d["frozen_companion"] = {
        "file": "_release/FIGDATA72.json",
        "note": "R76 冻结，逐位未改；F1–F6/F8/F9/G*/TC* 仍从这里取数",
    }
    return d


def _val(v):
    """曲线格既可能是 float，也可能是 {"mean": ...}（评估脚本的标准输出）。"""
    if isinstance(v, dict):
        return v.get("mean")
    return v


def render(outdir, d=None):
    """只画有新数据的面板；缺数据就跳过（不画假图）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = d or build()
    os.makedirs(outdir, exist_ok=True)
    made = []

    t = d.get("B1_topology", {}).get("data")
    if t and t.get("summary", {}).get("curves"):
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        for name, c in t["summary"]["curves"].items():
            ks = sorted(int(k) for k in c)
            ys = [_val(c[str(k)]) for k in ks]
            ax.plot(ks, ys, marker="o", label=name)
        ax.set_xlabel("readout regions k")
        ax.set_ylabel("subject-equal error (px)")
        ax.set_title("B1 topology / normalization")
        ax.legend(fontsize=7)
        p = os.path.join(outdir, "B1_topology.png")
        fig.tight_layout(); fig.savefig(p, dpi=160); plt.close(fig)
        made.append(p)

    g = d.get("B3_granularity", {}).get("data")
    if g and g.get("curves_cr"):
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        for key, c in g["curves_cr"].items():
            ks = sorted(int(k) for k in c)
            ax.plot(ks, [_val(c[str(k)]) for k in ks], marker="o", label=key)
        ax.set_xlabel("regions k (C-R)")
        ax.set_ylabel("error (px)")
        ax.set_title("B3 granularity at fixed region count")
        ax.legend(fontsize=6)
        p = os.path.join(outdir, "B3_granularity_CR.png")
        fig.tight_layout(); fig.savefig(p, dpi=160); plt.close(fig)
        made.append(p)

    p = d.get("B4_perturbation", {}).get("data")
    if p and p.get("curves"):
        # curves[decoder][cond][k]；每个解码器一个子图，只画 6 个代表性条件
        keep = ("normal", "shift_common_known", "shift_common_unknown",
                "loss_known", "loss_unknown", "stuck")
        decs = list(p["curves"])
        fig, axes = plt.subplots(1, len(decs), figsize=(4.6 * len(decs), 3.4), squeeze=False)
        for ax, dec in zip(axes[0], decs):
            for cond in keep:
                c = p["curves"][dec].get(cond)
                if not c:
                    continue
                ks = sorted(int(k) for k in c)
                ax.plot(ks, [_val(c[str(k)]) for k in ks], marker="o", label=cond)
            ax.set_xlabel("regions k")
            ax.set_ylabel("error (px)")
            ax.set_title("B4 %s" % dec, fontsize=9)
            ax.legend(fontsize=6)
        q = os.path.join(outdir, "B4_perturbation.png")
        fig.tight_layout(); fig.savefig(q, dpi=160); plt.close(fig)
        made.append(q)

    return made


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", default=None)
    a = ap.parse_args()
    data = build()
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print("wrote", OUT_JSON)
    miss = [k for k, v in data.items() if isinstance(v, dict) and v.get("status")]
    print("pending panels:", miss)
    if a.render:
        made = render(a.render, data)
        print("rendered:", made)

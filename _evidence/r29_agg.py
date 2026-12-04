# -*- coding: utf-8 -*-
"""R29 汇总：只在**共同折**上做配对比较（R28 解析 / VoI / ReLACS 适配 / ACTS 重实现）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DBS = {"D1": "d1", "EGO": "ego", "STAG": "stag"}


def r28_perfold(tag, budget=18):
    f = HERE / f"R28E_{tag}_b{budget}.json"
    if not f.exists():
        return {}
    d = json.load(open(f, encoding="utf-8"))
    out = {}
    for r in d["selected"].get("log", []):
        out[str(r["fold"])] = float(r["outer"])
    return out


def base_perfold(tag):
    d = json.load(open(HERE / "R28_BASE_PERFOLD.json", encoding="utf-8"))[tag]
    return {str(k): min(a, b) for k, a, b in
            zip(d["folds"], d["half2_mean"], d["half2_ucb"])}


def load(pat, key):
    out = {}
    for f in sorted(HERE.glob(pat)):
        d = json.load(open(f, encoding="utf-8"))
        for k, v in d.get("perfold", {}).items():
            if key in v:
                out[k] = float(v[key])
        if "arms" in d and key in d["arms"]:
            out.update({k: float(x) for k, x in d["arms"][key].items()})
    return out


def stats(a, b, name):
    ks = sorted(set(a) & set(b), key=lambda x: (len(x), x))
    if len(ks) < 1:
        return None
    x = np.array([a[k] for k in ks])
    y = np.array([b[k] for k in ks])
    d = x - y
    t = (float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
         if len(d) > 1 and d.std(ddof=1) > 0 else float("nan"))
    return {"arm": name, "n": len(ks), "mean": round(float(x.mean()), 5),
            "ref": round(float(y.mean()), 5),
            "rel": round(float(d.mean() / y.mean()), 4),
            "win": f"{int((d<0).sum())}/{len(d)}", "t": round(t, 2)}


def main():
    rows = []
    for tag in DBS:
        U = "D1" if tag == "D1" else tag
        r28 = r28_perfold(U)
        bm = base_perfold(tag)
        arms = {}
        for key, pat in [("voi", "R29V_*.json"), ("nn_fix", "R29NN_*_b18_f10.json"),
                         ("nn_lrn", "R29NN_*_b18_f10.json"),
                         ("acts_adaptive", "R29A_ACTS_*_b18.json")]:
            arms[key] = load(pat, key)
        for k, v in [("nn_fix3", load("R29NN_%s_b18.json" % tag, "joint_fix")),
                     ("nn_lrn3", load("R29NN_%s_b18.json" % tag, "joint_lrn"))]:
            arms[k] = v
        print(f"\n### {tag}  (R28 解析折数 {len(r28)}, 基线折数 {len(bm)})")
        for name in ["nn_fix3", "nn_lrn3", "voi", "acts_adaptive"]:
            a = arms.get(name) or {}
            if not a:
                continue
            for ref, rn in [(r28, "R28解析"), (bm, "strong基线")]:
                s = stats(a, ref, f"{name} vs {rn}")
                if s:
                    print("  ", json.dumps(s, ensure_ascii=False))
                    rows.append(dict(db=tag, **s))
    (HERE / "R29_AGG.json").write_text(json.dumps(rows, ensure_ascii=False,
                                                  indent=1), encoding="utf-8")
    print("\nsaved R29_AGG.json")


if __name__ == "__main__":
    main()

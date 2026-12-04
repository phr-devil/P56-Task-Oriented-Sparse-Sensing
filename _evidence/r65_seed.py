# -*- coding: utf-8 -*-
"""R65-A · 训练变异（种子）尺度：同配置、同线程数、只变随机种子。

用途：R64 把 ~1% 级结论判为"未分辨"，依据是"逐折 sd 1.8%"，但那个 sd 混了
代码版本差异与线程数差异。真实的**训练变异**应由同代码、同线程数、不同种子给出。
本脚本给出这个尺度，并把既有结论按 |Δ|/种子sd 重新分级。

产物：r62_out/SEED_R65.json
"""
import argparse
import json
import os
import sys

import numpy as np

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out")
KS = [1, 2, 4, 10, 20, 36, 72]

# 需要重判的既有结论（相对基线的 Δ%，正=变差）
CLAIMS = {
    "noattn(k=72)": {72: 8.36},
    "nochain(k=20)": {20: -1.48},
    "gchain_o(k=20)": {20: -1.17},
    "dirfield_gated(k=4)": {4: -3.15},
    "dirfield_gated(k=72)": {72: 9.16},
    "adapter(k=1)": {1: 0.01},
    "layout_task_r63(k=4)": {4: -1.92},
}


def load(tag, fold):
    p = os.path.join(DEST, "JAPI3_%s.json" % tag)
    if not os.path.exists(p):
        p = os.path.join(DEST, "JAPI3_%s_f%d.json" % (tag, fold))
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding="utf-8"))
    return {k: d["budgets"]["k%d" % k]["err"] for k in KS if "k%d" % k in d["budgets"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--base", default="rep_m")
    ap.add_argument("--seeds", default="sd1_f0,sd2_f0")
    ap.add_argument("--out", default="SEED_R65.json")
    a = ap.parse_args()

    b = load(a.base, a.fold)
    if b is None:
        print("基线缺失"); return
    rows, per = {}, {}
    for s in [x for x in a.seeds.split(",") if x]:
        v = load(s, a.fold)
        if v is None:
            print("  [缺] %s" % s); continue
        per[s] = v
    res = {"fold": a.fold, "base": a.base, "seeds": list(per), "budget": {}}
    for k in KS:
        vals = [per[s][k] for s in per]
        dev = [(per[s][k] / b[k] - 1) * 100 for s in per]
        sd_abs = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        res["budget"]["k%d" % k] = {
            "base_err": b[k], "seed_err": vals,
            "seed_rel_pct": [round(x, 3) for x in dev],
            "seed_sd_abs": sd_abs,
            "seed_sd_pct": float(sd_abs / b[k] * 100),
            "seed_range_pct": float(max(dev) - min(dev))}
        print("k=%-3d base %.5f  seeds %s  Δ%% %s  sd %.3f%% (range %.2f)"
              % (k, b[k], ["%.5f" % v for v in vals],
                 ["%+.2f" % x for x in dev],
                 sd_abs / b[k] * 100, max(dev) - min(dev)))

    print("\n既有结论重判（|Δ| / 种子sd）：")
    res["claims"] = {}
    for name, kv in CLAIMS.items():
        out = {}
        for k, dlt in kv.items():
            sd = res["budget"]["k%d" % k]["seed_sd_pct"]
            r = abs(dlt) / sd if sd > 0 else float("inf")
            verdict = "可分辨" if r >= 2 else ("边缘" if r >= 1 else "未分辨")
            out["k%d" % k] = {"delta_pct": dlt, "seed_sd_pct": round(sd, 3),
                              "ratio": round(r, 2), "verdict": verdict}
            print("  %-22s Δ%+6.2f%%  sd %.2f%%  比值 %5.2f×  → %s"
                  % (name, dlt, sd, r, verdict))
        res["claims"][name] = out

    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved %s" % a.out)


if __name__ == "__main__":
    main()

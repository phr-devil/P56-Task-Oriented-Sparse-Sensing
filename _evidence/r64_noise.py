# -*- coding: utf-8 -*-
"""R64 | 复现噪声地板：同配置、同并发协议的两次独立训练之间的差异

背景（R64 发现）：CPU 多线程训练的浮点归约顺序随**实际线程团队规模**变化，
而团队规模又随机器负载变化。因此"同一配置、同一 seed"在不同并发下结果不同
（实测 fold0 k=72 相差 −2.8%、fold1 相差 −5.8%，而两种并发各自内部逐位相同）。

本脚本给出**每个预算的噪声地板**：同一配置两次独立训练（同为 5 进程 × 5 线程）的逐折差异，
再把它与各机制效应并排，回答"哪些效应大于噪声"。

用法：
  python r64_noise.py --a "JAPI3_m_f*s0.json" --b "JAPI3_rep_m_f*.json" --out NOISE_R64.json
"""
import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
KS = [1, 2, 4, 10, 20, 36, 72]


def load(pattern):
    out = {}
    for f in sorted(glob.glob(os.path.join(DEST, pattern))):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        fold = int(d.get("fold", -1))
        if fold < 0:
            continue
        out[fold] = {k: float(d["budgets"]["k%d" % k]["err"])
                     for k in KS if "k%d" % k in d["budgets"]}
    return out


def compare(A, B, label):
    folds = sorted(set(A) & set(B))
    if not folds:
        return None
    r = {"label": label, "folds": folds, "budget": {}}
    print("\n[%s]  folds=%s" % (label, folds))
    print("  k     mean(A)   mean(B)    Δ%%_mean   Δ%%_per_fold            sd   max|Δ|")
    for k in KS:
        fa = [A[f][k] for f in folds if k in A[f]]
        fb = [B[f][k] for f in folds if k in B[f]]
        if len(fa) != len(fb) or not fa:
            continue
        rel = np.array([(b / a - 1) * 100 for a, b in zip(fa, fb)])
        r["budget"]["k%d" % k] = {
            "mean_a": float(np.mean(fa)), "mean_b": float(np.mean(fb)),
            "rel_mean_pct": float(rel.mean()), "rel_per_fold_pct": [float(x) for x in rel],
            "rel_sd": float(rel.std(ddof=1)) if len(rel) > 1 else 0.0,
            "rel_max_abs": float(np.abs(rel).max())}
        print("  %-4d %.5f   %.5f   %+6.2f%%   [%s]  %.2f  %.2f"
              % (k, np.mean(fa), np.mean(fb), rel.mean(),
                 " ".join("%+.1f" % x for x in rel), r["budget"]["k%d" % k]["rel_sd"],
                 np.abs(rel).max()))
    sds = [r["budget"]["k%d" % k]["rel_sd"] for k in KS if "k%d" % k in r["budget"]]
    if sds:
        r["noise_floor_sd_pct"] = float(np.mean(sds))
        r["noise_floor_max_abs_pct"] = float(max(
            r["budget"]["k%d" % k]["rel_max_abs"] for k in KS if "k%d" % k in r["budget"]))
        print("  → 噪声地板：逐折 sd 均值 %.2f%%，最大单折偏差 %.2f%%"
              % (r["noise_floor_sd_pct"], r["noise_floor_max_abs_pct"]))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="JAPI3_m_f*s0.json")
    ap.add_argument("--b", default="JAPI3_rep_m_f*.json")
    ap.add_argument("--also", default="JAPI3_dg_h_f*.json",
                    help="与 A 同并发跑出的机制组，用噪声地板判定其效应是否可信")
    ap.add_argument("--out", default="NOISE_R64.json")
    a = ap.parse_args()

    A = load(a.a)
    B = load(a.b)
    res = {"a": a.a, "b": a.b, "text": "同配置两次独立训练（5 进程 × 5 线程）的逐折差异"}
    r0 = compare(A, B, "复现噪声（A=历史 m_*, B=重跑 rep_m_*）")
    if not r0:
        print("no overlapping folds")
        return
    res["reproducibility"] = r0

    if a.also:
        C = load(a.also)
        r1 = compare(A, C, "机制组 vs A（%s）" % a.also)
        if r1:
            res["mechanism"] = r1
            # 效应 / 噪声 比
            ratios = {}
            for k in KS:
                kk = "k%d" % k
                if kk in r1["budget"] and kk in r0["budget"]:
                    sd = r0["budget"][kk]["rel_sd"]
                    ratios[kk] = {
                        "effect_pct": r1["budget"][kk]["rel_mean_pct"],
                        "noise_sd_pct": sd,
                        "ratio": (abs(r1["budget"][kk]["rel_mean_pct"]) / sd) if sd > 1e-9 else None}
            res["effect_over_noise"] = ratios
            print("\n效应 / 噪声（|Δ%| / 噪声 sd），>2 才算稳")
            for k in KS:
                kk = "k%d" % k
                if kk in ratios:
                    q = ratios[kk]
                    print("  %-4s 效应 %+6.2f%%  噪声 %.2f%%  比 %s"
                          % (kk, q["effect_pct"], q["noise_sd_pct"],
                             ("%.1f" % q["ratio"]) if q["ratio"] is not None else "--"))

    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()

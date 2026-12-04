# -*- coding: utf-8 -*-
"""R64 | 覆盖率门控方向场的统一比较

读 r62_out/JAPI3_*.json，输出三组对照：
  main  : 主线 JAPI3_m_f{0..4}s0（五折）
  dir   : 无条件方向场 JAPI3_dir_f{0,1}（两折，R63）
  dgh   : 硬门控方向场（1{cov<0.24}）JAPI3_dg_h_f{0..4}（五折，R64）
可选 dgs（软门控 (1-cov)）JAPI3_dg_s_f{0..4}。

关键判据（R63 §10 NEXT-1）：门控应"保住 k<=4 的收益，同时消除 k>=20 的惩罚"。
因此除逐预算均值外，还打印两个区间汇总：
  low  = k<=4 的相对变化均值
  high = k>=20 的相对变化均值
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


def load(patterns):
    """patterns: 逗号分隔的通配；返回 {fold: {k: err}}"""
    out = {}
    for p in patterns.split(","):
        for f in sorted(glob.glob(os.path.join(DEST, p))):
            try:
                d = json.load(open(f, encoding="utf-8"))
            except Exception:
                continue
            fold = int(d.get("fold", -1))
            if fold < 0:
                continue
            out.setdefault(fold, {})
            for k in KS:
                b = d["budgets"].get("k%d" % k)
                if b:
                    out[fold][k] = float(b["err"])
    return out


def table(name, G, base, folds=None):
    """返回 {k: mean} 与 {k: pct_vs_base}，folds 为与 base 对齐的折子集"""
    fs = sorted(G)
    if folds is not None:
        fs = [f for f in fs if f in folds]
    if not fs:
        return None
    r = {"name": name, "folds": fs, "mean": {}, "pct": {}}
    for k in KS:
        vs = [G[f][k] for f in fs if k in G[f]]
        bs = [base[f][k] for f in fs if k in base.get(f, {})]
        if not vs:
            continue
        r["mean"][k] = float(np.mean(vs))
        if bs and len(bs) == len(vs):
            r["pct"][k] = float((np.mean(vs) / np.mean(bs) - 1) * 100)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="JAPI3_m_f*s0.json")
    ap.add_argument("--dir", default="JAPI3_dir_f[01].json")
    ap.add_argument("--dgh", default="JAPI3_dg_h_f*.json")
    ap.add_argument("--dgs", default="JAPI3_dg_s_f*.json")
    ap.add_argument("--out", default="GATE_R64.json")
    a = ap.parse_args()

    M = load(a.main)
    D = load(a.dir)
    H = load(a.dgh)
    S = load(a.dgs)
    if not H:
        print("no gated runs matched", a.dgh)
        return
    res = {"main_folds": sorted(M), "dir_folds": sorted(D), "dgh_folds": sorted(H),
           "dgs_folds": sorted(S), "tables": {}}

    def show(t):
        if not t:
            return
        print("\n[%s]  folds=%s" % (t["name"], t["folds"]))
        print("  k     mean      vs main")
        for k in KS:
            if k not in t["mean"]:
                continue
            p = t["pct"].get(k)
            print("  %-4d %.5f   %s" % (k, t["mean"][k], ("%+.2f%%" % p) if p is not None else "  --"))
        lo = [t["pct"][k] for k in KS if k <= 4 and k in t["pct"]]
        hi = [t["pct"][k] for k in KS if k >= 20 and k in t["pct"]]
        if lo and hi:
            print("  Σ low(k<=4) %+.2f%%   Σ high(k>=20) %+.2f%%"
                  % (float(np.mean(lo)), float(np.mean(hi))))
            t["low_mean_pct"] = float(np.mean(lo))
            t["high_mean_pct"] = float(np.mean(hi))

    for nm, G in (("main", M), ("dir_ungated", D), ("dirgate_hard", H), ("dirgate_soft", S)):
        if not G:
            continue
        t = table(nm, G, M)
        res["tables"][nm] = t
        show(t)
        # 两折对齐（与 R63 的 dir 证据同折）
        if nm != "main" and D:
            common = sorted(set(G) & set(D))
            if len(common) >= 2:
                tb = table(nm + "_vs_dir@samefolds", G, D, folds=common)
                res["tables"][nm + "_vs_dir@samefolds"] = tb
                show(tb)

    # 关键判据：门控是否把高预算的惩罚压回 0 附近
    if "dir_ungated" in res["tables"] and "dirgate_hard" in res["tables"]:
        du = res["tables"]["dir_ungated"]
        dh = res["tables"]["dirgate_hard"]
        ks = [k for k in KS if k in du["pct"] and k in dh["pct"]]
        if ks:
            res["criterion"] = {
                "high_ungated_pct": float(np.mean([du["pct"][k] for k in ks if k >= 20])),
                "high_gated_pct": float(np.mean([dh["pct"][k] for k in ks if k >= 20])),
                "low_ungated_pct": float(np.mean([du["pct"][k] for k in ks if k <= 4])),
                "low_gated_pct": float(np.mean([dh["pct"][k] for k in ks if k <= 4])),
            }
            c = res["criterion"]
            print("\n判据（k>=20 惩罚应被消除，k<=4 收益应保留）")
            print("  high: 无条件 %+.2f%% -> 门控 %+.2f%%" % (c["high_ungated_pct"], c["high_gated_pct"]))
            print("  low : 无条件 %+.2f%% -> 门控 %+.2f%%" % (c["low_ungated_pct"], c["low_gated_pct"]))

    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()

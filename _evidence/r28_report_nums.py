# -*- coding: utf-8 -*-
"""R28 汇总打印：一次性输出报告所需的全部数值（不写文件，只打印）。"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

BS = (18, 14, 12, 9, 6)


def load(fn):
    try:
        return json.load(open(fn, encoding="utf-8"))
    except FileNotFoundError:
        return None


def main():
    tot = 0.0
    print("### 1. 预算—性能（选中=内层 CV 可部署；posthoc=事后最优）")
    for tag in ("D1", "EGO", "STAG"):
        base = None
        rows = []
        for B in BS:
            d = load(f"R28E_{tag}_b{B}.json")
            if not d:
                continue
            tot += d.get("runtime_s", 0)
            base = d["baseline"]
            s = d["selected"]
            ph = min(d["results"], key=lambda k: d["results"][k]["M4a"])
            rows.append((B, s["M4a"], s["sensel"], s["rel"], s["t"], s["win"], s["n"],
                         d["sel_rank_rho"]["mean"], d["results"][ph]["M4a"], ph))
        if not base:
            continue
        print(f"== {tag}: strong={base['strong']:.4f} (mean {base['half2_mean']:.4f} / "
              f"ucb {base['half2_ucb']:.4f})")
        for r in rows:
            print(f"   B={r[0]:2d}  sel={r[1]:.4f} sens={r[2]:5.1f} rel={r[3]*100:+6.1f}% "
                  f"t={r[4]:+6.1f} win={r[5]:2d}/{r[6]:2d} rho={r[7]:.2f} | "
                  f"posthoc={r[8]:.4f} {r[9]}")

    print("\n### 2. 等性能读出节省（目标 = half2|ucb 的 M4a）")
    for tag in ("D1", "EGO", "STAG"):
        pts = []
        base = None
        for B in BS:
            d = load(f"R28E_{tag}_b{B}.json")
            if not d:
                continue
            base = d["baseline"]
            pts.append((d["selected"]["sensel"], d["selected"]["M4a"], f"sel_b{B}"))
        if not pts:
            continue
        pts.sort()
        tgt = base["strong"]
        hit = next((p for p in pts if p[1] <= tgt), None)
        bs = 18.0 if tag != "EGO" else 13.84
        if hit:
            print(f"   {tag}: 目标(strong) {tgt:.4f} → 需 ≤{hit[0]:.0f} sensel ({hit[2]})，"
                  f"节省 ≥{100*(1-hit[0]/bs):.0f}%（基线 {bs:.2f} sensel）；"
                  f"上一点 {[f'{p[0]:.0f}:{p[1]:.4f}' for p in pts if p[0] < hit[0]]}")
        else:
            print(f"   {tag}: 未达到 {tgt:.4f}（最低 {min(p[1] for p in pts):.4f}）")

    print("\n### 3. 选点准则 A/B（同 P、同相位、同解码）")
    for tag in ("D1", "EGO", "STAG"):
        d = load(f"R28E_{tag}_b18.json")
        if not d:
            continue
        r = d["results"]
        print(f"== {tag}")
        for P in (1, 2, 3, 4, 6):
            a = [v["M4a"] for k, v in r.items() if k.split("|")[0] == f"P{P}"
                 and k.split("|")[3] == "mean" and k.split("|")[1] == "rr"]
            b = [v["M4a"] for k, v in r.items() if k.split("|")[0] == f"P{P}"
                 and k.split("|")[3] == "ols" and k.split("|")[1] == "rr"]
            if a and b:
                print(f"   P{P}: mean {np.mean(a):.4f}  ols {np.mean(b):.4f}  "
                      f"Δ {100*(np.mean(b)-np.mean(a))/np.mean(a):+.1f}%")

    print("\n### 4. 误差结构（P1..P6, block, carry）")
    for tag in ("D1", "EGO", "STAG"):
        d = load(f"R28S_STRUCT_{tag}.json")
        if not d:
            continue
        print(f"== {tag}")
        for k, v in d["configs"].items():
            if "carry" not in k or "block" not in k:
                continue
            print(f"   {k:14s} M4a={v['M4a']:.4f} G={v['G']:+.3f} rho={v['rho_bar']:+.2f} "
                  f"top={v['top_eig']:.2f} slope={v['lag_slope']:+.4f} "
                  f"res={v['ident_resid']:.0e} L0={v['lag_l1'].get('0', float('nan')):.4f}")

    print("\n### 5. 解码器 A/B（carry vs srd, 结构诊断同配置）")
    for tag in ("D1", "EGO", "STAG"):
        d = load(f"R28S_STRUCT_{tag}.json")
        if not d:
            continue
        print(f"== {tag}")
        for P in (1, 2, 3, 6):
            a = d["configs"].get(f"P{P}|block|carry")
            b = d["configs"].get(f"P{P}|block|srd")
            if a and b:
                print(f"   P{P}: carry {a['M4a']:.4f} srd {b['M4a']:.4f} "
                      f"Δ {100*(b['M4a']-a['M4a'])/a['M4a']:+.1f}%")

    print("\n### 6. DP/TCSA 骨架 + 选点准则")
    for tag in ("D1", "EGO", "STAG"):
        d = load(f"R28D_DP_{tag}_b18.json")
        if not d:
            continue
        print(f"== {tag} (runtime {d['runtime_s']:.0f}s)")
        tot += d.get("runtime_s", 0)
        for k, v in sorted(d["results"].items(), key=lambda kv: kv[1]["M4a"]):
            print(f"   {k:22s} M4a={v['M4a']:.4f} sens={v['sensel']:.2f} "
                  f"B_eff={v['cost_avg']:.2f}")

    print("\n### 7. 固定结构重放")
    for fn in sorted(glob.glob("R28R_REPLAY_*.json")):
        d = json.load(open(fn, encoding="utf-8"))
        print(f"== {d['db']} b{d['budget']} ({d['n_folds']} 折)")
        for k, v in d["replay"].items():
            print(f"   {k:26s} M4a={v['M4a']:.4f} sens={v['sensel']:.2f}")

    print("\n### 8. TaF 尺度不变性")
    d = load("R28P_TAF_SCALE.json")
    if d:
        for k, v in d["configs"].items():
            print(f"   {k:12s} within {v['within_med']:+.3f} cross {v['cross_med']:+.3f} "
                  f"(pos {int(v['cross_pos_frac']*v['n'])}/{v['n']})"
                  + (f" recal {v['recal_med']:+.3f}" if v.get("recal_med") is not None else ""))

    print(f"\n### 运行时间合计（脚本自报）：{tot:.0f} s = {tot/60:.1f} min")


if __name__ == "__main__":
    main()

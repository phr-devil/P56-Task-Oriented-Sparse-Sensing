# -*- coding: utf-8 -*-
"""R28 汇总：预算—性能前沿、等性能读出节省、与 R26/R27 的连续性对照。"""
from __future__ import annotations

import glob
import json

import numpy as np

B_LIST = (18, 12, 9, 6)


def load(tag):
    out = {}
    for B in B_LIST:
        fn = f"R28E_{tag}_b{B}.json"
        try:
            out[B] = json.load(open(fn, encoding="utf-8"))
        except FileNotFoundError:
            pass
    return out


def envelope(points):
    """points: [(sensel, m4a, name)] -> 下包络（按 sensel 升序的最优累积）。"""
    pts = sorted(points)
    out, best = [], 1e9
    for s, m, n in pts:
        if m < best:
            best = m
            out.append({"sensel": s, "M4a": m, "name": n})
    return out


def savings(env, target):
    """达到 target 所需最小 sensel。"""
    for p in env:
        if p["M4a"] <= target:
            return p
    return None


def main():
    agg = {}
    for tag in ("D1", "EGO", "STAG"):
        d = load(tag)
        if not d:
            continue
        rows = {}
        base = None
        for B, x in d.items():
            base = x["baseline"]
            rows[B] = {"selected": x["selected"]["M4a"],
                       "sensel": x["selected"]["sensel"],
                       "rel": x["selected"]["rel"], "t": x["selected"]["t"],
                       "win": x["selected"]["win"], "n": x["selected"]["n"],
                       "rho": x["sel_rank_rho"]["mean"],
                       "best_posthoc": min(v["M4a"] for v in x["results"].values()),
                       "best_name": min(x["results"], key=lambda k: x["results"][k]["M4a"])}
        pts_sel = [(rows[B]["sensel"], rows[B]["selected"], f"sel_b{B}") for B in rows]
        pts_ph = [(rows[B]["sensel"], rows[B]["best_posthoc"], f"ph_b{B}") for B in rows]
        # 逐配置前沿（用 sensel 排序）
        pts_cfg = []
        for B, x in d.items():
            for k, v in x["results"].items():
                if np.isfinite(v.get("M4a", np.nan)):
                    pts_cfg.append((v["sensel"], v["M4a"], f"{k}@b{B}"))
        env_sel = envelope(pts_sel)
        env_ph = envelope(pts_ph)
        env_cfg = envelope(pts_cfg)
        b_sens = 13.7654
        out = {"baseline": base, "by_budget": {str(k): v for k, v in rows.items()},
               "env_selected": env_sel, "env_posthoc": env_ph,
               "env_best": env_cfg[:6],
               "saving_sel": None, "saving_ph": None}
        tgt = base["half2_ucb"]
        s1 = savings(env_sel, tgt)
        s2 = savings(env_ph, tgt)
        if s1:
            out["saving_sel"] = {"target": tgt, "sensel": s1["sensel"],
                                 "saving": 1.0 - s1["sensel"] / b_sens, "conf": s1["name"]}
        if s2:
            out["saving_ph"] = {"target": tgt, "sensel": s2["sensel"],
                                "saving": 1.0 - s2["sensel"] / b_sens, "conf": s2["name"]}
        agg[tag] = out

    # R27 对照
    ref = {}
    for tag in ("D1", "EGO", "STAG"):
        try:
            r = json.load(open(f"R27_TCSA_{tag}_b18.json", encoding="utf-8"))
            ref[tag] = {k: {kk: r["results"][k].get(kk) for kk in ("M4a", "sensel", "rel_vs_strong")}
                        for k in r["results"] if k in ("dep(mse)|carry", "dce_sel(cvar)",
                                                       "uni6", "uni3", "half2|ucb")}
        except FileNotFoundError:
            pass
    agg["_r27_ref"] = ref
    json.dump(agg, open("R28_AGG.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    for tag, a in agg.items():
        if tag.startswith("_"):
            continue
        print(f"== {tag} baseline strong={a['baseline']['strong']:.4f} "
              f"(ucb {a['baseline']['half2_ucb']:.4f}@{13.77:.2f} sensel)")
        for B, v in a["by_budget"].items():
            print(f"   b{B:<2s} sel={v['selected']:.4f} sens={v['sensel']:.1f} "
                  f"rel={v['rel']*100:+.1f}% t={v['t']:+.1f} win={v['win']}/{v['n']} "
                  f"rho={v['rho']:.2f} | posthoc {v['best_posthoc']:.4f} ({v['best_name']})")
        if a["saving_sel"]:
            print(f"   等性能节省（可部署）{a['saving_sel']['saving']*100:.0f}% "
                  f"@ {a['saving_sel']['sensel']:.1f} sensel ({a['saving_sel']['conf']})")
        if a["saving_ph"]:
            print(f"   等性能节省（事后）  {a['saving_ph']['saving']*100:.0f}% "
                  f"@ {a['saving_ph']['sensel']:.1f} sensel ({a['saving_ph']['conf']})")
    print("\n== R27 对照")
    for tag, v in ref.items():
        print(f"  {tag}: " + " ".join(f"{k}={x['M4a']:.4f}@{x['sensel']:.1f}" for k, x in v.items()))


if __name__ == "__main__":
    main()

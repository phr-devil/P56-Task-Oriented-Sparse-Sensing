# -*- coding: utf-8 -*-
"""R77-C · §2.2 统计正确性修复（TOST + 主体级去重 + 方差分解 + Holm 族审计）。

R77-B 的四个统计问题
------------------
S1  **把"点估计落入容差"当成等效**。|Δ|=0.029 px < 0.30 px 只能说"观察差值在
    容差内"，不能判"统计等效"——等效必须是**双单侧检验（TOST）**的结论，且
    容差要事先固定。
S2  **重复主体当独立样本**。同一受试者在 2 个种子 / 多个 k / 多个布局下反复
    出现，直接拼起来做配对检验会把 n 虚增 2–8 倍，p 值系统性偏小。
S3  **Holm 族不明**。原实现把不同 k、不同布局的格子混在一个族里，调整后 p
    无法解释。
S4  **折间 / 种子 / 主体不确定性混在一起**。三者来源不同，必须分开报。

本模块的规则
----------
- 配对单位 = **主体**。同一主体同 (pair, k, layout) 的多条记录，先按**种子**
  取算术均值（预定义聚合），再做主体级配对差。
- 容差 `MARGIN` 在本轮**开始计算前**固定（见常量注释），不按结果回调。
- 等效结论 = TOST 两个单侧检验都拒绝（p_TOST < 0.05），否则只报"差值在容差内"。
- Holm 族 = **同一比较族内的全部格子**，族按"同一对被试者、同一指标、不同 k
  与布局"显式定义，并在输出里写出 `family_id` 与 `m`。
- 方差分解：sd_总 / sd_折间 / sd_种子间 / 主体级标准误。
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r77_stats as ST             # noqa: E402
import r77c_common as CM           # noqa: E402

# ---- 预先固定的非劣/等效裕度（px）--------------------------------------
# 取零信息基线（≈20 px）的 1.5%。理由与用途都在 R77C_RESULTS.md §2 里写明；
# 该值在 R77-C 任何外层结果产生之前确定，不随结果调整。
MARGIN = 0.30
ALPHA = 0.05


def tost(diffs, margin=MARGIN, alpha=ALPHA):
    """双单侧检验。H0: diff <= -margin 或 diff >= +margin。"""
    d = np.asarray(diffs, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 3:
        return {"p_tost": None, "equiv": False, "n": n, "note": "n<3，不足以判等效"}
    from scipy import stats as ss
    se = d.std(ddof=1) / np.sqrt(n)
    if se <= 0:
        se = 1e-12
    t_lo = (d.mean() - (-margin)) / se        # H0: mu <= -margin
    t_hi = (d.mean() - margin) / se           # H0: mu >= +margin
    p_lo = 1.0 - ss.t.cdf(t_lo, n - 1)        # 拒绝"太小"
    p_hi = ss.t.cdf(t_hi, n - 1)              # 拒绝"太大"
    p_tost = max(p_lo, p_hi)
    return {"p_tost": float(p_tost), "p_lower": float(p_lo), "p_upper": float(p_hi),
            "equiv": bool(p_tost < alpha), "n": n, "margin": margin,
            "mean": float(d.mean()), "se": float(se)}


def collapse(cells, pair, k, layout_name=None):
    """把逐折逐种子逐主体的记录聚合成 {subject: 差值}。

    `pair` 形如 ("A1","L1")；返回 (diff_by_subject, info)。
    同主体同 (fold,k,layout) 的多种子先取均值（预定义聚合）。
    """
    a, b = pair
    acc = {}
    n_seed = {}
    for c in cells:
        if c["variant"] != a or c["k"] != k:
            continue
        if layout_name is not None and c["layout_name"] != layout_name:
            continue
        for s, v in c["by_subject"].items():
            acc.setdefault((c["fold"], s), {}).setdefault(c["seed"], []).append(float(v))
            n_seed[(c["fold"], s)] = len(acc[(c["fold"], s)])
    base = {}
    for c in cells:
        if c["variant"] != b or c["k"] != k:
            continue
        if layout_name is not None and c["layout_name"] != layout_name:
            continue
        for s, v in c["by_subject"].items():
            base.setdefault((c["fold"], s), {}).setdefault(c["seed"], []).append(float(v))

    diffs, ids = [], []
    used_seeds = set()
    for key, sd in acc.items():
        if key not in base:
            continue
        common = sorted(set(sd) & set(base[key]))     # 只用两侧都有的种子
        if not common:
            continue
        ma = float(np.mean([np.mean(sd[s_]) for s_ in common]))
        mb = float(np.mean([np.mean(base[key][s_]) for s_ in common]))
        diffs.append(ma - mb)
        ids.append(key)
        used_seeds.update(common)
    return np.array(diffs), {"n_unique_subject": len(diffs),
                             "seeds_used": sorted(used_seeds),
                             "n_seeds_per_subject": len(used_seeds)}


def variance_split(cells, pair, k, layout_name="energy"):
    """方差分解：折间 / 种子间 / 主体级。"""
    a, b = pair
    per_cell = {}
    for c in cells:
        if c["variant"] in pair and c["k"] == k and c["layout_name"] == layout_name:
            per_cell[(c["variant"], c["fold"], c["seed"])] = float(
                np.mean(list(c["by_subject"].values())))
    folds = sorted({f for (_v, f, _s) in per_cell})
    seeds = sorted({s for (_v, _f, s) in per_cell})
    # 折间：对每个折先平均种子，再取折间 sd
    fold_means = []
    for f in folds:
        vals = [per_cell[(v, f, s)] for v in pair for s in seeds if (v, f, s) in per_cell]
        vals = [v for v in vals if np.isfinite(v)]
        if vals:
            fold_means.append(float(np.mean(vals)))
    # 种子间：对每个 (折, 变体) 取跨种子 sd，再平均
    seed_sds = []
    for f in folds:
        for v in pair:
            vs = [per_cell[(v, f, s)] for s in seeds if (v, f, s) in per_cell]
            vs = [v for v in vs if np.isfinite(v)]
            if len(vs) > 1:
                seed_sds.append(float(np.std(vs, ddof=1)))
    diffs, info = collapse(cells, pair, k, layout_name)
    se_subj = float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 2 else None
    return {"sd_fold": float(np.std(fold_means, ddof=1)) if len(fold_means) > 1 else None,
            "sd_seed": float(np.mean(seed_sds)) if seed_sds else None,
            "se_subject": se_subj, "n_subject": len(diffs),
            "note": "sd_fold 是折均值之间的离散；sd_seed 是同一折同变体跨种子的离散；"
                    "se_subject 才是配对差的标准误"}


def audit_topology(path=None, margin=MARGIN):
    path = path or os.path.join(CM.DEST, "R77B_TOPO.json")
    d = json.load(open(path, encoding="utf-8"))
    cells = d["cells"] if "cells" in d else d.get("per_cell", [])
    if not cells:
        raise SystemExit("R77B_TOPO.json 没有逐格 by_subject 记录，无法重算")
    ks = sorted({c["k"] for c in cells})
    layouts = sorted({c["layout_name"] for c in cells})
    pairs = sorted({tuple(sorted(p.split("_minus_")))
                    for p in d.get("paired_tests", {})}) or [("A1", "L1"), ("A1", "I1"),
                                                             ("L1", "L0")]
    # 统一成 (higer, lower) 方向无关；这里显式用 (A,B) 表示 A−B
    pairs = [("A1", "L1"), ("A1", "I1"), ("L0", "L1")]
    out = {"margin": margin, "alpha": ALPHA, "source": os.path.basename(path),
           "families": {}, "variance": {}}
    for layout in layouts:
        fam = []
        for (a, b) in pairs:
            for k in ks:
                diffs, info = collapse(cells, (a, b), k, layout)
                if len(diffs) < 3:
                    continue
                tt = ST.paired_test(diffs, test="t")
                ci = ST.bootstrap_ci(diffs)
                ts = tost(diffs, margin)
                name = "%s-%s|%s|k%d" % (a, b, layout, k)
                fam.append((name, {
                    "mean_px": float(diffs.mean()),
                    "n_unique_subject": int(len(diffs)),
                    "ci": ci, "p_t": tt["p"],
                    "tost": ts,
                    "claim": ("等效（TOST 通过）" if ts.get("equiv") else
                              ("差值在容差内但未达等效" if ts.get("p_tost") is not None
                               and abs(diffs.mean()) < margin else "存在可检出差异")),
                    "p_source": "paired t on subject-level diffs (seeds collapsed)",
                }))
        hol = ST.holm([(n, v["p_t"]) for n, v in fam])
        famd = {}
        for n, v in fam:
            v["p_holm"] = hol.get(n, {}).get("p_holm")
            v["holm_m"] = hol.get(n, {}).get("m")
            famd[n] = v
        out["families"]["layout=%s" % layout] = {
            "family_id": "topology|layout=%s" % layout, "m": len(famd),
            "cells": famd}
    for (a, b) in pairs:
        out["variance"]["%s-%s" % (a, b)] = variance_split(cells, (a, b), ks[-1], "energy")
    return out


def audit_joint(path=None, margin=MARGIN):
    """R77-C 联合优化：JAGO 与各基线的同主体配对（每折主体互不重叠）。"""
    path = path or os.path.join(CM.DEST, "R77C_JOINT.json")
    if not os.path.exists(path):
        return None
    d = json.load(open(path, encoding="utf-8"))
    cells = d["cells"]
    out = {"margin": margin, "source": os.path.basename(path), "families": {}}
    for B in d["budgets"]:
        fam = []
        for rival in ("energy", "uniform", "random", "greedy_fixed", "plain_ls",
                      "random_search"):
            diffs = []
            for c in cells:
                rj = c["budgets"][str(B)]["rows"]["jago"]
                rr = c["budgets"][str(B)]["rows"][rival]
                common = sorted(set(rj["by_subject"]) & set(rr["by_subject"]))
                diffs.extend([rj["by_subject"][s] - rr["by_subject"][s] for s in common])
            diffs = np.array(diffs, float)
            if len(diffs) < 3:
                continue
            ts = tost(diffs, margin)
            fam.append(("jago-%s|B%d" % (rival, B), {
                "mean_px": float(diffs.mean()), "n_unique_subject": int(len(diffs)),
                "ci": ST.bootstrap_ci(diffs),
                "p_t": ST.paired_test(diffs, test="t")["p"], "tost": ts,
                "claim": ("等效（TOST 通过）" if ts.get("equiv") else
                          ("差值在容差内但未达等效" if ts.get("p_tost") is not None
                           and abs(diffs.mean()) < margin else "存在可检出差异")),
                "p_source": "paired t on subject-level diffs"}))
        hol = ST.holm([(n, v["p_t"]) for n, v in fam])
        famd = {}
        for n, v in fam:
            v["p_holm"] = hol.get(n, {}).get("p_holm")
            v["holm_m"] = hol.get(n, {}).get("m")
            famd[n] = v
        out["families"]["B=%s" % B] = {"family_id": "joint|B=%s" % B,
                                       "m": len(famd), "cells": famd}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=float, default=MARGIN)
    ap.add_argument("--out", default="R77C_STATS.json")
    a = ap.parse_args()
    res = {"margin_px": a.margin,
           "rules": {
               "equivalence": "TOST，双单侧，alpha=0.05；未通过只写『差值在容差内』",
               "unit": "主体（同主体多种子先按算术均值聚合，再配对）",
               "holm_family": "同一比较族内全部格子；族=同一对被试者+同一布局或预算",
               "p_source": "主体级配对差的 t 检验；CI 为主体级 bootstrap"},
           "topology": audit_topology(margin=a.margin),
           "joint": audit_joint(margin=a.margin)}
    CM.save_json(res, a.out)
    for layout, fam in res["topology"]["families"].items():
        print("\n[%s] m=%d" % (fam["family_id"], fam["m"]))
        for n, v in fam["cells"].items():
            print("  %-26s %+6.3f px  CI[%+.3f,%+.3f]  p=%.3g  p_holm=%.3g  n=%d  %s"
                  % (n, v["mean_px"], v["ci"]["lo"], v["ci"]["hi"], v["p_t"],
                     v["p_holm"], v["n_unique_subject"], v["claim"]))
    if res["joint"]:
        for B, fam in res["joint"]["families"].items():
            print("\n[%s] m=%d" % (fam["family_id"], fam["m"]))
            for n, v in fam["cells"].items():
                print("  %-30s %+6.3f px  CI[%+.3f,%+.3f]  p=%.3g  p_holm=%.3g  %s"
                      % (n, v["mean_px"], v["ci"]["lo"], v["ci"]["hi"], v["p_t"],
                         v["p_holm"], v["claim"]))
    print("\n方差分解")
    for k, v in res["topology"]["variance"].items():
        print("  %-8s sd_fold=%s sd_seed=%s se_subject=%s n=%s"
              % (k, v["sd_fold"], v["sd_seed"], v["se_subject"], v["n_subject"]))


if __name__ == "__main__":
    main()

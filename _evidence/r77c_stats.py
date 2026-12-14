# -*- coding: utf-8 -*-
"""R77-C/D · §2.2–2.3 统计正确性修复（TOST + 主体级去重 + 配对差方差分解 + 双族 Holm）。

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

R77-D 追加修复（§2.3）
--------------------
T1  **TOST 与差异检验共用一套多重比较**。R77-C 只对配对 t 的 p 做 Holm，
    TOST 的 p 值裸用。本版对两者**分别**做族内 Holm，得到
    `p_holm_diff` 与 `p_holm_tost` 两套，互不替代。
T2  **判定逻辑把"两个检验都不显著"误判成"存在可检出差异"**。本版改为四象限：
    等效性检验与差异性检验各自独立成立，允许"等效且可检出非零差异"
    （|Δ| < 裕度但 SE 很小）。未达等效且未检出差异时只写"证据不足"。
T3  **单项等效与多项同时等效混称**。族内 m 个格子各自 TOST 通过，不等于
    "这 m 项同时等效"。本版另给 `equiv_family`（族内 TOST p 的 Holm 校正，
    交集—并集检验下这是同时等效的保守判据）。
T4  **`variance_split` 名不符实**。R77-C 的 `sd_fold` 是"两个模型各自误差的
    折均值"之间的离散，不是**配对差**的折间变化。本版重算为逐折配对差的
    离散，并改名为 `sd_fold_of_paired_diff` / `sd_seed_of_paired_diff`。
T5  **单种子限制未声明**。I1 只有 1 个种子，其"重训不确定性"根本无法估计。
    本版逐格记录 `n_seeds_per_variant`，并在缺失时置
    `retrain_var_available=False`，不把缺失当已验证。
T6  **口径未统一定义**。本版在输出里写死 `definitions`：均值是主体等权、
    跨折合并；SD/SE/CI 各自含义；像素差一律 px，相对量一律 %（不使用
    "百分点"混称）。

本模块的规则
----------
- 配对单位 = **主体**。同一主体同 (pair, k, layout) 的多条记录，先按**种子**
  取算术均值（预定义聚合），再做主体级配对差。
- 容差 `MARGIN` 在本轮**开始计算前**固定（见常量注释），不按结果回调。
- Holm 族 = **同一比较族内的全部格子**，族按"同一对被试者、同一指标、不同 k
  与布局"显式定义，并在输出里写出 `family_id` 与 `m`。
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

DEFINITIONS = {
    "unit": "主体（subject）；同一主体同 (pair,k,layout) 的多种子先取算术均值再配对",
    "mean_px": "主体级配对差的主体等权均值，跨折合并（每折主体互不重叠）",
    "sd_fold_of_paired_diff": "逐折配对差均值之间的标准差；反映折划分与重训波动，不是抽样误差",
    "sd_seed_of_paired_diff": "同一折内配对差跨种子的标准差（种子间重训波动）；单种子时为空",
    "se_subject": "主体级配对差的标准误 = sd/√n；条件于已训练模型，不含重训方差",
    "ci": "主体级 bootstrap 95% 百分位 CI；固定 OOF 预测下的抽样不确定性",
    "delta_px": "绝对差，单位像素（px）。本文不使用'百分点'表述像素差",
    "rel_pct": "相对量 = Δpx / |参考均值| × 100，单位 %",
    "equivalence": "TOST 双单侧，裕度 0.30 px 预先固定，alpha=0.05；未通过只写'差值在容差内'",
    "holm": "差异检验与等效检验各自族内 Holm，两套调整后 p 不互相替代",
}


def tost(diffs, margin=MARGIN, alpha=ALPHA):
    """双单侧检验。H0: diff <= -margin 或 diff >= +margin。

    scipy 可用时用 t 分布（权威口径）；不可用时退回正态近似并在结果里标注
    `dist="normal"`（与 `r77_stats.tost` 的既有约定一致）。CI 门禁不装 scipy，
    因此这条回退是必需的；正式结果（`R77C_STATS_V2.json`）在装有 scipy 的
    环境下产生，`dist` 字段为 `"t"`。
    """
    d = np.asarray(diffs, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 3:
        return {"p_tost": None, "equiv": False, "n": n, "note": "n<3，不足以判等效"}
    se = d.std(ddof=1) / np.sqrt(n)
    if se <= 0:
        se = 1e-12
    t_lo = (d.mean() - (-margin)) / se        # H0: mu <= -margin
    t_hi = (d.mean() - margin) / se           # H0: mu >= +margin
    try:
        from scipy import stats as ss
        p_lo = 1.0 - ss.t.cdf(t_lo, n - 1)    # 拒绝"太小"
        p_hi = ss.t.cdf(t_hi, n - 1)          # 拒绝"太大"
        dist = "t"
    except ImportError:                        # 无 scipy：正态近似
        from math import erf, sqrt
        _cdf = lambda z: 0.5 * (1.0 + erf(z / sqrt(2.0)))   # noqa: E731
        p_lo = 1.0 - _cdf(t_lo)
        p_hi = _cdf(t_hi)
        dist = "normal"
    p_tost = max(p_lo, p_hi)
    return {"p_tost": float(p_tost), "p_lower": float(p_lo), "p_upper": float(p_hi),
            "equiv": bool(p_tost < alpha), "n": n, "margin": margin,
            "mean": float(d.mean()), "se": float(se), "dist": dist}


def collapse(cells, pair, k, layout_name=None):
    """把逐折逐种子逐主体的记录聚合成 {subject: 差值}。

    `pair` 形如 ("A1","L1")；返回 (diff_by_subject, info)。
    同主体同 (fold,k,layout) 的多种子先取均值（预定义聚合）。
    """
    a, b = pair
    acc = {}
    for c in cells:
        if c["variant"] != a or c["k"] != k:
            continue
        if layout_name is not None and c["layout_name"] != layout_name:
            continue
        for s, v in c["by_subject"].items():
            acc.setdefault((c["fold"], s), {}).setdefault(c["seed"], []).append(float(v))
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
    seeds_a, seeds_b = set(), set()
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
        seeds_a.update(sd)
        seeds_b.update(base[key])
    return np.array(diffs), {"n_unique_subject": len(diffs),
                             "seeds_used": sorted(used_seeds),
                             "n_seeds_per_subject": len(used_seeds),
                             "n_seeds_variant_a": len(seeds_a),
                             "n_seeds_variant_b": len(seeds_b)}


def _fold_paired(cells, pair, k, layout_name):
    """逐折配对差（同折内先对共有种子取均值）。返回 {fold: diff}。"""
    a, b = pair
    per = {}
    for c in cells:
        if c["variant"] in pair and c["k"] == k and c["layout_name"] == layout_name:
            per[(c["variant"], c["fold"], c["seed"])] = c["by_subject"]
    folds = sorted({f for (_v, f, _s) in per})
    seeds = sorted({s for (_v, _f, s) in per})
    out = {}
    for f in folds:
        ds = []
        for s in seeds:
            ka, kb = (a, f, s), (b, f, s)
            if ka in per and kb in per:
                common = sorted(set(per[ka]) & set(per[kb]))
                if common:
                    ds.append(float(np.mean([per[ka][x] - per[kb][x] for x in common])))
        if ds:
            out[f] = {"mean": float(np.mean(ds)), "per_seed": ds}
    return out


def variance_split(cells, pair, k, layout_name="energy"):
    """**配对差**的方差分解（T4：不是两个模型各自误差的方差）。"""
    fold_paired = _fold_paired(cells, pair, k, layout_name)
    fold_means = [v["mean"] for v in fold_paired.values()]
    seed_sds = [float(np.std(v["per_seed"], ddof=1))
                for v in fold_paired.values() if len(v["per_seed"]) > 1]
    diffs, info = collapse(cells, pair, k, layout_name)
    se_subj = float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 2 else None
    # 配对差的种子间方差需要**两侧都**有多种子；单侧单种子时无法估计
    has_retrain = info["n_seeds_variant_a"] > 1 and info["n_seeds_variant_b"] > 1
    return {
        "sd_fold_of_paired_diff": float(np.std(fold_means, ddof=1)) if len(fold_means) > 1 else None,
        "sd_seed_of_paired_diff": float(np.mean(seed_sds)) if seed_sds else None,
        "se_subject": se_subj,
        "mean_paired_px": float(diffs.mean()) if len(diffs) else None,
        "n_subject": len(diffs),
        "n_fold": len(fold_means),
        "n_seeds_per_variant": [info["n_seeds_variant_a"], info["n_seeds_variant_b"]],
        "fold_paired_means": fold_means,
        "retrain_var_available": bool(has_retrain),
        "note": ("sd_fold_of_paired_diff 是配对差的折间离散；sd_seed_of_paired_diff 是"
                 "配对差的种子间离散；se_subject 是条件于已训练模型的主体级标准误。"
                 "三者不可互相替代，也不可相加当总不确定度。"),
    }


def _claim(equiv_single, equiv_family, diff_sig, mean, margin):
    """T2/T3：四象限判定 + 单项/族内同时等效分列。

    允许"等效且可检出非零差异"（|Δ| 小于裕度但 SE 足够小，差值确实非零）；
    也允许"单项等效但族内同时等效未通过"（m 项一起看时等效性不足）。
    """
    if equiv_single and diff_sig:
        return ("等效（族内同时等效）且差异检验显著：|Δ|<裕度但非零"
                if equiv_family else
                "单项等效且差异检验显著，但族内同时等效未通过：|Δ|<裕度但非零")
    if equiv_single:
        return ("等效（族内同时等效），未检出差异" if equiv_family else
                "单项等效，未检出差异；族内同时等效未通过")
    if diff_sig:
        return "存在可检出差异，且未达等效"
    return "证据不足：既未达等效，也未检出差异"


def audit_topology(path=None, margin=MARGIN):
    path = path or os.path.join(CM.DEST, "R77B_TOPO.json")
    d = json.load(open(path, encoding="utf-8"))
    cells = d["cells"] if "cells" in d else d.get("per_cell", [])
    if not cells:
        raise SystemExit("R77B_TOPO.json 没有逐格 by_subject 记录，无法重算")
    ks = sorted({c["k"] for c in cells})
    layouts = sorted({c["layout_name"] for c in cells})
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
                ts = tost(diffs, margin)
                name = "%s-%s|%s|k%d" % (a, b, layout, k)
                fam.append((name, {
                    "mean_px": float(diffs.mean()),
                    "n_unique_subject": int(len(diffs)),
                    "ci": ST.bootstrap_ci(diffs),
                    "p_t": tt["p"], "tost": ts,
                    "n_seeds_per_variant": [info["n_seeds_variant_a"],
                                            info["n_seeds_variant_b"]],
                    "retrain_var_available": bool(info["n_seeds_variant_a"] > 1
                                                  and info["n_seeds_variant_b"] > 1),
                    "p_source": "paired t on subject-level diffs (seeds collapsed)",
                }))
        # T1：两套 Holm 分别做（差异检验 / 等效检验）
        hol_d = ST.holm([(n, v["p_t"]) for n, v in fam])
        hol_e = ST.holm([(n, v["tost"]["p_tost"]) for n, v in fam])
        famd = {}
        for n, v in fam:
            v["p_holm_diff"] = hol_d.get(n, {}).get("p_holm")
            v["p_holm_tost"] = hol_e.get(n, {}).get("p_holm")
            v["holm_m"] = hol_d.get(n, {}).get("m")
            v["diff_sig"] = bool(v["p_holm_diff"] is not None and v["p_holm_diff"] < ALPHA)
            v["equiv_single"] = bool(v["tost"]["equiv"])
            # T3：族内同时等效（Holm 校正后的 TOST 仍显著）
            v["equiv_family"] = bool(v["p_holm_tost"] is not None
                                     and v["p_holm_tost"] < ALPHA)
            v["claim"] = _claim(v["equiv_single"], v["equiv_family"],
                                v["diff_sig"], v["mean_px"], margin)
            famd[n] = v
        out["families"]["layout=%s" % layout] = {
            "family_id": "topology|layout=%s" % layout, "m": len(famd),
            "n_equiv_single": sum(1 for v in famd.values() if v["equiv_single"]),
            "n_equiv_family": sum(1 for v in famd.values() if v["equiv_family"]),
            "n_diff_sig": sum(1 for v in famd.values() if v["diff_sig"]),
            "all_equiv_single": all(v["equiv_single"] for v in famd.values()),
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
            diffs, fold_d = [], {}
            for c in cells:
                rj = c["budgets"][str(B)]["rows"]["jago"]
                rr = c["budgets"][str(B)]["rows"][rival]
                common = sorted(set(rj["by_subject"]) & set(rr["by_subject"]))
                fd = [rj["by_subject"][s] - rr["by_subject"][s] for s in common]
                diffs.extend(fd)
                fold_d[c["fold"]] = float(np.mean(fd)) if fd else None
            diffs = np.array(diffs, float)
            if len(diffs) < 3:
                continue
            ts = tost(diffs, margin)
            fam.append(("jago-%s|B%d" % (rival, B), {
                "mean_px": float(diffs.mean()), "n_unique_subject": int(len(diffs)),
                "ci": ST.bootstrap_ci(diffs),
                "p_t": ST.paired_test(diffs, test="t")["p"], "tost": ts,
                "sd_fold_of_paired_diff": float(np.std(
                    [v for v in fold_d.values() if v is not None], ddof=1)),
                "fold_paired_means": fold_d,
                "n_seeds_per_variant": [1, 1],
                "retrain_var_available": True,
                "p_source": "paired t on subject-level diffs; 5 folds = 5 independent retrainings",
            }))
        hol_d = ST.holm([(n, v["p_t"]) for n, v in fam])
        hol_e = ST.holm([(n, v["tost"]["p_tost"]) for n, v in fam])
        famd = {}
        for n, v in fam:
            v["p_holm_diff"] = hol_d.get(n, {}).get("p_holm")
            v["p_holm_tost"] = hol_e.get(n, {}).get("p_holm")
            v["holm_m"] = hol_d.get(n, {}).get("m")
            v["diff_sig"] = bool(v["p_holm_diff"] is not None and v["p_holm_diff"] < ALPHA)
            v["equiv_single"] = bool(v["tost"]["equiv"])
            v["equiv_family"] = bool(v["p_holm_tost"] is not None
                                     and v["p_holm_tost"] < ALPHA)
            v["claim"] = _claim(v["equiv_single"], v["equiv_family"],
                                v["diff_sig"], v["mean_px"], margin)
            famd[n] = v
        out["families"]["B=%s" % B] = {
            "family_id": "joint|B=%s" % B, "m": len(famd),
            "n_equiv_single": sum(1 for v in famd.values() if v["equiv_single"]),
            "n_equiv_family": sum(1 for v in famd.values() if v["equiv_family"]),
            "n_diff_sig": sum(1 for v in famd.values() if v["diff_sig"]),
            "cells": famd}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=float, default=MARGIN)
    ap.add_argument("--out", default="R77C_STATS_V2.json")
    a = ap.parse_args()
    res = {"version": "r77c-stats-v2",
           "margin_px": a.margin, "alpha": ALPHA,
           "definitions": DEFINITIONS,
           "fixes": [
               "T1 差异检验与等效检验各自族内 Holm（p_holm_diff / p_holm_tost）",
               "T2 四象限判定；不再把'两个检验都不显著'判成'存在可检出差异'",
               "T3 单项等效（equiv_single）与族内同时等效（equiv_family）分列",
               "T4 variance_split 重算为配对差的折间/种子间离散，并改名",
               "T5 逐格记录 n_seeds_per_variant，缺失时 retrain_var_available=False",
               "T6 definitions 写死口径，像素差一律 px、相对量一律 %",
           ],
           "topology": audit_topology(margin=a.margin),
           "joint": audit_joint(margin=a.margin)}
    CM.save_json(res, a.out)
    for layout, fam in res["topology"]["families"].items():
        print("\n[%s] m=%d  等效(单项)=%d 等效(族内)=%d 差异显著=%d"
              % (fam["family_id"], fam["m"], fam["n_equiv_single"],
                 fam["n_equiv_family"], fam["n_diff_sig"]))
        for n, v in fam["cells"].items():
            print("  %-26s %+6.3f px  CI[%+.3f,%+.3f]  p_diff=%.3g/%.3g  "
                  "p_tost=%.3g/%.3g  %s"
                  % (n, v["mean_px"], v["ci"]["lo"], v["ci"]["hi"],
                     v["p_t"], v["p_holm_diff"],
                     v["tost"]["p_tost"], v["p_holm_tost"], v["claim"]))
    if res["joint"]:
        for B, fam in res["joint"]["families"].items():
            print("\n[%s] m=%d" % (fam["family_id"], fam["m"]))
            for n, v in fam["cells"].items():
                print("  %-30s %+6.3f px  CI[%+.3f,%+.3f]  p_diff=%.3g/%.3g  "
                      "p_tost=%.3g/%.3g  %s"
                      % (n, v["mean_px"], v["ci"]["lo"], v["ci"]["hi"],
                         v["p_t"], v["p_holm_diff"],
                         v["tost"]["p_tost"], v["p_holm_tost"], v["claim"]))
    print("\n配对差方差分解")
    for k, v in res["topology"]["variance"].items():
        print("  %-8s sd_fold=%s sd_seed=%s se_subject=%s n=%s seeds=%s retrain_var=%s"
              % (k, v["sd_fold_of_paired_diff"], v["sd_seed_of_paired_diff"],
                 v["se_subject"], v["n_subject"], v["n_seeds_per_variant"],
                 v["retrain_var_available"]))


if __name__ == "__main__":
    main()

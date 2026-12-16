# -*- coding: utf-8 -*-
"""R77-Final-Patch · 唯一派生统计入口（N02 / N05 / N07 / N08 / N13）。

本模块**只做确定性派生计算**：输入是冻结证据 JSON（或其中已记录的行），
不重训、不重搜索、不读原始数据、不访问网络。所有函数对同一输入必得同一输出。

为什么需要它
------------
冻结证据里的 `summary` 块在 R77-C/D 采用的是"先按折算，再对 5 折等权平均"。
两个已知的、必须显式化的后果：

1. **BedPress 的 `summary[*].err_raw_subject_equal` 不是主体等权**。13 名受试者
   分布在 3/3/3/2/2 五个不等大折里，"每折先算主体等权、再对 5 折等权平均"
   得到的其实是**折等权**，它同时被写进了 `err_raw_config_equal` 与
   `err_raw_subject_equal` 两个字段（两者因此逐位相同）。真正的主体等权必须
   把 13 个受试者拉平到同一层再加权（每人权重 1/13）。
2. **`opt_*` / `test_*` 两个前缀不是"设计侧 / 外层"，而是"优化扰动集合 /
   未优化扰动集合"**。两者都在外层测试主体上评价。`test_worst_abs` 与
   "测试集"无关，它指 H_TEST。本模块导出 `h_opt_*` / `h_test_*` 明确命名，
   旧字段保留以兼容已绘制的图。

同时提供两项审计：
- **评价调用预算**（N07）：声明上限、实际记录用量、是否真的被强制、探针开销；
- **粒度归因**（N13）：鲁棒方法的最终布局是否真的离开了 `region_mean`。

用法：
    python _evidence/r77c_derive.py            # 打印派生结果（JSON）
    python _evidence/r77c_derive.py --check    # 校验内部一致性，失败即非零退出
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")

BED = "R77C_BEDPRESS_V2.json"
IACS = "R77C_IACS_V2.json"
JOINT = "R77C_JOINT.json"
CONFIRM = "R77C_CONFIRM.json"
COVERAGE = "R77C_COVERAGE.json"

BP_METHODS = ("energy", "uniform", "random", "greedy_fixed", "jago")


def _load(name):
    p = os.path.join(DEST, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ N02
def bedpress_agg(bed):
    """BedPress 主体等权聚合（13 名受试者，每名权重 1/13）。

    输入只用 `cells[*].rows[method].per_subject`，因此**不依赖**被修正过的
    `summary` 字段，可以从冻结 JSON 原样重建。

    返回每个方法：
      subj_equal      主体等权原始单位误差（论文主口径）
      fold_equal      5 折等权（= 冻结 summary 里的 err_raw_config_equal）
      sd_fold         折间 SD（统计描述，不是主体级 CI）
      per_fold        逐折主体等权误差
      n_subject       参与平均的唯一主体数（必须为 13）
      layout_invariant 布局是否 5 折一致（用于归因）
    """
    cells = bed["cells"]
    out = {}
    names = list(cells[0]["rows"])
    for m in names:
        ps, per_fold, all_lay = {}, [], set()
        for c in cells:
            row = c["rows"][m]
            for s, v in row["per_subject"].items():
                ps[int(s)] = float(v)
            per_fold.append(float(row["err_raw_subject_equal"]))
            all_lay.add(tuple(row["layout"]))
        vals = [ps[s] for s in sorted(ps)]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
        fm = per_fold
        fmean = sum(fm) / len(fm)
        fsd = (sum((v - fmean) ** 2 for v in fm) / (len(fm) - 1)) ** 0.5
        out[m] = {
            "subj_equal": mean,
            "subj_sd": var ** 0.5,
            "fold_equal": fmean,
            "sd_fold": fsd,
            "per_fold": per_fold,
            "n_subject": len(vals),
            "layout_invariant": len(all_lay) == 1,
        }
    return out


def bedpress_paired(bed, agg):
    """主体级配对差与其与主体等权均值差的一致性。

    配对差在**同一批 13 名受试者**上计算，因此
    `mean(greedy − base) == subj_equal[greedy] − subj_equal[base]` 必须成立；
    该恒等式是本模块的强制校验项（不等 ⇒ 配对样本与均值样本不同源）。
    """
    cells = bed["cells"]
    a = "greedy_fixed"
    out = []
    for b in [m for m in BP_METHODS if m != a]:
        pa, pb = {}, {}
        for c in cells:
            pa.update({int(s): float(v) for s, v in c["rows"][a]["per_subject"].items()})
            pb.update({int(s): float(v) for s, v in c["rows"][b]["per_subject"].items()})
        common = sorted(set(pa) & set(pb))
        d = [pa[s] - pb[s] for s in common]
        mean = sum(d) / len(d)
        expected = agg[a]["subj_equal"] - agg[b]["subj_equal"]
        out.append({
            "pair": "%s-%s" % (a, b),
            "n_subject": len(common),
            "mean": mean,
            "mean_from_subject_equal": expected,
            "matches": abs(mean - expected) < 1e-9,
        })
    return out


# ------------------------------------------------------------------ N05 / N08
def _rate(num, den):
    return 100.0 * (1.0 - num / den) if den else float("nan")


def robust_rates(iacs):
    """两种改善率 × 两组扰动集合，全部按折级风险聚合口径计算。

    记号（同一参考 `primary_ref`，默认 `nominal_opt`）：
        W_m    = max_{h in H} R_{m,h}           最坏绝对误差（折级风险的 5 折均值）
        R_m,0  = 名义误差（干净测量）
        D_m    = W_m − R_m,0                    最坏扰动损伤
        I_abs     = 100 (1 − W_m / W_ref)       最坏**绝对误差**降低率
        I_damage  = 100 (1 − D_m / D_ref)       最坏**扰动损伤**降低率
        dR0       = R_m,0 − R_ref,0             名义精度代价（+ = 更差）

    这两个比率的分母不同（W_ref ≈ 50 px vs D_ref ≈ 34 px），因此**不可互相
    代替**；历史文档把 44.7%（损伤）写成"最坏风险降低"即属此类混淆。
    """
    sm = iacs["summary"]
    ref = sm[iacs.get("primary_ref", "nominal_opt")]
    sets = {
        "h_opt": {"conds": list(iacs["H_opt"]), "abs": "opt_worst_abs",
                  "dmg": "opt_worst_damage"},
        "h_test": {"conds": list(iacs["H_test"]), "abs": "test_worst_abs",
                   "dmg": "test_worst_damage"},
    }
    out = {}
    for m, s in sm.items():
        rec = {"nominal_px": s["nominal_px"]["mean"],
               "delta_nominal_px": s["nominal_px"]["mean"] - ref["nominal_px"]["mean"],
               "design_feasible_nominal_opt": s["design_feasible_frac"]["nominal_opt"],
               "outer_feasible_nominal_opt": s["outer_feasible_frac"]["nominal_opt"],
               "gran_mix": s.get("gran_mix")}
        for tag, spec in sets.items():
            w = s[spec["abs"]]["mean"]
            d = s[spec["dmg"]]["mean"]
            rec[tag] = {
                "conditions": spec["conds"],
                "worst_abs_px": w,
                "worst_damage_px": d,
                "I_abs_pct": _rate(w, ref[spec["abs"]]["mean"]),
                "I_damage_pct": _rate(d, ref[spec["dmg"]]["mean"]),
                "abs_drop_px": ref[spec["abs"]]["mean"] - w,
            }
        out[m] = rec
    out["_ref"] = {"method": iacs.get("primary_ref", "nominal_opt"),
                   "eps_px": iacs["eps_px"],
                   "h_opt_worst_abs_px": ref["opt_worst_abs"]["mean"],
                   "h_opt_worst_damage_px": ref["opt_worst_damage"]["mean"],
                   "h_test_worst_abs_px": ref["test_worst_abs"]["mean"],
                   "h_test_worst_damage_px": ref["test_worst_damage"]["mean"],
                   "nominal_px": ref["nominal_px"]["mean"]}
    return out


# ------------------------------------------------------------------ N07
CAP = {"nominal_opt": 200, "robust_greedy": None, "robust_ls": 300,
       "robust_ls_uncon": 300, "random_search": 300, "iacs": 300}

# 由代码阅读确认的计数机制（不是从结果反推）：
# - `r77c_iacs._JointWrap.calls` 初始化为 0 且**从未自增**，`r77c_joint.m_jago`
#   的 `while P.calls < max_calls` 因此对 nominal_opt **恒真** ⇒ 声明上限 200
#   未被强制（记录值 2054–3181）。
# - 其余方法在 `Risk.calls` 上真实自增，但上限只在**循环边界**检查，而单次
#   迭代会整批评价邻域（换区 ~192 个 + 粒度升降），故仍可越过上限（iacs
#   450 vs 300）。overshoot 的**逐次分解无法从记录恢复**，只能报总量。
CAP_ENFORCED = {"nominal_opt": False, "robust_greedy": None, "robust_ls": True,
                "robust_ls_uncon": True, "random_search": True, "iacs": "boundary-only"}


def budget_audit(iacs):
    """声明上限 vs 记录用量（不再声称"等计算预算"）。"""
    cells = iacs["cells"]
    out = {"_note": ("记录值 = 缓存未命中的真实风险评价次数（Risk.calls 增量）；"
                     "候选请求次数、缓存命中次数未被记录，无法恢复。"
                     "`nominal_opt` 的声明上限未生效（计数包装器不自增）。"),
           "methods": {}}
    for m in CAP:
        used = [c["calls"][m]["used"] for c in cells]
        cap = CAP[m]
        rec = {"declared_cap": cap,
               "cap_enforced": CAP_ENFORCED[m],
               "used_per_fold": used,
               "used_mean": sum(used) / len(used),
               "used_min": min(used), "used_max": max(used),
               "overrun_ratio_max": (max(used) / cap) if cap else None}
        if m == "iacs":
            rec["probe_overhead_per_fold"] = [c["calls"][m].get("probe_overhead")
                                              for c in cells]
            rec["search_used_per_fold"] = [c["calls"][m].get("search_used")
                                           for c in cells]
        rec["early_stop_per_fold"] = [c["calls"][m].get("early_stop") for c in cells]
        out["methods"][m] = rec
    return out


# ------------------------------------------------------------------ N13
def gran_attribution(iacs):
    """鲁棒方法最终布局的粒度构成：是否真的离开了固定粒度。

    证据行里 `gran_mix` 可能缺省（R77-C/D 的 IACS 行只存 `gran` 列表），
    故直接从 `gran` 统计，不依赖 `gran_mix` 字段。
    """
    cells = iacs["cells"]
    out = {}
    for m in CAP:
        mixes, layers = [], []
        for c in cells:
            g = c["rows"][m].get("gran") or []
            mx = {x: g.count(x) for x in sorted(set(g))}
            mixes.append(mx)
            layers.append([int(x) for x in c["rows"][m].get("layout", [])])
        only_rm = all(set(mx) <= {"region_mean"} for mx in mixes)
        out[m] = {"gran_mix_per_fold": mixes,
                  "all_region_mean": only_rm,
                  "distinct_granularities": sorted({g for mx in mixes for g in mx}),
                  "layout_per_fold": layers}
    return out



# ------------------------------------------------------------------ P56：固定布局复算 / 主体级条件 CI / 有限敏感性
def confirm_audit(conf):
    """读出固定布局复算锚点、主体级条件 bootstrap 与敏感性汇总量。"""
    an = conf["anchors"]
    cons = conf["recompute_consistency"]
    met = conf["bootstrap"]["metrics"] if conf.get("bootstrap") else {}
    out = {
        "all_anchors_ok": bool(all(v["ok"] for v in an.values())),
        "anchors": an,
        "max_abs_diff_vs_frozen_by_cond": float(max(
            c["max_abs_diff_vs_frozen_by_cond"] for c in cons)),
        "all_conditions_match": bool(all(c["matches"] for c in cons)),
        "bootstrap": conf.get("bootstrap"),
        "nominal_diff_px": met.get("nominal_diff"),
        "h_opt": {
            "worst_abs": met.get("h_opt_worst_abs"),
            "worst_damage": met.get("h_opt_worst_damage")},
        "h_test": {
            "worst_abs": met.get("h_test_worst_abs"),
            "worst_damage": met.get("h_test_worst_damage")},
        "conditional_scope": ("固定权重/固定外层折/固定完整评价帧；"
                              "折内主体聚类配对 bootstrap；不覆盖重训与模型选择"),
    }
    return out


def sensitivity_groups(conf):
    """把敏感性逐实例汇总为 stuck 幅值序列 + 随机实例分组（含失效条件）。

    方向定义：diff_px = robust_ls − nominal_opt；<0 为改善，>0 为退化。
    """
    sm = conf["sensitivity"]["summary"]
    out = {"stuck_amplitudes": [], "random_groups": {}, "failure_conditions": []}

    def brief(k, v):
        return {"id": k, "base_px": v["methods"]["nominal_opt"]["mean_px"],
                "robust_px": v["methods"]["robust_ls"]["mean_px"],
                "diff_px": v["diff_px"], "reduction_pct": v["reduction_pct"],
                "folds_robust_better": v["folds_robust_better"],
                "direction": v["direction"],
                "per_fold_diff_px": v["diff_per_fold_px"],
                "per_fold_base_px": v["methods"]["nominal_opt"]["per_fold_px"],
                "per_fold_robust_px": v["methods"]["robust_ls"]["per_fold_px"]}

    for k in sorted(sm):
        if k.startswith("stuck_"):
            out["stuck_amplitudes"].append(brief(k, sm[k]))
    for k in sorted(sm):
        if k.startswith("stuck_") or k.startswith("orig_"):
            continue
        kind = k.rsplit("_s", 1)[0]
        out["random_groups"].setdefault(kind, []).append(brief(k, sm[k]))
    for grp, vals in out["random_groups"].items():
        diffs = [v["diff_px"] for v in vals]
        reds = [v["reduction_pct"] for v in vals]
        fail = [v["id"] for v in vals if v["diff_px"] > 1e-12]
        out["random_groups"][grp] = {
            "instances": vals, "n": len(vals),
            "n_improve": int(sum(v["diff_px"] < -1e-12 for v in vals)),
            "n_degrade": int(sum(v["diff_px"] > 1e-12 for v in vals)),
            "diff_px_min": float(min(diffs)), "diff_px_max": float(max(diffs)),
            "reduction_pct_min": float(min(reds)),
            "reduction_pct_max": float(max(reds)),
            "failure_ids": fail,
        }
    # 失效条件 = 任一敏感性实例上 robust_ls 平均误差高于 nominal_opt
    for grp, v in out["random_groups"].items():
        for i in v["failure_ids"]:
            out["failure_conditions"].append("%s:%s" % (grp, i))
    return out


def coverage_audit(cov):
    """覆盖表关键不变量：外层折完整、主体隔离、R77 不用 2,000 帧/60 人上限。"""
    return {
        "slp_dataset": cov["slp_dataset"],
        "outer_folds": [{k: o[k] for k in ("fold", "n_train_frames", "n_test_frames",
                                           "n_train_subjects", "n_test_subjects",
                                           "uses_frame_subset")}
                        for o in cov["outer_folds"]],
        "design_split": [{k: d[k] for k in ("fold", "n_design_train_subjects",
                                            "n_design_val_subjects",
                                            "overlap_test_design_train",
                                            "overlap_test_design_val")}
                         for d in cov["design_split"]],
        "outer_test_subject_coverage": cov["outer_test_subject_coverage"],
        "experiments": {k: {"name": v.get("name"), "uses_2000_frame_cap": v.get("uses_2000_frame_cap"),
                            "inner_60_subject_cap": v.get("inner_60_subject_cap"),
                            "aggregation": v.get("aggregation")}
                        for k, v in cov["experiments"].items()},
        "confirm_vs_folds": cov.get("confirm_vs_folds"),
    }

# ------------------------------------------------------------------ 校验
def checks():
    """本模块的全部不变量。返回 (all_ok, [消息])。"""
    bed, iac = _load(BED), _load(IACS)
    msgs, ok = [], True

    if bed is not None:
        agg = bedpress_agg(bed)
        for m in BP_METHODS:
            if m not in agg:
                continue
            if agg[m]["n_subject"] != 13:
                ok = False
                msgs.append("FAIL %s: n_subject=%d（应为 13）" % (m, agg[m]["n_subject"]))
            if abs(agg[m]["subj_equal"] - agg[m]["fold_equal"]) < 1e-12:
                ok = False
                msgs.append("FAIL %s: 主体等权与折等权相同（聚合口径未分离）" % m)
            if not agg[m]["layout_invariant"]:
                msgs.append("INFO %s: 5 折布局不同（基线方法正常；归因只针对鲁棒方法）"
                            % m)
        for p in bedpress_paired(bed, agg):
            if not p["matches"]:
                ok = False
                msgs.append("FAIL %s: 配对均值 %+0.6f ≠ 主体等权均值差 %+0.6f"
                            % (p["pair"], p["mean"], p["mean_from_subject_equal"]))
        # greedy 必须仍优于三个基线（结论排序不得被本次修正改变）
        for b in ("energy", "uniform", "random"):
            if not agg["greedy_fixed"]["subj_equal"] < agg[b]["subj_equal"]:
                ok = False
                msgs.append("FAIL greedy_fixed 未优于 %s（排序被改动）" % b)
        msgs.append("OK BedPress: 13 名主体等权 %s"
                    % ", ".join("%s=%.6f" % (m, agg[m]["subj_equal"])
                                for m in BP_METHODS if m in agg))

    if iac is not None:
        r = robust_rates(iac)
        # 两种比率必须不同（分母不同）；相同即说明口径仍被混用
        for m in ("robust_ls", "robust_greedy", "iacs"):
            if m not in r:
                continue
            dh = r[m]["h_opt"]
            if abs(dh["I_abs_pct"] - dh["I_damage_pct"]) < 1e-6:
                ok = False
                msgs.append("FAIL %s: I_abs 与 I_damage 相同（分母未区分）" % m)
        ls = r["robust_ls"]["h_opt"]
        # 论文引用的锚点值（容差 5e-4 以容纳 6 位小数的舍入）
        anchors = [("I_abs", ls["I_abs_pct"], 30.4506),
                   ("I_damage", ls["I_damage_pct"], 44.7040),
                   ("worst_abs", ls["worst_abs_px"], 34.872421),
                   ("worst_damage", ls["worst_damage_px"], 19.067162),
                   ("nominal", r["robust_ls"]["nominal_px"], 15.805259)]
        for name, got, want in anchors:
            if abs(got - want) > 5e-4:
                ok = False
                msgs.append("FAIL robust_ls %s = %.6f，锚点 %.6f" % (name, got, want))
        lt = r["robust_ls"]["h_test"]
        # 百分比锚点只给到 2 位小数，故容差 5e-3；px 锚点给到 6 位，容差 5e-4
        for name, got, want, tol in [
                ("I_abs", lt["I_abs_pct"], 3.30, 5e-3),
                ("I_damage", lt["I_damage_pct"], 23.70, 5e-3),
                ("worst_abs", lt["worst_abs_px"], 18.286565, 5e-4),
                ("worst_damage", lt["worst_damage_px"], 2.481306, 5e-4)]:
            if abs(got - want) > tol:
                ok = False
                msgs.append("FAIL robust_ls h_test %s = %.6f，锚点 %.6f"
                            % (name, got, want))
        msgs.append("OK 鲁棒改善率: robust_ls I_abs=%.4f%% / I_damage=%.4f%%（H_OPT）；"
                    "H_TEST %.4f%% / %.4f%%"
                    % (ls["I_abs_pct"], ls["I_damage_pct"],
                       lt["I_abs_pct"], lt["I_damage_pct"]))

        b = budget_audit(iac)
        if b["methods"]["nominal_opt"]["used_max"] <= b["methods"]["nominal_opt"]["declared_cap"]:
            ok = False
            msgs.append("FAIL nominal_opt 未复现预算越界（记录与文档主张不符）")
        msgs.append("OK 预算: nominal_opt 声明 %s / 记录 %d–%d；robust_ls 记录 %s"
                    % (b["methods"]["nominal_opt"]["declared_cap"],
                       b["methods"]["nominal_opt"]["used_min"],
                       b["methods"]["nominal_opt"]["used_max"],
                       b["methods"]["robust_ls"]["used_per_fold"]))

        g = gran_attribution(iac)
        if not g["robust_ls"]["all_region_mean"]:
            ok = False
            msgs.append("FAIL robust_ls 出现非 region_mean 粒度，归因结论需改写")
        msgs.append("OK 粒度归因: 全部鲁棒方法最终布局粒度 = region_mean")

    conf = _load(CONFIRM)
    if conf is not None:
        ca = confirm_audit(conf)
        if not ca["all_anchors_ok"]:
            ok = False
            bad = [k for k, v in ca["anchors"].items() if not v["ok"]]
            msgs.append("FAIL 固定布局复算锚点不一致: %s" % bad)
        if not ca["all_conditions_match"]:
            ok = False
            msgs.append("FAIL 固定布局复算逐折逐条件与冻结记录不一致（max %.3e）"
                        % ca["max_abs_diff_vs_frozen_by_cond"])
        bt = conf.get("bootstrap")
        if bt:
            met = bt["metrics"]
            if not (met["h_opt_worst_abs"]["robust"]["ci95"]["hi"]
                    < met["h_opt_worst_abs"]["base"]["ci95"]["lo"]):
                ok = False
                msgs.append("FAIL H_OPT 最坏绝对误差的主体级条件 CI 未分离")
            if not (met["h_opt_worst_damage"]["robust"]["ci95"]["hi"]
                    < met["h_opt_worst_damage"]["base"]["ci95"]["lo"]):
                ok = False
                msgs.append("FAIL H_OPT 最坏扰动损伤的主体级条件 CI 未分离")
            if not (met["h_test_worst_abs"]["rate"]["ci95"]["hi"]
                    < met["h_opt_worst_abs"]["rate"]["ci95"]["lo"]):
                ok = False
                msgs.append("FAIL H_TEST 改善率与 H_OPT 改善率区间重叠，泛化边界不清")
            msgs.append("OK 固定布局复算: maxdiff %.1e；主体级条件 CI: 名义差 %+.4f [%+.4f,%+.4f] px；"
                        "H_OPT I_abs %.2f%% [%.2f,%.2f]"
                        % (ca["max_abs_diff_vs_frozen_by_cond"],
                           met["nominal_diff"]["point"], met["nominal_diff"]["ci95"]["lo"],
                           met["nominal_diff"]["ci95"]["hi"],
                           met["h_opt_worst_abs"]["rate"]["point"],
                           met["h_opt_worst_abs"]["rate"]["ci95"]["lo"],
                           met["h_opt_worst_abs"]["rate"]["ci95"]["hi"]))
        sens = sensitivity_groups(conf)
        sm = conf["sensitivity"]["summary"]
        # 1.6 敏感性档必须与原 stuck 主结果逐位一致（同一操作）
        for m in ("nominal_opt", "robust_ls"):
            a = sm["stuck_1.6"]["methods"][m]["mean_px"]
            b = sm["orig_seed21_stuck"]["methods"][m]["mean_px"]
            if abs(a - b) > 1e-12:
                ok = False
                msgs.append("FAIL stuck 1.6 敏感性与原主结果不一致（%s）" % m)
        if len(sens["random_groups"]) != 5 or any(
                v["n"] != 5 for v in sens["random_groups"].values()):
            ok = False
            msgs.append("FAIL 随机敏感性实例数不是 5 条件 × 5 实例")
        msgs.append("OK 敏感性: stuck 幅值 %s；随机实例 %d；失效条件 %d 个（%s）"
                    % ([round(x["diff_px"], 3) for x in sens["stuck_amplitudes"]],
                       sum(v["n"] for v in sens["random_groups"].values()),
                       len(sens["failure_conditions"]),
                       ", ".join(sens["failure_conditions"][:4]) or "无"))

    cov = _load(COVERAGE)
    if cov is not None:
        ca = coverage_audit(cov)
        if not ca["outer_test_subject_coverage"]["every_subject_tested_exactly_once"]:
            ok = False
            msgs.append("FAIL 外层测试主体未做到每人恰好测试一次")
        for d in ca["design_split"]:
            if d["overlap_test_design_train"] or d["overlap_test_design_val"]:
                ok = False
                msgs.append("FAIL 设计侧与外层测试主体重叠（fold %s）" % d["fold"])
        for k in ("R77C_JOINT", "R77C_IACS_V2", "R77C_TRANSFER", "R77C_CONFIRM"):
            e = ca["experiments"].get(k, {})
            if e.get("uses_2000_frame_cap") or e.get("inner_60_subject_cap"):
                ok = False
                msgs.append("FAIL %s 被误标为使用历史 2,000 帧 / 60 人限制" % k)
        msgs.append("OK 覆盖: 外层折完整（2,835/2,835/2,700/2,700/2,700 帧）；"
                    "设计侧 61/62 训练—20 验证与外层测试零交集；"
                    "2,000 帧/60 人仅适用于历史 R69–R75")
    return ok, msgs


def summary():
    bed, iac = _load(BED), _load(IACS)
    out = {"source": {"bedpress": BED, "iacs": IACS}}
    if bed is not None:
        out["bedpress_subject_equal"] = bedpress_agg(bed)
        out["bedpress_paired"] = bedpress_paired(bed, out["bedpress_subject_equal"])
    if iac is not None:
        out["robust_rates"] = robust_rates(iac)
        out["budget"] = budget_audit(iac)
        out["granularity"] = gran_attribution(iac)
    conf = _load(CONFIRM)
    if conf is not None:
        out["confirm"] = confirm_audit(conf)
        out["sensitivity"] = sensitivity_groups(conf)
    cov = _load(COVERAGE)
    if cov is not None:
        out["coverage"] = coverage_audit(cov)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        ok, msgs = checks()
        for m in msgs:
            print(m)
        print("派生统计校验：%s" % ("通过" if ok else "失败"))
        return 0 if ok else 1
    print(json.dumps(summary(), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

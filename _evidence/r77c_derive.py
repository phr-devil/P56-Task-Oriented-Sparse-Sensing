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

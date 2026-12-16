# -*- coding: utf-8 -*-
"""R77-C/D · 版本化绘图入口（FIGDATA77C + 面板 PNG + Origin 可读 CSV/TSV）。

设计原则
-------
1. 只画**有真实数据**的面板；缺数据写 `status: pending`，不画假图、不造数据。
2. 每个面板带 `meta`：科研目的、数据来源文件与字段、单位、误差棒含义、
   样本/模型/预算/条件、**当前可支持的科研主张**（以及不可支持的）。
3. 同时导出 `tables/*.csv` 与 `tables/*.tsv`（UTF-8，无 BOM，制表符分隔），
   可直接拖进 Origin / Excel / pandas，列名即字段名。
4. 与 R76 的 `FIGDATA72.json`、R77-B 的 `FIGDATA77.json` 完全隔离，逐位不动；
   R77 面板的**唯一入口**是 `_release/FIGDATA.json` 的 `r77` 段。
5. R77-D 全部改用 `*_V2` 证据（约束修正后的 IACS、尺度修正后的 BedPress、
   双族 Holm 的统计）。

用法
----
    python r77c_fig.py --render ../_release/figures

交付入口是 `tools/plot_paper.py`（默认读 `_release/FIGDATA.json`，一次画完全部 24 个面板）；
本文件只保留 R77 面板的独立渲染能力（C1–C7 + T1–T9）。
本文件保留独立入口，只用于重建 R77 面板与 `FIGDATA77C.json`（派生快照，与
`_release/FIGDATA.json` 的 `r77` 段同源；**不是**数据入口）。
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEST = os.path.join(HERE, "r62_out")
REL = os.path.join(HERE, "..", "_release")


def _load(name):
    p = os.path.join(DEST, name)
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


import r77c_derive as DV             # noqa: E402  （纯派生：不重训、不重搜索）

ORDER = ("energy", "uniform", "random", "greedy_fixed", "plain_ls",
         "random_search", "jago")
ROB_ORDER = ("nominal_opt", "robust_greedy", "robust_ls", "robust_ls_uncon",
             "random_search", "iacs")
BP_ORDER = ("energy", "uniform", "random", "greedy_fixed", "jago")


# ------------------------------------------------------------------ 图数据
def build():
    d = {"version": "figdata77c-v3",
         "generated_for": "R77-Final-Patch（派生快照；入口仍是 _release/FIGDATA.json）",
         "note": ("R76 的 FIGDATA72.json 与 R77-B 的 FIGDATA77.json 逐位未动；"
                  "本文件只装 R77-C/D 结果，全部来自 *_V2 证据 + r77c_derive 确定性派生"),
         "units": {"slp": "px（主体等权，仅可见关节）",
                   "bedpress": "原生质心单位（x∈[7.4,70.4]、y∈[0.1,25.2]），不与 SLP 比较"},
         "definitions": {
             "R0": "名义误差（干净测量）",
             "damage": "R_h − R_0（同主体、同布局、同解码器）",
             "worst_abs": "扰动集合内最坏条件的绝对误差（折级风险的 5 折均值）",
             "worst_damage": "同一集合内 max_h (R_h − R_0)，相对各自名义误差",
             "I_abs": "100 × (1 − W_method / W_ref)，最坏绝对误差降低率",
             "I_damage": "100 × (1 − D_method / D_ref)，最坏扰动损伤降低率",
             "delta_nominal": "R_method,0 − R_ref,0，名义精度代价（+ = 更差）",
             "worst_rel_damage_drop": "I_damage 的比例形式（0–1），等同 I_damage/100",
             "h_opt": "参与设计侧鲁棒优化的扰动类型（5 类）",
             "h_test": "未纳入该轮搜索目标的扰动类型（4 类）；两者都在外层测试主体上评价",
             "tost": "双单侧检验，裕度 0.30 px（预先固定，不随结果调整）",
             "equiv_single": "该格 TOST 通过（单项等效）",
             "equiv_family": "族内 TOST p 经 Holm 校正后仍通过（多项同时等效）",
         }}

    j = _load("R77C_JOINT.json")
    if j:
        ev = {}
        for B in j["budgets"]:
            per = {}
            for c in j["cells"]:
                for m, v in c["budgets"][str(B)]["calls"].items():
                    if m in ("total", "jago_incl_construction"):
                        continue
                    per.setdefault(m, []).append(int(v))
            ev[str(B)] = {m: {"mean": sum(v) / len(v), "min": min(v), "max": max(v),
                              "cap": int(j["max_calls"])} for m, v in per.items()}
        d["B1_joint"] = {"status": "ready",
                         "source": "R77C_JOINT.json",
                         "meta": {
                             "purpose": "同一标量预算下，六类布局/粒度策略的外层测试误差",
                             "sample": "5 折受试者隔离，外层测试 21/21/20/20/20 主体",
                             "model": "逐关节 masked Ridge（α 由设计侧内层 CV 固定）",
                             "budget": ("B=12 与 B=24 个**标量读数**（不是等计算预算）。"
                                        "记录的评价调用：greedy 798/1452、"
                                        "plain_ls 547–1409、random_search 恒 6000（触顶）、"
                                        "jago 2051–3606；见 data.eval_calls"),
                             "error_bar": "5 折均值的折间标准差（sd，非 CI）",
                             "claims_supported": [
                                 "任务导向布局显著优于能量序/均匀/随机（TOST 与差异检验均通过）",
                                 "JAGO 与固定粒度贪心在 0.30 px 裕度下等效（不构成性能优势）"],
                             "claims_not_supported": [
                                 "JAGO 是更优算法", "粒度维度在所有预算下都无价值",
                                 "各方法在同等计算预算下比较（记录调用数差近一个量级）"]},
                         "data": {
                             "budgets": j["budgets"],
                             "methods": list(j["summary"][str(j["budgets"][0])]),
                             "err_px": {B: {m: j["summary"][B][m]["err_px"]["mean"]
                                            for m in j["summary"][B]} for B in j["summary"]},
                             "sd_px": {B: {m: j["summary"][B][m]["err_px"]["sd"]
                                           for m in j["summary"][B]} for B in j["summary"]},
                             "scalars": {B: {m: j["summary"][B][m]["scalars"]
                                             for m in j["summary"][B]} for B in j["summary"]},
                             "eval_calls": ev,
                             "zero_info_px": float(np.mean(
                                 [c["zero_info_px"] for c in j["cells"]]))}}
    else:
        d["B1_joint"] = {"status": "pending"}

    t = _load("R77C_TRANSFER.json")
    if t:
        kinds = list(t["kinds"])
        cells = t["cells"]
        grid = {}
        for X in kinds:
            for Y in kinds:
                for k in t["ks"]:
                    key = "%s>%s|k%d|joint" % (X, Y, k)
                    if all(key in c["transfer"] for c in cells):
                        grid["%s>%s|k%d" % (X, Y, k)] = float(np.mean(
                            [c["transfer"][key] for c in cells]))
        d["B2_transfer"] = {"status": "ready",
                            "source": "R77C_TRANSFER.json",
                            "meta": {
                                "purpose": ("单区价值排序 / 贪心布局 / 联合最优三口径的"
                                            "设计侧—评价侧迁移"),
                                "sample": "设计侧=外层训练折内 25% 主体；评价侧=外层测试主体",
                                "model": "逐关节 masked Ridge（同 α）",
                                "budget": "k=4/8/12 区 × region_mean（预算 4/8/12 标量）",
                                "error_bar": "无（5 折均值）",
                                "claims_supported": [
                                    "单区价值排序与联合布局性能不等价（region_mean/region_stats k=12 差 4.1%/4.5%）",
                                    "跨粒度迁移惩罚很小（+0.5%~+2.3%）"],
                                "claims_not_supported": [
                                    "排序可以直接当布局用", "point 粒度下排序也够用（该档差 ≤0.6%）"]},
                            "data": {"ks": t["ks"], "kinds": kinds,
                                     "spearman": {k: v["mean"] for k, v in t["spearman"].items()},
                                     "topk_overlap": {k: v["mean"]
                                                      for k, v in t["topk_overlap"].items()},
                                     "grid_px": grid}}
    else:
        d["B2_transfer"] = {"status": "pending"}

    s = _load("R77C_STATS_V2.json")
    if s and s.get("topology"):
        cells = {}
        for lay, fam in s["topology"]["families"].items():
            for n, v in fam["cells"].items():
                cells[n] = {"mean": v["mean_px"], "lo": v["ci"]["lo"], "hi": v["ci"]["hi"],
                            "p_diff": v["p_t"], "p_holm_diff": v.get("p_holm_diff"),
                            "p_tost": v["tost"].get("p_tost"),
                            "p_holm_tost": v.get("p_holm_tost"),
                            "equiv_single": v.get("equiv_single"),
                            "equiv_family": v.get("equiv_family"),
                            "diff_sig": v.get("diff_sig"),
                            "claim": v.get("claim"),
                            "n_subject": v.get("n_unique_subject")}
        d["B3_equivalence"] = {"status": "ready",
                               "source": "R77C_STATS_V2.json",
                               "meta": {
                                   "purpose": "拓扑/归一化消融在主体级配对下的等效性与可检出性",
                                   "sample": "102 个唯一主体（5 折合并，每折主体不重叠）",
                                   "model": "JAPI-V3-I 变体（A1 解剖 / I1 独立 / L1 legacy / L0 全量归一化）",
                                   "budget": "energy 与 randA/randB 布局 × k=4/8/12/24",
                                   "error_bar": "主体级 bootstrap 95% CI（不含重训方差）",
                                   "claims_supported": [
                                       "A1−L1 在 12/12 格等效（TOST 通过）",
                                       "A1−I1 在 k≥8 的 9 格可检出且未达等效（+0.206~+0.476 px）",
                                       "L0−L1 等效但存在 0.06–0.23 px 的可检出乐观偏差"],
                                   "claims_not_supported": [
                                       "所有解剖先验都无效", "泄漏完全无影响"]},
                               "data": {"margin_px": s["margin_px"], "cells": cells,
                                        "families": {
                                            lay: {"m": fam["m"],
                                                  "n_equiv_single": fam["n_equiv_single"],
                                                  "n_equiv_family": fam["n_equiv_family"],
                                                  "n_diff_sig": fam["n_diff_sig"]}
                                            for lay, fam in s["topology"]["families"].items()},
                                        "variance": s["topology"]["variance"]}}
    else:
        d["B3_equivalence"] = {"status": "pending"}

    if s and s.get("joint"):
        cells = {}
        for fam, v in s["joint"]["families"].items():
            for n, c in v["cells"].items():
                cells[n] = {"mean": c["mean_px"], "lo": c["ci"]["lo"], "hi": c["ci"]["hi"],
                            "p_holm_diff": c.get("p_holm_diff"),
                            "p_holm_tost": c.get("p_holm_tost"),
                            "equiv_family": c.get("equiv_family"),
                            "diff_sig": c.get("diff_sig"),
                            "claim": c.get("claim")}
        d["B3b_joint_equiv"] = {"status": "ready",
                                "source": "R77C_STATS_V2.json",
                                "meta": {
                                    "purpose": "JAGO 与六个基线的同主体配对差",
                                    "sample": "102 个唯一主体",
                                    "model": "逐关节 masked Ridge",
                                    "budget": "B=12 / B=24",
                                    "error_bar": "主体级 bootstrap 95% CI",
                                    "claims_supported": [
                                        "JAGO 显著优于能量/均匀/随机（−1.4~−2.1 px）",
                                        "JAGO 与固定粒度贪心等效（+0.136 / +0.047 px）"],
                                    "claims_not_supported": ["JAGO 是性能优势型创新"]},
                                "data": {"margin_px": s["joint"]["margin"], "cells": cells}}
    else:
        d["B3b_joint_equiv"] = {"status": "pending"}

    i = _load("R77C_IACS_V2.json")
    if i:
        sm = i["summary"]
        rates = DV.robust_rates(i)
        bud = DV.budget_audit(i)
        gran = DV.gran_attribution(i)
        conf = DV._load(DV.CONFIRM)
        ca = DV.confirm_audit(conf) if conf else None
        sens = DV.sensitivity_groups(conf) if conf else None
        meta = {
            "purpose": "名义约束下的鲁棒布局设计：约束代价与最坏风险（含固定布局主体级条件 CI 与有限敏感性）",
            "sample": "设计侧=外层训练折内 25% 主体验证（20 人）；外层=完整测试折主体（21/21/20/20/20 人，2,835/2,835/2,700/2,700/2,700 帧，未截取 2,000 帧）",
            "model": "逐关节 masked Ridge（干净训练，扰动仅作用于部署；α=100 固定）",
            "budget": ("B=12 标量；ε=0.30 px。**评价调用并不等量**："
                       "声明上限 200/300，记录用量 200–3181，"
                       "见 data.budget（不得作等计算预算比较）"),
            "error_bar": ("C4 的 H_OPT/H_TEST 最坏绝对柱对 nominal_opt 与 robust_ls 叠加"
                          "主体级条件 95% CI（折内主体聚类配对 bootstrap，10,000 次；"
                          "条件于固定权重/折划分/完整测试帧）；其余柱与表仍可用 5 折 sd"),
            "definition_note": ("I_abs 与 I_damage 分母不同"
                                "（W_ref≈50 px vs D_ref≈34 px），"
                                "不可互相代替；主体级区间是条件区间，不覆盖重训或模型选择"),
            "claims_supported": [
                "名义最优在 stuck 下最坏误差 50.14 px（远差于零信息地板 20.20）",
                "H_OPT 内最坏绝对误差降低 28.4%–31.4%（robust_greedy/ls/iacs）；robust_ls−nominal_opt = −15.27 px，主体级条件 95% CI [−15.53, −15.00]",
                "H_OPT 内最坏扰动损伤降低 41.4%–46.0%，名义代价 +0.04~+0.15 px；robust_ls 名义代价 +0.147 px（主体级条件 95% CI [+0.047, +0.241]）",
                "H_TEST 上同一批布局的改善小得多（绝对 0.5%–3.3%、损伤 12.7%–23.7%；robust_ls I_abs 3.30% [2.52, 4.12]、I_damage 23.70% [20.41, 27.08]）",
                "放弃名义约束可到损伤 −64.7%，但设计侧与外层 0/5 可行",
                "固定布局复算与冻结主结果逐折逐条件逐位一致；stuck 幅值 0.8/1.6/2.4 下 robust_ls 5/5 折更优（均值降低 19.2%/30.45%/34.45%）",
                "新增随机实例上噪声档方向稳定（noise_s/noise_l 5/5 实例改善），但随机缺测与复合故障 15 个实例中 12 个方向反转（幅度 +0.119~+0.255 px）"],
            "claims_not_supported": [
                "交互代理有效（ρ=0.11–0.28，5/5 折退回真实评估）",
                "44.7% 是最坏绝对误差的降低率（那是损伤降低率）",
                "57–63% 是满足约束时的削减率（那是无约束档）",
                "方法间在同等计算预算下比较（记录用量差一个量级）",
                "鲁棒收益来自布局×粒度的联合优化（最终布局全是 region_mean）",
                "H_TEST 的改善可当作未知扰动分布的泛化率",
                "鲁棒收益可无条件推广到任意扰动实例（stuck=0 时仅 +1.19%、3/5 折；随机缺测/复合故障新实例可反向）",
                "名义代价为零（主体级条件 CI 不含 0）"],
        }
        d["B4_robust"] = {"status": "ready",
                          "source": "R77C_IACS_V2.json + R77C_CONFIRM.json",
                          "derived_by": "r77c_derive.robust_rates / budget_audit / confirm_audit / sensitivity_groups",
                          "meta": meta,
                          "data": {
                              "methods": [m for m in ROB_ORDER if m in sm],
                              "nominal_px": {m: sm[m]["nominal_px"]["mean"] for m in sm},
                              "opt_worst_abs": {m: sm[m]["opt_worst_abs"]["mean"] for m in sm},
                              "opt_worst_damage": {m: sm[m]["opt_worst_damage"]["mean"]
                                                   for m in sm},
                              "test_worst_abs": {m: sm[m]["test_worst_abs"]["mean"]
                                                 for m in sm},
                              "worst_abs_drop": {m: sm[m]["worst_abs_drop"] for m in sm},
                              "worst_rel_damage_drop": {m: sm[m]["worst_rel_damage_drop"]
                                                        for m in sm},
                              "outer_feasible_frac": {m: sm[m]["outer_feasible_frac"]
                                                      for m in sm},
                              "design_feasible_frac": {m: sm[m]["design_feasible_frac"]
                                                       for m in sm},
                              "calls": {m: [v["used"] for v in sm[m]["calls"].values()]
                                        for m in sm},
                              "eps_px": i["eps_px"], "H_opt": i["H_opt"],
                              "H_test": i["H_test"],
                              "proxy_rho": [c["iacs_meta"]["proxy_spearman"]
                                            for c in i["cells"]],
                              # --- R77-Final-Patch 新增：两种改善率 × 两组扰动
                              "rates": {m: rates[m] for m in rates if not m.startswith("_")},
                              "reference": rates["_ref"],
                              "budget": bud,
                              "gran_attribution": gran,
                              # --- P56：固定布局复算、主体级条件 CI、有限敏感性
                              "confirm": ca,
                              "sensitivity": sens}}
    else:
        d["B4_robust"] = {"status": "pending"}

    b = _load("R77C_BEDPRESS_V2.json")
    if b:
        agg = DV.bedpress_agg(b)
        pairs = DV.bedpress_paired(b, agg)
        d["B5_bedpress"] = {"status": "ready",
                            "source": "R77C_BEDPRESS_V2.json",
                            "derived_by": "r77c_derive.bedpress_agg / bedpress_paired",
                            "meta": {
                                "purpose": "在独立数据集的原生任务上复验同一方法论",
                                "sample": "13 受试者 × 25 静态配置 = 325；5 折主体隔离",
                                "model": "岭回归（目标尺度只由设计训练主体拟合）",
                                "label": ("`C11` = 源包 `label/centroid` 字段的 11 个压力质心"
                                          "（垫面像素坐标，未换算物理长度）⇒ 压力场派生量、"
                                          "同模态标签；源包另有 SMPL 参数但未作目标"),
                                "budget": "B=12 标量；网格 13×8=104 区（每区 2×8 px）",
                                "aggregation": ("主口径 = 13 名主体等权（每名 1/13）。"
                                                "折大小 3/3/3/2/2 不等 ⇒ 折等权 ≠ 主体等权；"
                                                "`sd_fold` 是折间 SD，不是主体级 CI"),
                                "error_bar": "C5 条形图为原生单位均值；误差棒为折间 sd",
                                "claims_supported": [
                                    "任务导向布局在原生任务上同样优于能量/均匀/随机"
                                    "（2.809 vs 3.191/3.463/3.327，13 主体等权）",
                                    "JAGO 未超固定粒度贪心（2.835 vs 2.809，配对 CI 含 0）"],
                                "claims_not_supported": [
                                    "跨数据集零样本迁移", "与 SLP 的像素误差可比",
                                    "把 C11 当作独立解剖关节真值 / 人体姿态真值",
                                    "把本结果当\"稀疏接触即可反推姿态\"的证据"]},
                            "data": {"methods": [m for m in BP_ORDER if m in agg],
                                     "err": {m: agg[m]["fold_equal"] for m in agg},
                                     "sd": {m: agg[m]["sd_fold"] for m in agg},
                                     "subj_equal": {m: agg[m]["subj_equal"] for m in agg},
                                     "subj_sd": {m: agg[m]["subj_sd"] for m in agg},
                                     "fold_equal": {m: agg[m]["fold_equal"] for m in agg},
                                     "n_subject": {m: agg[m]["n_subject"] for m in agg},
                                     "paired": b["paired"],
                                     "paired_check": pairs,
                                     "budget": b["budget"], "grid": b["grid"],
                                     "audit": b["audit"]}}
    else:
        d["B5_bedpress"] = {"status": "pending"}

    sh = _load("R77C_SHARED_POS.json")
    if sh:
        d["B6_decoders"] = {"status": "ready",
                            "source": "R77C_SHARED_POS.json",
                            "meta": {
                                "purpose": "共享多布局解码器 vs 定布局 specialist",
                                "sample": "设计验证集（外层训练折内 25% 主体），3 折",
                                "model": "SetDecoder(32.0 万参数) / masked Ridge / 定布局 MLP",
                                "budget": "energy 布局 k=4/8，全 region_mean",
                                "error_bar": "3 折 sd",
                                "claims_supported": [
                                    "SetDecoder 在干净数据上比 specialist 差 1.5–2.1 px（分布代价）",
                                    "SetDecoder 的损伤敏感度更小（shift/loss/noise_l 均更稳）"],
                                "claims_not_supported": [
                                    "非线性优于线性", "SetDecoder 的绝对误差可用于能力结论"]},
                            "data": {"summary": sh["summary"],
                                     "position_effect": sh["position_effect"],
                                     "params": sh["params"],
                                     "train_seconds": sh["train_seconds"]}}
    else:
        d["B6_decoders"] = {"status": "pending"}

    mp = _load("R77C_MLP_POS.json")
    if mp:
        d["B7_mlp_position"] = {"status": "ready",
                                "source": "R77C_MLP_POS.json",
                                "meta": {
                                    "purpose": ("定布局 specialist 的位置通道：区分数值伪影与信息缺失"),
                                    "sample": "设计验证集，5 折",
                                    "model": "MLP(256) 三变体：只吃读数 / 吃读数+坐标(原始 sd) / 吃读数+坐标(sd 保护)",
                                    "budget": "energy 布局 k=4/8",
                                    "error_bar": "5 折 sd",
                                    "claims_supported": [
                                        "零方差位置列 + sd+1e-9 会数值爆炸（误差 ~6e4 px）",
                                        "加 sd 保护后位置效应仍为 0 ⇒ 定布局下位置元数据无可学信息"],
                                    "claims_not_supported": [
                                        "位置编码无效（specialist 结构上无法检验这一点）"]},
                                "data": {"position_effect": mp["position_effect"],
                                         "summary": mp["summary"],
                                         "train_input_meta": mp["train_input_meta"]}}
    else:
        d["B7_mlp_position"] = {"status": "pending"}
    return d


# ------------------------------------------------------------------ 表格
def _w(outdir, name, header, rows):
    """同时写 CSV 与 TSV（UTF-8 无 BOM）。"""
    os.makedirs(outdir, exist_ok=True)
    for ext, delim in (("csv", ","), ("tsv", "\t")):
        p = os.path.join(outdir, "%s.%s" % (name, ext))
        with open(p, "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f, delimiter=delim, lineterminator="\n")
            wr.writerow(header)
            for r in rows:
                wr.writerow(["" if v is None else
                             ("%.6g" % v if isinstance(v, float) else v) for v in r])


def export_tables(d, outdir):
    made = []
    b1 = d["B1_joint"]
    if b1["status"] == "ready":
        rows = []
        ev = b1["data"].get("eval_calls", {})
        for B in b1["data"]["budgets"]:
            for m in ORDER:
                if m not in b1["data"]["err_px"][str(B)]:
                    continue
                e = ev.get(str(B), {}).get(m, {})
                rows.append([B, m, b1["data"]["err_px"][str(B)][m],
                             b1["data"]["sd_px"][str(B)][m],
                             b1["data"]["scalars"][str(B)][m],
                             b1["data"]["zero_info_px"],
                             e.get("mean"), e.get("min"), e.get("max"), e.get("cap")])
        _w(outdir, "T1_joint_layout", ["budget_scalars", "method", "err_px_mean",
                                       "err_px_sd_fold", "scalars_used", "zero_info_px",
                                       "eval_calls_mean", "eval_calls_min",
                                       "eval_calls_max", "eval_calls_cap"], rows)
        made.append("T1_joint_layout")

    t = d["B2_transfer"]
    if t["status"] == "ready":
        rows = []
        for key, v in t["data"]["grid_px"].items():
            X, rest = key.split(">")
            Y, kk = rest.split("|k")
            rows.append([X, Y, int(kk), v])
        rows.sort(key=lambda r: (r[3], r[0], r[1]))
        _w(outdir, "T2_transfer_grid", ["kind_from", "kind_to", "k_regions",
                                        "err_px_test"], rows)
        made.append("T2_transfer_grid")

    b3 = d["B3_equivalence"]
    if b3["status"] == "ready":
        rows = []
        for n, v in b3["data"]["cells"].items():
            pair, lay, kk = n.split("|")
            rows.append([lay.replace("layout=", ""), pair, int(kk.replace("k", "")),
                         v["mean"], v["lo"], v["hi"], v["p_diff"], v["p_holm_diff"],
                         v["p_tost"], v["p_holm_tost"],
                         int(bool(v["equiv_single"])), int(bool(v["equiv_family"])),
                         int(bool(v["diff_sig"])), v["claim"], v["n_subject"]])
        rows.sort(key=lambda r: (r[0], r[1], r[2]))
        _w(outdir, "T3_topology_equivalence",
           ["layout", "pair", "k_regions", "mean_paired_px", "ci_lo", "ci_hi",
            "p_diff", "p_holm_diff", "p_tost", "p_holm_tost",
            "equiv_single", "equiv_family", "diff_sig", "claim", "n_subject"], rows)
        made.append("T3_topology_equivalence")

    b3b = d["B3b_joint_equiv"]
    if b3b["status"] == "ready":
        rows = []
        for n, v in b3b["data"]["cells"].items():
            rival, B = n.split("|B")
            rows.append([int(B), rival, v["mean"], v["lo"], v["hi"],
                         v["p_holm_diff"], v["p_holm_tost"],
                         int(bool(v["equiv_family"])), int(bool(v["diff_sig"])), v["claim"]])
        rows.sort(key=lambda r: (r[0], r[1]))
        _w(outdir, "T4_joint_equivalence",
           ["budget_scalars", "rival", "jago_minus_rival_px", "ci_lo", "ci_hi",
            "p_holm_diff", "p_holm_tost", "equiv_family", "diff_sig", "claim"], rows)
        made.append("T4_joint_equivalence")

    b4 = d["B4_robust"]
    if b4["status"] == "ready":
        rows = []
        rates = b4["data"].get("rates", {})
        bud = b4["data"].get("budget", {}).get("methods", {})
        met = (((b4["data"].get("confirm") or {}).get("bootstrap") or {}).get("metrics") or {})

        def ci2(key, side, stat):
            return met.get(key, {}).get(side, {}).get("ci95", {}).get(stat)

        for m in b4["data"]["methods"]:
            r = rates.get(m, {})
            h, t = r.get("h_opt", {}), r.get("h_test", {})
            bb = bud.get(m, {})
            is_ls = (m == "robust_ls")
            rows.append([m, b4["data"]["nominal_px"][m], b4["data"]["opt_worst_abs"][m],
                         b4["data"]["opt_worst_damage"][m],
                         b4["data"]["test_worst_abs"][m],
                         b4["data"]["worst_abs_drop"][m],
                         b4["data"]["worst_rel_damage_drop"][m],
                         b4["data"]["design_feasible_frac"][m]["nominal_opt"],
                         b4["data"]["outer_feasible_frac"][m]["nominal_opt"],
                         b4["data"]["design_feasible_frac"][m]["energy"],
                         b4["data"]["outer_feasible_frac"][m]["energy"],
                         float(np.mean(b4["data"]["calls"][m])),
                         # --- 新增（R77-Final-Patch）：两种改善率 × 两组扰动 + 预算
                         h.get("I_abs_pct"), h.get("I_damage_pct"),
                         r.get("delta_nominal_px"),
                         t.get("worst_abs_px"), t.get("worst_damage_px"),
                         t.get("I_abs_pct"), t.get("I_damage_pct"),
                         bb.get("declared_cap"), bb.get("used_min"), bb.get("used_max"),
                         bb.get("cap_enforced"),
                         # --- P56：robust_ls−nominal_opt 主体级条件 95% CI（仅 robust_ls 行）
                         met.get("nominal_diff", {}).get("ci95", {}).get("lo") if is_ls else None,
                         met.get("nominal_diff", {}).get("ci95", {}).get("hi") if is_ls else None,
                         ci2("h_opt_worst_abs", "rate", "lo") if is_ls else None,
                         ci2("h_opt_worst_abs", "rate", "hi") if is_ls else None,
                         ci2("h_opt_worst_damage", "rate", "lo") if is_ls else None,
                         ci2("h_opt_worst_damage", "rate", "hi") if is_ls else None,
                         ci2("h_test_worst_abs", "rate", "lo") if is_ls else None,
                         ci2("h_test_worst_abs", "rate", "hi") if is_ls else None,
                         ci2("h_test_worst_damage", "rate", "lo") if is_ls else None,
                         ci2("h_test_worst_damage", "rate", "hi") if is_ls else None])
        _w(outdir, "T5_robust_design",
           ["method", "nominal_px", "opt_worst_abs_px", "opt_worst_damage_px",
            "test_worst_abs_px", "worst_abs_drop_px", "worst_rel_damage_drop_frac",
            "design_feasible_frac_ref_nominalopt", "outer_feasible_frac_ref_nominalopt",
            "design_feasible_frac_ref_energy", "outer_feasible_frac_ref_energy",
            "mean_eval_calls",
            "h_opt_I_abs_pct", "h_opt_I_damage_pct", "delta_nominal_px",
            "h_test_worst_abs_px", "h_test_worst_damage_px",
            "h_test_I_abs_pct", "h_test_I_damage_pct",
            "declared_eval_cap", "eval_calls_min", "eval_calls_max", "cap_enforced",
            "nominal_diff_ci95_lo_px", "nominal_diff_ci95_hi_px",
            "h_opt_I_abs_ci95_lo_pct", "h_opt_I_abs_ci95_hi_pct",
            "h_opt_I_damage_ci95_lo_pct", "h_opt_I_damage_ci95_hi_pct",
            "h_test_I_abs_ci95_lo_pct", "h_test_I_abs_ci95_hi_pct",
            "h_test_I_damage_ci95_lo_pct", "h_test_I_damage_ci95_hi_pct"],
           rows)
        made.append("T5_robust_design")

        # --- P56 补充表：主体级条件 CI（逐指标） + 有限扰动敏感性（逐实例/逐折）
        conf0 = b4["data"].get("confirm") or {}
        met0 = ((conf0.get("bootstrap") or {}).get("metrics") or {})
        rows = []
        if met0:
            nd = met0.get("nominal_diff", {})
            rows.append(["nominal_diff", "robust_ls - nominal_opt",
                         nd.get("point"), (nd.get("ci95") or {}).get("lo"),
                         (nd.get("ci95") or {}).get("hi"), "px"])
            for key, unit in (("h_opt_worst_abs", "px"), ("h_opt_worst_damage", "px"),
                              ("h_test_worst_abs", "px"), ("h_test_worst_damage", "px")):
                v = met0.get(key, {})
                for side in ("base", "robust", "diff"):
                    rows.append(["%s.%s" % (key, side),
                                 "nominal_opt" if side == "base" else
                                 ("robust_ls" if side == "robust" else "robust_ls - nominal_opt"),
                                 v.get(side, {}).get("point"),
                                 (v.get(side, {}).get("ci95") or {}).get("lo"),
                                 (v.get(side, {}).get("ci95") or {}).get("hi"), unit])
                rows.append(["%s.rate" % key, "100*(1-robust/base)",
                             v.get("rate", {}).get("point"),
                             (v.get("rate", {}).get("ci95") or {}).get("lo"),
                             (v.get("rate", {}).get("ci95") or {}).get("hi"), "%"])
        _w(outdir, "T11_robust_confirm_ci",
           ["metric", "contrast", "point", "ci95_lo", "ci95_hi", "unit"], rows)
        made.append("T11_robust_confirm_ci")

        sens0 = b4["data"].get("sensitivity") or {}
        rows = []
        items = [("stuck", x) for x in sens0.get("stuck_amplitudes", [])]
        for grp, g in sorted((sens0.get("random_groups") or {}).items()):
            for x in g["instances"]:
                items.append((grp, x))
        for tag, v in items:
            # per-fold dict keys are fold ids "0".."4"
            folds = [str(f) for f in range(5)]
            row = [v["id"], tag, float(v["id"].split("_")[-1]) if tag == "stuck" else v["id"],
                   v["base_px"], v["robust_px"], v["diff_px"], v["reduction_pct"],
                   v["folds_robust_better"], v["direction"]]
            row += [v.get("per_fold_base_px", {}).get(f) for f in folds]
            row += [v.get("per_fold_robust_px", {}).get(f) for f in folds]
            row += [v.get("per_fold_diff_px", {}).get(f) for f in folds]
            rows.append(row)
        hdr = ["instance_id", "kind", "setting_or_amplitude",
               "nominal_opt_px", "robust_ls_px", "diff_px", "reduction_pct",
               "folds_robust_better", "direction"]
        for pre in ("nominal_opt", "robust_ls", "diff"):
            hdr += ["%s_f%d" % (pre, f) for f in range(5)]
        _w(outdir, "T10_robust_sensitivity", hdr, rows)
        made.append("T10_robust_sensitivity")

    b5 = d["B5_bedpress"]
    if b5["status"] == "ready":
        rows = [[m, b5["data"]["err"][m], b5["data"]["sd"][m],
                 b5["data"]["subj_equal"][m], b5["data"]["budget"],
                 b5["data"]["n_subject"][m], b5["data"]["subj_sd"][m]]
                for m in b5["data"]["methods"]]
        _w(outdir, "T6_bedpress",
           ["method", "err_native_config_equal", "sd_fold", "err_native_subject_equal",
            "budget_scalars", "n_subject", "sd_subject"],
           rows)
        made.append("T6_bedpress")
        chk = {p["pair"]: p for p in b5["data"].get("paired_check", [])}
        rows = [[p["pair"], p["mean"], p["sd"], p["se"], p["ci"]["lo"], p["ci"]["hi"],
                 p["n_subject"], chk.get(p["pair"], {}).get("mean_from_subject_equal"),
                 int(bool(chk.get(p["pair"], {}).get("matches")))]
                for p in b5["data"]["paired"]]
        _w(outdir, "T7_bedpress_paired",
           ["pair", "mean_diff_native", "sd", "se", "ci_lo", "ci_hi", "n_subject",
            "mean_diff_from_subject_equal", "matches_subject_equal"], rows)
        made.append("T7_bedpress_paired")

    b7 = d["B7_mlp_position"]
    if b7["status"] == "ready":
        rows = []
        for k, v in b7["data"]["position_effect"].items():
            kk, name = k.split("|")
            rows.append([int(kk.replace("k", "")), name, v["mean"], v["sd"]])
        rows.sort(key=lambda r: (r[0], r[1]))
        _w(outdir, "T8_mlp_position", ["k_regions", "variant", "position_effect_px",
                                       "sd_fold"], rows)
        made.append("T8_mlp_position")

    b6 = d["B6_decoders"]
    if b6["status"] == "ready":
        rows = []
        for key, v in b6["data"]["summary"].items():
            kk, cond = key.split("|")
            for dec in ("setdecoder", "ridge", "mlp"):
                rows.append([int(kk.replace("k", "")), cond, dec,
                             v[dec]["mean"], v[dec]["sd"]])
        rows.sort(key=lambda r: (r[0], r[1], r[2]))
        _w(outdir, "T9_decoders", ["k_regions", "condition", "decoder",
                                   "err_px_mean", "sd_fold"], rows)
        made.append("T9_decoders")

    with open(os.path.join(outdir, "README_TABLES.md"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write("# 表格数据（Origin / Excel / pandas 可直接读）\n\n"
                "所有 `.csv` 与 `.tsv` 内容相同，仅分隔符不同。UTF-8 无 BOM。\n"
                "数值统一 6 位有效数字；空串表示该字段不适用。\n\n")
        f.write("| 表 | 内容 | 行数 | 关键列 |\n|---|---|---|---|\n")
        for m in made:
            f.write("| `%s.csv` | 见 `_release/FIGDATA.json` → `r77` 段对应面板 `meta` | — | — |\n" % m)
        f.write("\n**单位纪律**：`px` 列一律为像素；`frac` 列为 0–1 比例；"
                "BedPress 的 `native` 列为原生质心单位，**不可**与 px 混算。\n")
    return made


# ------------------------------------------------------------------ 面板
def _save(fig, png_path):
    """同时写 PNG 与矢量 SVG；返回 PNG 路径。

    输出确定性：固定 `svg.hashsalt` 并去掉时间戳/软件字段，使"同数据必同字节"，
    避免重绘产生只有元数据不同的 diff。
    """
    import matplotlib
    matplotlib.rcParams["svg.hashsalt"] = "p56"
    fig.tight_layout()
    fig.savefig(png_path, dpi=170, metadata={"Software": None})
    fig.savefig(png_path[:-4] + ".svg", metadata={"Date": None, "Creator": None})
    import matplotlib.pyplot as plt
    plt.close(fig)
    return png_path


def render_panels(d, outdir, write_data=False, tables=True):
    """从给定的图数据字典渲染 C1–C7。

    `d` 既可以是 `build()` 的产物，也可以是 `_release/FIGDATA.json` 的 `r77` 子树
    ——这样绘图入口只有一个，数据也只有一份。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    made = []

    b1 = d["B1_joint"]
    if b1["status"] == "ready":
        budgets = b1["data"]["budgets"]
        fig, axes = plt.subplots(1, len(budgets), figsize=(4.6 * len(budgets), 3.4),
                                 squeeze=False)
        for ax, B in zip(axes[0], budgets):
            ms = [m for m in ORDER if m in b1["data"]["err_px"][str(B)]]
            v = [b1["data"]["err_px"][str(B)][m] for m in ms]
            e = [b1["data"]["sd_px"][str(B)][m] for m in ms]
            ax.barh(range(len(ms)), v, xerr=e, color="#4f7cac")
            ax.set_yticks(range(len(ms)))
            ax.set_yticklabels(ms, fontsize=8)
            ax.axvline(b1["data"]["zero_info_px"], ls="--", c="gray", lw=1)
            ax.set_xlabel("test error (px, subject-equal)")
            ax.set_title("B = %s scalars" % B, fontsize=9)
            ax.invert_yaxis()
        p = os.path.join(outdir, "C1_joint.png")
        fig.tight_layout()
        _save(fig, p)
        made.append(p)

    t = d["B2_transfer"]
    if t["status"] == "ready":
        kinds = t["data"]["kinds"]
        fig, ax = plt.subplots(figsize=(5.8, 3.4))
        labels, vals = [], []
        for Y in kinds:
            for X in kinds:
                key = "%s>%s|k12" % (X, Y)
                if key in t["data"]["grid_px"]:
                    own = t["data"]["grid_px"]["%s>%s|k12" % (Y, Y)]
                    labels.append("%s>%s" % (X, Y))
                    vals.append(100 * (t["data"]["grid_px"][key] / own - 1))
        order = np.argsort(vals)
        ax.barh([labels[i] for i in order], [vals[i] for i in order], color="#c0504d")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("transfer penalty vs own-granularity layout (%), k=12")
        ax.set_title("granularity transfer is cheap; ranking is not a layout", fontsize=9)
        p = os.path.join(outdir, "C2_transfer.png")
        fig.tight_layout()
        _save(fig, p)
        made.append(p)

    b3 = d["B3_equivalence"]
    if b3["status"] == "ready":
        fig, ax = plt.subplots(figsize=(6.6, 4.4))
        keys = sorted([k for k in b3["data"]["cells"] if "k12" in k])
        y = np.arange(len(keys))
        m = [b3["data"]["cells"][k]["mean"] for k in keys]
        lo = [m[i] - b3["data"]["cells"][k]["lo"] for i, k in enumerate(keys)]
        hi = [b3["data"]["cells"][k]["hi"] - m[i] for i, k in enumerate(keys)]
        col = ["#4f7cac" if b3["data"]["cells"][k]["equiv_family"] else "#c0504d"
               for k in keys]
        for i in range(len(keys)):
            ax.errorbar(m[i], y[i], xerr=[[lo[i]], [hi[i]]], fmt="o", ms=3, lw=1,
                        color=col[i])
        ax.axvline(0, color="k", lw=0.8)
        for v in (-b3["data"]["margin_px"], b3["data"]["margin_px"]):
            ax.axvline(v, ls=":", color="#999")
        ax.set_yticks(y)
        ax.set_yticklabels(keys, fontsize=6)
        ax.set_xlabel("mean paired difference (px); dotted = ±0.30 px margin; "
                      "blue = family-wise equivalent, red = not")
        ax.set_title("B3 topology / normalisation equivalence (TOST)", fontsize=9)
        p = os.path.join(outdir, "C3_equivalence.png")
        fig.tight_layout()
        _save(fig, p)
        made.append(p)

    b3b = d["B3b_joint_equiv"]
    if b3b["status"] == "ready":
        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        keys = sorted(b3b["data"]["cells"])
        y = np.arange(len(keys))
        m = [b3b["data"]["cells"][k]["mean"] for k in keys]
        lo = [m[i] - b3b["data"]["cells"][k]["lo"] for i, k in enumerate(keys)]
        hi = [b3b["data"]["cells"][k]["hi"] - m[i] for i, k in enumerate(keys)]
        ax.errorbar(m, y, xerr=[lo, hi], fmt="o", ms=3, lw=1, color="#333")
        for v in (-b3b["data"]["margin_px"], b3b["data"]["margin_px"]):
            ax.axvline(v, ls=":", color="#999")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(keys, fontsize=7)
        ax.set_xlabel("JAGO minus baseline (px); negative = JAGO better")
        ax.set_title("B3b joint-optimisation family (TOST margin 0.30 px)", fontsize=9)
        p = os.path.join(outdir, "C6_joint_equiv.png")
        fig.tight_layout()
        _save(fig, p)
        made.append(p)

    b4 = d["B4_robust"]
    if b4["status"] == "ready":
        ms = b4["data"]["methods"]
        x = np.arange(len(ms))
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        ax.bar(x - 0.27, [b4["data"]["nominal_px"][m] for m in ms], 0.27,
               label="nominal R0 (clean)")
        ax.bar(x, [b4["data"]["opt_worst_abs"][m] for m in ms], 0.27,
               label="H_OPT worst abs (5 optimised conditions)")
        ax.bar(x + 0.27, [b4["data"]["test_worst_abs"][m] for m in ms], 0.27,
               label="H_TEST worst abs (4 non-optimised conditions)")
        # P56：仅对 nominal_opt / robust_ls 的 H_OPT、H_TEST 最坏绝对柱加
        # 主体级条件 95% CI（折内主体聚类配对 bootstrap）
        met = (((b4["data"].get("confirm") or {}).get("bootstrap") or {}).get("metrics") or {})
        for off, key, vals_key in ((0.0, "h_opt_worst_abs", "opt_worst_abs"),
                                   (0.27, "h_test_worst_abs", "test_worst_abs")):
            xs, vs, elo, ehi = [], [], [], []
            for i, m in enumerate(ms):
                if m not in ("nominal_opt", "robust_ls"):
                    continue
                side = "base" if m == "nominal_opt" else "robust"
                ci = met.get(key, {}).get(side, {}).get("ci95")
                if not ci:
                    continue
                v = b4["data"][vals_key][m]
                xs.append(i + off); vs.append(v)
                elo.append(max(0.0, v - ci["lo"])); ehi.append(max(0.0, ci["hi"] - v))
            if xs:
                ax.errorbar(xs, vs, yerr=[elo, ehi], fmt="none", ecolor="black",
                            elinewidth=1.0, capsize=2.5, zorder=5,
                            label=("subject-clustered 95% conditional CI"
                                   if off == 0.0 else None))
        ax.set_xticks(x)
        ax.set_xticklabels(ms, rotation=18, fontsize=7)
        ax.set_ylabel("px")
        ax.set_title("B4 constrained robust design (B=12, eps=0.30 px); "
                     "I_abs and I_damage are different denominators", fontsize=8)
        ax.legend(fontsize=5.8)
        ax.text(0.0, -0.26, "error bars: subject-clustered 95% conditional CI "
                "(10,000 paired bootstraps; fixed weights/folds/full test frames); "
                "only nominal_opt & robust_ls",
                transform=ax.transAxes, fontsize=6.0, color="0.35", va="top")
        p = os.path.join(outdir, "C4_robust.png")
        fig.tight_layout()
        _save(fig, p)
        made.append(p)

    b5 = d["B5_bedpress"]
    if b5["status"] == "ready":
        ms = b5["data"]["methods"]
        fig, ax = plt.subplots(figsize=(5.4, 3.3))
        ax.bar(range(len(ms)), [b5["data"]["subj_equal"][m] for m in ms],
               yerr=[b5["data"]["sd"][m] for m in ms], color="#6a9f58")
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels(ms, rotation=18, fontsize=7)
        ax.set_ylabel("centroid error (native units)")
        ax.set_title("B5 BedPress native task (B=%d)" % b5["data"]["budget"], fontsize=9)
        ax.text(0.0, -0.30, "bars = 13-subject equal weight; "
                "error bars = fold-to-fold sd (not a subject-level CI)",
                transform=ax.transAxes, fontsize=6.5, color="0.35", va="top")
        p = os.path.join(outdir, "C5_bedpress.png")
        fig.tight_layout()
        _save(fig, p)
        made.append(p)

    b7 = d["B7_mlp_position"]
    if b7["status"] == "ready":
        fig, ax = plt.subplots(figsize=(5.4, 3.0))
        items = [(k, v) for k, v in b7["data"]["position_effect"].items()]
        items.sort()
        labs = [k for k, _ in items]
        vals = [v["mean"] for _, v in items]
        cols = ["#c0504d" if abs(v) > 1 else "#4f7cac" for v in vals]
        ax.barh(range(len(vals)), vals, color=cols)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(labs, fontsize=7)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("position effect (px), known − unknown")
        ax.set_title("B7 fixed-layout MLP position channel: artifact vs no-signal",
                     fontsize=9)
        p = os.path.join(outdir, "C7_mlp_position.png")
        fig.tight_layout()
        _save(fig, p)
        made.append(p)

    if write_data:
        p = os.path.join(REL, "FIGDATA77C.json")
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
        print("wrote", p)
    if tables:
        tabs = export_tables(d, os.path.join(outdir, "tables"))
        print("tables:", ", ".join(tabs))
    for m in made:
        print("  fig", m)
    return made


def render(outdir):
    """独立入口：重建图数据 → 渲染 → 写 `FIGDATA77C.json` → 导出 T1–T9。"""
    return render_panels(build(), outdir, write_data=True, tables=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", default=None)
    a = ap.parse_args()
    if a.render:
        render(a.render)
    else:
        print(json.dumps({k: (v.get("status") if isinstance(v, dict) and "status" in v
                              else "meta") for k, v in build().items()},
                         ensure_ascii=False, indent=1))

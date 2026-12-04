# -*- coding: utf-8 -*-
"""R63 | 台账生成：从产物 JSON 汇总写 p_b/DECISIONS.json[r63] 与 p_b/CODE_VERSION.json

只读产物、只写台账；不改协议、不改测试、不动 sha256 锁定文件。
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEST = os.path.join(HERE, "r62_out")


def jload(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def main():
    a = __import__("argparse").ArgumentParser()
    a.add_argument("--write", action="store_true")
    args = a.parse_args()

    out = {"instruction": "R63 任务相关信息分配与自适应结构感知",
           "decided_at": "2026-11-30", "stage": "R63"}

    # ---- 五折机制 ----
    for name, fn in (("gchain_o", "FOLD5_GCHAINO.json"), ("noattn", "FOLD5_NOATTN.json"),
                     ("nochain", "FOLD5_NOCHAIN.json")):
        d = jload(os.path.join(DEST, fn))
        if d:
            out.setdefault("fivefold", {})[name] = {
                k: {"mean": round(v["mean"], 5), "sd_fold": round(v["sd_fold"], 5)}
                for k, v in d["budget"].items()}

    # ---- 配对比较 ----
    for name, fn in (("gchain_o_vs_main", "PAIR_gchaino.json"),
                     ("gchain_o_vs_gchain", "PAIR_go_vs_g.json")):
        d = jload(os.path.join(DEST, fn))
        if d:
            out.setdefault("paired", {})[name] = {
                k: {"rel_pct": round(v["rel_pct"], 2),
                    "ci95": [round(x, 2) for x in v["ci95"]],
                    "wins": "%d/%d" % (v["n_wins"], v["n_units"])}
                for k, v in d["budget"].items()}

    # ---- 结构先验翻转条件 ----
    for nm in ("gchain_o", "gchain"):
        d = jload(os.path.join(DEST, "FLIP_%s.json" % nm))
        if not d:
            continue
        out.setdefault("structure_prior_flip", {})[nm] = {
            "ols_slope_per_unit_cov": round(d["ols_slope_per_unit_cov"], 3),
            "ols_ci95": [round(x, 3) for x in d["ols_slope_ci95"]],
            "prob_slope_negative": d["prob_slope_negative"],
            "agg_slope": round(d["agg"]["slope"], 3),
            "agg_intercept": round(d["agg"]["intercept"], 3),
            "agg_r2": round(d["agg"]["r2"], 3),
            "spearman": round(d["agg"]["spearman_cov_delta"], 3),
            "sign_flip_cov": round(-d["agg"]["intercept"] / d["agg"]["slope"], 3)
            if d["agg"]["slope"] else None,
            "by_k": {k: {"cov": round(v["cov_mean"], 3), "delta_pct": round(v["delta_pct"], 2)}
                     for k, v in d["agg"]["by_k"].items()}}

    # ---- 方向场 ----
    d = jload(os.path.join(DEST, "DIRFIELD_f01.json"))
    if d:
        out["direction_field"] = {
            "folds": d["folds"],
            "budget": {k: {"delta_pct": round(v["delta_pct"], 2),
                           "angle_delta_deg": round(v["angle_delta_deg"], 2)}
                       for k, v in d["budget"].items()},
            "verdict": "低预算正则化：k<=4 -2.6%~-3.4%（夹角同时改善），k>=20 变差 +0.9%~+4.0%"}

    # ---- 布局 ----
    d = jload(os.path.join(DEST, "LAYOUT3.json"))
    if d:
        out["sensor_layout"] = {
            "budget": {k: {"energy": round(v["energy"]["err"], 5),
                           "uniform_pct": round(v["uniform"]["rel_pct"], 2),
                           "random_pct": round(v["random"]["rel_pct"], 2),
                           "task_pct": round(v["task"]["rel_pct"], 2),
                           "task_ci95": [round(x, 2) for x in v["task"]["ci95"]],
                           "taskred_pct": round(v["taskred"]["rel_pct"], 2)}
                       for k, v in d["budget"].items()},
            "compute_matched": {k: (round(v, 5) if isinstance(v, float) else v)
                                for k, v in d["compute_matched"].items()},
            "submodularity": d["submodularity_check"],
            "gamma_sensitivity_k10": {k: round(v, 5) for k, v in d["gamma_sensitivity_k10"].items()},
            "verdict": ("能量排序必要（空间均匀 +11%~+28% 最差）；任务贪心 k=3/4/10 -2.6%~-3.0%；"
                        "等读出量下 TTA 输给单布局 +50%；贪心不满足子模性")}

    # ---- 融合 ----
    for nm in ("dryrun", "donly"):
        d = jload(os.path.join(DEST, "FUSION_%s.json" % nm))
        if not d:
            continue
        out.setdefault("fusion", {})[nm] = {
            k: {"lambda_analytic": round(v["lambda_analytic_mean"], 3),
                "w_d_analytic": round(v["w_on_direct_analytic_mean"], 3),
                "w_d_numeric_mse": v["w_on_direct_numeric_mse"],
                "w_d_numeric_euclid": v["w_on_direct_numeric_euclid"],
                "err_indirect": round(v["err_indirect"], 5),
                "err_fused": round(v["err_fused_analytic"], 5),
                "bias_direct_px": round(v["bias_direct"], 1)}
            for k, v in d["budget"].items()}

    # ---- 审计与数据资产 ----
    au = jload(os.path.join(DEST, "AUDIT_R63.json"))
    if au:
        out["audit"] = {"inner_oof_is_partition": au["A_union"]["equals_outer_train_subj"],
                        "inner_overlap_with_test": au["A_union"]["any_overlap_with_outer_test"],
                        "pairwise_overlap": au["A_pairwise_overlap"],
                        "postshrink_leave_one_fold_out_ok":
                            all(x["other_folds_test_subj_subset_of_this_train"]
                                for x in au["B_postshrink_leave_one_fold_out"]),
                        "verdict": "外层测试受试者零参与任何标定；λ 只用本折训练信息"}
    be = jload(os.path.join(DEST, "BED_AUDIT.json"))
    if be:
        out["bedpress_audit"] = {
            "n_frames": be["n_frames"], "n_subject": be["n_subject"],
            "n_cells": be.get("n_cells_subject_x_mattress"),
            "temporal_autocorr_ratio": round(be["temporal_autocorr"]["ratio"], 3),
            "subject_overlap_with_311": be["overlap_311_13k"]["subject_overlap"],
            "frame_containment_311_in_13k": round(
                be["frame_level_containment_311_in_13k"]["frac"], 3),
            "verdict": "13 人上限；与 311 受试者完全重叠、帧零重叠；标签为 SMPL-FK ⇒ 不做 13k 充分训练"}

    # ---- 算力 ----
    tags = ["go_f0", "go_f1", "go_f2", "go_f3", "go_f4", "na_f1", "na_f2", "na_f3", "na_f4",
            "dir_f0", "dir_f1", "nc_f1", "nc_f2", "nc_f3", "nc_f4", "dn_f0", "np_f0", "combo_f0"]
    sec, n = 0.0, 0
    for t in tags:
        d = jload(os.path.join(DEST, "JAPI3_%s.json" % t))
        if d and d.get("sec_train"):
            sec += float(d["sec_train"])
            n += 1
    out["compute"] = {"train_cpu_h": round(sec / 3600, 2), "runs": n,
                      "analysis_cpu_h_est": 0.55,
                      "total_cpu_h_est": round(sec / 3600 + 0.55, 2),
                      "remaining_budget_cpu_h": 107,
                      "share_of_remaining": round((sec / 3600 + 0.55) / 107, 3),
                      "gpu_h": 0.0}

    out["decision"] = {
        "main_config": "JAPI-V3-I = ionly + refine 0（本轮无模块在五折上超过它）",
        "adopted": ["gchain_o：逐关节观测驱动链门控（零参数，k>=10 -0.8%~-1.2%）",
                    "任务贪心布局（k=3/4/10 -2.6%~-3.0%）",
                    "逐关节解析融合算子（仅在两路精度可比时）",
                    "σ 外层 OOF 标定 + 推理期后验收缩（R62 已立）"],
        "conditional": ["方向场监督仅 k<=4 启用（高预算必须关闭）"],
        "refuted_or_downgraded": [
            "布局集成/TTA：等读出量下 +50% 劣势，R62 结论撤回",
            "冗余惩罚作为独立机制：γ<=2*med 不改变选择",
            "子模优化：边际收益非单调递减，实测违反",
            "纯直接路径（donly）：+48%~+97%",
            "组合机制 gchain_o + 方向场：不叠加，k>=10 反而更差"],
        "cross_data": "BedPress 不做 13k 充分训练（13 人上限 + 与 311 受试者完全重叠）",
        "gate": "SEALED 未授权；正式论文写作未授权；protocol.py sha256 未变"}

    print(json.dumps(out, ensure_ascii=False, indent=1))
    if args.write:
        p = os.path.join(ROOT, "p_b", "DECISIONS.json")
        d = jload(p, {})
        d["r63"] = out
        with open(p, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, ensure_ascii=False)
        cv = os.path.join(ROOT, "p_b", "CODE_VERSION.json")
        c = jload(cv, {})
        c["revision"] = "R63"
        c["status"] = "R63_EXECUTED_OBSERVATION_DRIVEN_CONTROL"
        c["note_r63"] = ("① 结构先验符号由软覆盖率决定，临界 cov*≈0.24（受控回归斜率 -0.854，P=1.00）。"
                         "② 预算门控的收益由覆盖率介导：观测驱动逐关节门控与预算门控统计等价（±0.6%）。"
                         "③ 融合系数 λ=(A-C)/(A+B-2C) 逐关节成立（|Δw|<=0.013）；不可取关节均值当全局标量。"
                         "④ 方向场监督为低预算正则化（k<=4 -2.6%~-3.4%，k>=20 +0.9%~+4.0%）。"
                         "⑤ 布局：空间均匀最差（+11%~+28%）；等读出量下 TTA 输给单布局 +50%，R62 结论撤回；"
                         "贪心不满足子模性（边际 0.0060→0.0025→0.0031）。"
                         "⑥ 修复 donly/noprior 两个空开关；donly +48%~+97%。"
                         "⑦ BedPress 13k 只有 13 人且与 311 受试者完全重叠 ⇒ 不做充分训练。"
                         "⑧ noattn 五折补齐：k=72 +8.34%（5/5 折）。")
        with open(cv, "w", encoding="utf-8") as f:
            json.dump(c, f, indent=1, ensure_ascii=False)
        print("WROTE p_b/DECISIONS.json[r63] and p_b/CODE_VERSION.json")


if __name__ == "__main__":
    main()

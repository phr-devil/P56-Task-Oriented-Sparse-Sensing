# -*- coding: utf-8 -*-
"""R71 | 台账生成：终验结论 / 止损判定 / 逐轴证据强度 → p_b/DECISIONS.json[r71]

与 R70 的差别：本轮的算力**按审计字段精确计**，不再用 npz 条目数外推
（R70 的 10822 是上限估计，会把历史缓存重复计入）。
只读产物、只写台账；不动协议与 sha256 锁定文件。
"""
import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEST = os.path.join(HERE, "r62_out")

S_PER_EVAL_T = 2.93     # 2000 帧评估侧
S_PER_EVAL_D = 0.59     # 400 帧设计侧
CUM_BEFORE = 84.46      # R62..R70 累计（r70_ledger 写入值）


def jload(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def jwrite(p, obj):
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def count_evals():
    """按各工件 audit 里的 n_forward_* 精确求和（同一条目只算一次）。"""
    tot_t = tot_d = 0
    per = {}
    for pat, key in (("FIN71_f*.json", "fin"), ("PERT71_f*.json", "pert"), ("FAIL71_f*.json", "fail")):
        t = d = 0
        for p in sorted(glob.glob(os.path.join(DEST, pat))):
            a = jload(p, {}).get("audit", {})
            t += int(a.get("n_forward_test", 0) or 0)
            d += int(a.get("n_forward_design", 0) or 0)
        per[key] = {"test": t, "design": d}
        tot_t += t
        tot_d += d
    return tot_t, tot_d, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    t, d, per = count_evals()
    cpu_h = (t * S_PER_EVAL_T + d * S_PER_EVAL_D) / 3600.0
    A = jload(os.path.join(DEST, "ALG71.json"), {})
    AF = jload(os.path.join(DEST, "ALG71F.json"), {})
    S = jload(os.path.join(DEST, "STAT71.json"), {})
    P = jload(os.path.join(DEST, "PERTANA71.json"), {})

    out = {
        "instruction": "R71 最终算法验证与科研收尾",
        "decided_at": "2026-12-02", "stage": "R71",
        "prereg": "无（判定表成文于分析期，报告 §6 已声明非预注册；R70 同）",
        "corrections_to_r70": {
            "subset_not_shared": "R70 的 PART70/PART2 子集含候选号 ci（逐候选随机），"
                                 "并非『候选间共用』；本轮改确定性规则 alt/blk/tail",
            "diffrob_effect_retracted": {"r70_seen": -0.282, "r70_unseen": -0.303,
                                         "r71_after_decoupling": -0.014,
                                         "r71_mdd_re": 0.884,
                                         "verdict": "撤回：R70 的『未见』只换了随机种子，与选择条件同族"},
            "two_axis_orthogonality_retracted": {
                "r70_k12_rho": 0.132, "r71_k4_rho": 0.320,
                "r71_noiseless_rho_range": [0.393, 0.466],
                "verdict": "撤回『正交』；改称『弱到中等相关，随 k 衰减』"},
            "plainrob_k4_mdd_flip": {"r70": {"mu": -0.408, "mdd_re": 0.401, "pass": True},
                                     "r71": {"mu": -0.409, "mdd_re": 0.434, "pass": False},
                                     "note": "口径差（4 个纯位移 vs 5 个含 nz0.20），边界翻转，如实记录"},
        },
        "perturbation_taxonomy": {
            "classes": ["whole(共模)", "partial(S 内同向)", "zeromean(净零形变)", "failure(丢失读数)"],
            "magnitude_pct_m6_k12": {k: round(float(v["mean"]), 2)
                                     for k, v in (P.get("summary") or {}).items()},
            "zeromean_minus_partial_pp": round(float(P["pair"]["净零 − 同向"]["mean"]), 2),
            "failure_minus_partial_pp": round(float(P["pair"]["丢失 − 同向"]["mean"]), 2),
            "budget_channel_pp": round(float(P["pair"]["不计预算 − 照计预算"]["mean"]), 2),
            "order_corr": {"whole_vs_failure": 0.042, "whole_vs_partial": 0.678,
                           "partial_vs_failure": 0.314},
            "verdict": "移动与丢失是两类风险（ρ=0.042，高信噪比下）；丢失严重 4.6 倍；budget 通道近乎无效",
        },
        "final_competition": {
            "k4_5fold_axes": {nm: {"common": v.get("common"), "diff_sel": v.get("diff_sel"),
                                   "diff_unseen": v.get("diff_unseen"), "zeromean": v.get("zeromean"),
                                   "nom_cost": v.get("nom")}
                              for nm, v in (A.get("method") or {}).items()},
            "failure_axis": {nm: {"fail": v.get("fail"), "fail1": v.get("fail1"), "nom_cost": v.get("nom")}
                             for nm, v in (AF.get("method") or {}).items()},
            "pareto": "nomopt 在 (nom, common, diff, zeromean, failure) 五维上不被任何方法支配",
            "significant_bad": ["plainrob|diff_sel +0.454", "plainrob|fail +0.686",
                                "plainrob|fail1 +0.667", "failrob3|fail1 +0.230",
                                "fps|diff_unseen +0.946", "grid|diff_unseen +0.470",
                                "rand|diff_unseen +0.610"],
        },
        "statistics": {
            "parallel_assumption": {"alt_vs_blk_r": S["parallel"]["alt_vs_blk"]["pearson"],
                                    "verdict": "平行性不成立（负相关）⇒ 经典衰减公式不可用"},
            "noiseless_axis_corr": {k: round(v["spearman"], 3) for k, v in (S.get("noiseless") or {}).items()},
            "d_to_t_transfer": {k: round(v["rho"], 3) for k, v in (S.get("transfer") or {}).items()},
            "verdict": "差模读数可迁移(ρ=0.743)；选择器失败不是测量问题，是目标无改善空间",
        },
        "decision": {
            "diffrob": "降级为诊断/测量方法（3 次前向可测移位后退化，ρ(D,T)=0.743），不作为设计算法",
            "robust_rerank_line": "关闭（ECR/plainrob/rob6/diffrob 四轮均无联合净收益）",
            "design_tool_default": "nomopt；rob6 的 +5pp 满足率列为待复核线索（未做显著性检验）",
            "kept_findings": ["P1 移动≠丢失（4.6 倍，ρ=0.042）", "P2 强次可加（一阶 R² 全负）",
                              "P3 净零比同向更糟（+2.90pp，97%）", "P4 选择-评估耦合可造出 −0.30 的假效应"],
        },
        "compute": {
            "n_forward_test": t, "n_forward_design": d, "per_artifact": per,
            "round_cpu_h": round(cpu_h, 2), "cum_before": CUM_BEFORE,
            "cumulative_cpu_h": round(CUM_BEFORE + cpu_h, 2),
            "budget_cpu_h": 120, "remaining_cpu_h": round(120 - CUM_BEFORE - cpu_h, 2),
            "concurrency": "峰值 3 进程 × 4–5 线程 = 14 线程，符合 HANDOFF §6",
            "note": "按 audit 字段精确计，不重复计入历史缓存",
        },
        "gates": {"py_compile": "9 files OK", "pytest": "120 passed",
                  "protocol_sha256_prefix": "14678defeb929058"},
    }

    print(json.dumps(out["compute"], ensure_ascii=False, indent=1))
    if not a.write:
        print("\n[dry-run] 未写入。加 --write 落盘。")
        return

    dec = jload(os.path.join(ROOT, "p_b", "DECISIONS.json"), {})
    dec["r71"] = out
    jwrite(os.path.join(ROOT, "p_b", "DECISIONS.json"), dec)

    cv = jload(os.path.join(ROOT, "p_b", "CODE_VERSION.json"), {})
    cv["revision"] = "R71"
    cv["r71"] = {"scripts": sorted(os.path.basename(p) for p in glob.glob(os.path.join(HERE, "r71_*.py"))),
                 "artifacts": ["ALG71.json", "ALG71F.json", "STAT71.json", "PERTANA71.json",
                               "DESIGN71.json", "FIN71_f0..4.json", "PERT71_f0..4.json",
                               "FAIL71_f0..4.json"],
                 "report": "_evidence/R71_RESULTS_2026-12-02.md"}
    jwrite(os.path.join(ROOT, "p_b", "CODE_VERSION.json"), cv)
    print("\n写入 DECISIONS.json[r71] 与 CODE_VERSION.json（revision=R71）")


if __name__ == "__main__":
    main()

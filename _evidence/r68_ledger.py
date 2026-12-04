# -*- coding: utf-8 -*-
"""R68 | 台账生成：可靠性机制 / ECR / 设计工具 / 理论修正 → p_b/DECISIONS.json[r68]

只读产物、只写台账；不动协议与 sha256 锁定文件。
"""
import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEST = os.path.join(HERE, "r62_out")

# 算力标定：单次 2000 帧布局评估 = 2.93 CPU·s（由 800 帧/290 s/2.4 核实测外推，见报告 §7）
CPU_S_PER_EVAL_2000 = 2.93


def jload(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def count_evals():
    """从缓存条目数统计实际前向次数（每项 = 一次布局×条件 的前向）。"""
    n = 0
    for pat in ("P68_f*.npz", "X68_f*.npz", "R68c_f*.npz", "S68_f*.npz"):
        for p in glob.glob(os.path.join(DEST, pat)):
            z = __import__("numpy").load(p, allow_pickle=True)
            n += len([k for k in z.files if "|" in k])
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    out = {"instruction": "R68 可靠性驱动的原创传感器逆向设计",
           "decided_at": "2026-12-01", "stage": "R68"}

    th = jload(os.path.join(DEST, "THEORY68.json"))
    if th:
        out["theory_fix"] = {
            "identity": {
                "r67_statement": "V_gen = V_tr + δ, δ = b(S) − b(S∪{r}), b = Ĝ_tr − G",
                "corrected": "V_te − V_tr = b(S∪{r}) − b(S), b(S) = f_tr(S) − f_te(S)",
                "empirical_check": {
                    "n_nested_pairs": th["T1_identity"]["summary"]["n"],
                    "delta_mean_px": round(th["T1_identity"]["summary"]["delta_mean"], 3),
                    "delta_sd_px": round(th["T1_identity"]["summary"]["delta_sd"], 3),
                    "b_mean_px": round(th["T1_identity"]["summary"]["b_mean"], 3),
                    "sign_matches_neg_bgap_all_folds": all(
                        v["same_as_bS_minus_bT"] for v in th["T1_identity"]["per_fold"].values()),
                },
                "naming": "b 是总体转移间隙（population transfer gap），不是估计偏差",
            },
            "resolution": {
                "formula": "MDD = (z_{1−α/2m} + z_{0.8}) · se",
                "se_px": {k: round(v["se"], 4) for k, v in th["T3_resolution"]["se"].items()},
                "mdd_px": {k: {m: round(x, 3) for m, x in v.items()}
                           for k, v in th["T3_resolution"]["mdd"].items()},
                "note": "0.25 px 只在 k=5/6 且约 20 次比较时成立；k=12 为 0.08–0.13 px",
            },
            "tost": {
                "margin_px": th["margin_px"],
                "n_pairs": len(th["T4_tost"]),
                "n_equivalent": sum(1 for v in th["T4_tost"].values() if v["equiv"]),
                "lcb_vs_plain_all_equiv": all(
                    v["equiv"] for k, v in th["T4_tost"].items() if k.startswith("r67/task_lcb")),
            },
        }

    an = jload(os.path.join(DEST, "ANA68.json"))
    if an and an.get("M1_class"):
        out["mechanism"] = {
            k: {"nom_span_px": round(v["mean_nom_span"], 3),
                "robust_mean_span_px": round(v["mean_rob_span"], 3),
                "robust_worst_span_px": round(v["mean_worst_span"], 3),
                "q90_span_px": round(v["mean_q90_span"], 3),
                "rho_nom_vs_robust": round(v["mean_rho"], 3),
                "rho_nom_vs_q90": round(v["mean_rho_nom_q90"], 3),
                "n_switch": v["n_switch"], "n_fold": len(v["per_fold"]),
                "switch_nominal_cost_px": round(v["mean_nom_penalty"], 3),
                "switch_robust_gain_px": round(v["mean_rob_gain"], 3),
                "minimax_nominal_cost_px": round(v["mean_worst_cost"], 3),
                "minimax_worst_gain_px": round(v["mean_worst_gain"], 3),
                "pert_span_pp": {c: round(x, 2) for c, x in v["mean_pert_span"].items()}}
            for k, v in an["M1_class"].items()}
    if an and an.get("M2_mech"):
        out["mechanism_predictors"] = {
            k: {"n": v["n"], "corr": {c: round(x, 3) for c, x in v["corr"].items()},
                "fragile_regions": [(r, round(d["delta"], 2)) for r, d in v["region_effect"]["fragile_top"]],
                "robust_regions": [(r, round(d["delta"], 2)) for r, d in v["region_effect"]["robust_top"]]}
            for k, v in an["M2_mech"].items()}

    rk = jload(os.path.join(DEST, "RK68_f0.json")) and True
    dg = jload(os.path.join(DEST, "DESIGN68.json"))
    if dg:
        out["design_tool"] = {
            "kstar": {c: {s: {e: k for e, k in v["kstar"].items()}
                          for s, v in row.items()}
                      for c, row in dg["kstar"].items()},
            "equal_precision_saving": dg["saving"],
            "unreachable": dg["boundary"],
            "n_pooled_subjects": dg["n_pooled_subj"],
        }

    sm = jload(os.path.join(DEST, "SUBMOD68_f0.json"))
    vals = []
    if sm:
        import numpy as np
        for F in range(5):
            d = jload(os.path.join(DEST, "SUBMOD68_f%d.json" % F))
            if not d:
                continue
            for row in d["per_fold"]["f%d" % F]:
                vals.append((row["vA"], row["vB"], row["gamma"]))
        if vals:
            vA = np.array([v[0] for v in vals])
            vB = np.array([v[1] for v in vals])
            gm = np.array([v[2] for v in vals if v[2] is not None])
            out["submodularity"] = {
                "n_trials": len(vals),
                "violation_frac": float((vB > vA).mean()),
                "violation_over_0p25px": float(((vB - vA) > 0.25).mean()),
                "mean_vA": float(vA.mean()), "mean_vB": float(vB.mean()),
                "gamma_median": float(np.median(gm)), "gamma_iqr": [float(np.percentile(gm, 25)),
                                                                    float(np.percentile(gm, 75))],
                "note": "γ=1 加性；DR 违例以 0.25 px 为可分辨阈",
            }

    ne = count_evals()
    out["compute"] = {
        "note": "R68 零训练；前向次数来自各缓存条目数（每项=一次布局×条件 ×2000/1000 帧）",
        "n_forward_evals": ne,
        "cpu_s_per_eval_2000": CPU_S_PER_EVAL_2000,
        "analysis_cpu_h_est": round(ne * CPU_S_PER_EVAL_2000 / 3600.0, 2),
        "round_total_cpu_h": round(ne * CPU_S_PER_EVAL_2000 / 3600.0, 2),
        "cumulative_cpu_h": round(53.24 + ne * CPU_S_PER_EVAL_2000 / 3600.0, 2),
        "budget_cpu_h": 120,
        "remaining_cpu_h": round(120 - 53.24 - ne * CPU_S_PER_EVAL_2000 / 3600.0, 2),
    }

    out["decision"] = {
        "adopted": [
            "等价类内稳健择优（ECR）：不搜新布局，只在名义可证等价的集合里按扰动风险/尾部重排",
            "以 minimax（跨扰动最差）而非均值作为可靠性目标——均值差在 MDD 以下，最差差在 MDD 之上",
            "TOST 作为等价判据（margin 0.25 px），替代“CI 跨 0”",
            "MDD 逐 k 逐比较数报告，取消“0.25 px 普适分辨率”的说法",
            "δ 恒等式改写为 V_te − V_tr = b(S∪{r}) − b(S)，b 改名总体转移间隙",
        ],
        "rejected": [
            "以扰动均值作为可靠性目标（差异低于 MDD）",
            "“LCB 比 plain 更差”的表述（TOST 证等价）",
            "“0.25 px 是普适分辨率”",
            "把 k=5/6 的差值当成待修缺陷（R67 已撤回，R68 用 TOST 再确认）",
            "“可靠性布局在 k=12 全面优于能量排序/严格 OOF”——留出验证：相对 energy 的 −0.679 px 中 −0.668 来自候选集生成，"
            "可靠性目标仅 −0.012；相对 task_strict 最差口径 −0.111（CI 含 0）",
            "把设计侧池化节省 38%/29% 当卖点——留出侧同口径仅 25–40%，且只在 ε∈[12,14]、对 energy/p16 成立",
        ],
        "scope_limit": {
            "ecr_valid_k": "k=6（可靠性目标净贡献 −0.166 px 最差口径，5/5 折同向）",
            "ecr_null_k": "k=12（净贡献 −0.012 px；等价类已吞并全部 26 个候选，名义约束无松弛可交换）",
            "baseline_gap": "相对 energy：−0.537(k6)/−0.679(k12) 最差口径；相对 task_plain/strict：k12 无可测差异（CI 含 0）",
        },
        "retired": ["组合搜索类选点改进（R67）", "能量种子+LCB 尾巴（R67）",
                    "区域级“好区/坏区”规则（仅 r13 两 k 同向，其余符号翻转）",
                    "以“扰动均值”为目标的稳健性优化（信息量在 MDD 以下）"],
        "open": ["q90 与名义均值的负相关（k12 = −0.51）是否为 102 人样本的偶发",
                 "−1 行（向头侧）比 +1 行贵近一倍，机制未解释",
                 "q90 最优布局必为 8 个散点，与“4–6 片最稳”冲突，缺 patches 约束下的代价曲线",
                 "ECR 在 k=16/24/32 是否仍为零收益（k12 已归零，先做 k=16 单点探测）",
                 "τ 敏感性未扫（只做了 τ=0.25）"],
    }

    if a.write:
        p = os.path.join(ROOT, "p_b", "DECISIONS.json")
        d = jload(p, {})
        d["r68"] = out
        json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        cv = jload(os.path.join(ROOT, "p_b", "CODE_VERSION.json"), {})
        cv["revision"] = "R68"
        cv["date"] = "2026-12-01"
        cv["status"] = "R68_RELIABILITY_ECR_AND_DESIGN_TOOL"
        json.dump(cv, open(os.path.join(ROOT, "p_b", "CODE_VERSION.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=1)
        print("written p_b/DECISIONS.json[r68], revision=R68")
    print(json.dumps(out["compute"], ensure_ascii=False))


if __name__ == "__main__":
    main()

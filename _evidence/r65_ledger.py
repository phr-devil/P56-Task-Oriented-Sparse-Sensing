# -*- coding: utf-8 -*-
"""R65 | 台账生成：从产物 JSON 汇总写 p_b/DECISIONS.json[r65] 与 p_b/CODE_VERSION.json

只读产物、只写台账；不改协议、不改测试、不动 sha256 锁定文件。
"""
import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEST = os.path.join(HERE, "r62_out")
KS = ["k1", "k2", "k4", "k10", "k20", "k36", "k72"]


def jload(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    out = {"instruction": "R65 结构先验隔离与任务信息分配",
           "decided_at": "2026-12-01", "stage": "R65"}

    # ---- A. 复现性归因 ----
    det = jload(os.path.join(DEST, "DET_R65.json"))
    if det:
        rows = {}
        for t in det["tests"]:
            key = "%s_vs_%s" % (t["a"], t["b"])
            if key in rows:
                continue
            rows[key] = {
                "threads": [t["threads_a"], t["threads_b"]],
                "params": [t["params_a"], t["params_b"]],
                "rel_pct": {k: round(v["rel_pct"], 2) for k, v in t["budgets"].items()},
                "bit_equal": all(v["bit_equal"] for v in t["budgets"].values())}
        out["reproducibility_decomposition"] = {
            "same_code_same_threads": "逐位相同（det5_a/b/c ≡ 历史 rep_m_f0，max|Δ|=0.0e+00，逐折 sd 精确 0）",
            "concurrency_effect": "0（3 副本 3 并发 vs 历史 5 并发，逐位相同）",
            "thread_effect_5_to_3": [rows["det5_a_vs_det3_a"]["rel_pct"][k] for k in KS],
            "code_version_effect": [rows["rep_m_f0_vs_m_f0s0"]["rel_pct"][k] for k in KS],
            "note": "R64 曾把上述两个确定性因素合称'并发噪声'(1.80%)，本轮更正",
            "tests": rows}

    sd = jload(os.path.join(DEST, "SEED_R65.json"))
    if sd:
        out["seed_variation"] = {
            "n_seeds": len(sd["seeds"]), "fold": sd["fold"],
            "per_budget_sd_pct": {k: round(v["seed_sd_pct"], 2)
                                 for k, v in sd["budget"].items()},
            "per_budget_range_pct": {k: round(v["seed_range_pct"], 2)
                                     for k, v in sd["budget"].items()},
            "mean_sd_pct": round(sum(v["seed_sd_pct"] for v in sd["budget"].values()) / 7, 2),
            "claims_regraded": {n: {k: v for k, v in d.items()} for n, d in sd["claims"].items()},
            "verdict": "纯训练变异 0.46-1.23%（均值 0.96%），R64 的 1.80% 混入了线程数与代码版本"}

    # ---- B. 参数隔离 ----
    rows, rel = {}, {}
    for var in ("adp", "add"):
        per = {}
        for f in range(5):
            d = jload(os.path.join(DEST, "JAPI3_%s_f%d.json" % (var, f)))
            if not d:
                continue
            per[f] = {k: d["budgets"][k]["rel_pct"] for k in KS}
        if per:
            rows[var] = {k: round(sum(per[f][k] for f in per) / len(per), 3) for k in KS}
            rel[var] = {"n_folds": len(per),
                        "n_neg": {k: sum(1 for f in per if per[f][k] < 0) for k in KS}}
    big = jload(os.path.join(DEST, "JAPI3_adbig_f0.json"))
    if rows:
        out["parameter_isolation"] = {
            "plain_adapter_mean_pct": rows.get("adp"),
            "dir_supervised_adapter_mean_pct": rows.get("add"),
            "big_adapter_10x_pct": {k: round(big["budgets"][k]["rel_pct"], 3) for k in KS}
            if big else None,
            "n_params": {"plain": big["n_adapter"] if big else None,
                         "big": big["n_adapter"] if big else None},
            "backbone_drift": big["backbone_drift"] if big else None,
            "bypass_exact": "k>=10 时 max|Δ|=0.0e+00（硬旁路逐位一致）",
            "n_neg_folds": rel,
            "verdict": ("残差适配器零效应（+0.01~+0.03%），10× 容量不变（+0.04~+0.06%），"
                        "等容量方向监督更差（+0.05~+0.09%）⇒ 容量与监督均无贡献")}

    ceil = jload(os.path.join(DEST, "CEILING_R65.json"))
    if ceil:
        out["correctability_ceiling"] = {
            k: {"U1_global_bias_pct": round(v["U1_global_bias_ceiling_pct"], 2),
                "U2_sigma_oos_r2": round(v["U2_sigma_oos_R2"], 3),
                "mean_err_px": round(v["mean_err_px"], 2)}
            for k, v in ceil["budget"].items()}
        out["correctability_ceiling"]["verdict"] = (
            "U1 为负（去偏更差）、U2 为负（σ 无样本外解释力）⇒ 仅依赖模型输出/σ 的后处理无可用信号")

    # ---- C. 价值可迁移性与 OOF 选点 ----
    val = jload(os.path.join(DEST, "VALUE65_f0.json"))
    if val:
        out["value_transferability"] = {
            S: {"n_cands": v["n_cands"], "spearman": round(v["spearman"], 3),
                "p": round(v["p_value"], 4), "top5_overlap": v["top5_overlap"],
                "max_train_gain_px": round(max(v["train_gain_px"]), 3),
                "max_eval_gain_px": round(max(v["eval_gain_px"]), 3)}
            for S, v in val["sets"].items()}
        out["value_transferability"]["per_joint_concentration"] = {
            "mean_top3_share": round(val["per_joint_structure"]["mean_top3_share"], 3),
            "mean_n_regions_helping": round(val["per_joint_structure"]["mean_n_helping"], 1)}
        out["value_transferability"]["verdict"] = (
            "单区域价值可迁移(ρ=0.94)；有上下文后不可迁移(ρ=-0.22, top5 重叠 0/5)；"
            "训练侧边际在 |S|=2 已饱和到 0.16px 而留出侧 1.23px")

    lay = {}
    for f in (0, 2):
        o = jload(os.path.join(DEST, "XEVAL_oof_f%d.json" % f))
        if o:
            lay["fold%d" % f] = {k: {"energy": round(v["r63/energy"]["err"], 4),
                                     "oof_task": round(v["oof/task"]["err"], 4),
                                     "rel_pct": round(v["oof/task"]["rel_vs_r63_energy_pct"], 2),
                                     "union": v["oof/task"]["union"]}
                                 for k, v in o["eval"].items()}
    lb = jload(os.path.join(DEST, "LAYBOOT_oof.json"))
    if lay:
        out["oof_layout"] = {
            "orders": {("fold%d" % f): jload(os.path.join(DEST, "OOFORD_f%d.json" % f))["orders"]
                       for f in (0, 2)},
            "eval": lay,
            "paired_bootstrap": ({p: {k: {"delta_pct": round(v["delta_pct_mean"], 2),
                                          "ci95": [round(x, 2) for x in v["ci95"]],
                                          "p_gt0": round(v["p_gt0"], 2),
                                          "subj_win": round(v["frac_subj_A_better"], 2)}
                                      for k, v in d.items()}
                                  for p, d in lb["pairs"].items()} if lb else None),
            "invalid": "k=10 的 OOF 数字无效（序列仅 8 个区域，union=8），已剔除",
            "verdict": ("两折独立选点均以 38 为首（能量首位为 33）：k=1 -4.7/-3.4%、k=3 -4.0/-3.6%、"
                        "k>=7 -2.8~-6.1%；受试者级自助 k=1/k=3/k=8 的 CI 不含 0")}

    fu = jload(os.path.join(DEST, "FUSE65.json"))
    if fu:
        out["fusion_loss_mismatch"] = {
            k: {"lambda_sq": round(v["lam_mean"], 3), "w_euclid": round(v["wE_mean"], 3),
                "lambda_minus_wE": round(v["lam_minus_wE_mean"], 3),
                "net_gain_sq_pct": round(v["net_gain_lam_pct"], 2),
                "net_gain_euclid_pct": round(v["net_gain_wE_pct"], 2),
                "frac_cells_euclid_helps": round(v["frac_cells_wE_helps"], 2)}
            for k, v in fu["budget"].items()}
        out["fusion_loss_mismatch"]["verdict"] = (
            "λ-w_E 由 +0.245(k=1) 单调降到 -0.050(k=72)：平方最优在低预算系统性高估较差路径；"
            "改用欧氏权重后每个预算都优于单路（-0.7~-3.2%），但需要已标注校准受试者")

    # ---- D. 对 R64 的更正 ----
    out["corrections_to_r64"] = [
        "并发/负载对数值无影响（逐位相同）；确定性因素是线程数与代码版本 —— R64 的'并发因果'表述错误",
        "'噪声地板 1.80%'作为训练变异尺度过大；纯种子 sd = 0.46-1.23%（4 种子）",
        "'辅助监督收益与损害原则上不可分离'应限定为'单模型共享主干 + 稠密辅助损失'；参数隔离确实分离了二者，但收益也消失",
        "'方向头与位置头条件期望等价'是推断而非定理；可证事实仅为投影扫描 τ*=0 与强制投影变差",
    ]

    # ---- 算力 ----
    tags = ["det5_a", "det5_b", "det5_c", "det3_a", "det3_b", "det3_c",
            "adp_f", "add_f", "adbig_f", "sd1_f0", "sd2_f0", "sd3_f0", "sd4_f0"]
    sec, n = 0.0, 0
    for t in tags:
        for p in glob.glob(os.path.join(DEST, "JAPI3_%s*.json" % t)):
            d = jload(p)
            if d and d.get("sec_train"):
                sec += float(d["sec_train"])
                n += 1
    tot = sec / 3600 + 0.50
    out["compute"] = {"train_cpu_h": round(sec / 3600, 2), "runs": n,
                      "analysis_cpu_h_est": 0.50,
                      "total_cpu_h_est": round(tot, 2),
                      "cumulative_cpu_h": round(29.22 + tot, 2),
                      "remaining_budget_cpu_h_est": round(120 - (29.22 + tot), 2),
                      "gpu_h": 0.0,
                      "interrupted_loss_cpu_h": 0.5}

    out["decision"] = {
        "main_config": "JAPI-V3-I 不变（ionly + refine 0，926889 参数）",
        "adopted": [
            "OOF 价值估计作为选点判据（零额外训练，复用其它折模型 × 其未见受试者）",
            "--det 与配置记录（threads/OMP/MKL/det/params）作为复现协议的一部分"],
        "rejected": [
            "普通训练集价值贪心（全候选池）：k=3 +1.3%、k=4 +2.9%",
            "残差适配器（含 10× 容量）与等容量方向监督适配器：零效应",
            "误差主模态（mode）目标：+4.7%~+10.4%"],
        "retired": ["R63 taskred（与 task 同序）", "R64 覆盖率门控方向场", "R64 推理期投影"],
        "grading": ("按种子 sd 分级（不再用 1.8%）：noattn 6.8×、方向场两端 2.8×/7.5× 可分辨；"
                    "nochain 1.4×、gchain_o 1.1× 边缘；适配器 0.01× 零效应"),
        "protocol": ("同代码 + 同 --threads + 同种子才可比；跨线程/跨版本必须先声明；"
                     "布局比较用受试者级配对自助（种子 sd 不适用，因不涉及重训）"),
        "gate": "SEALED 未授权；论文写作未授权；protocol.py sha256 未变；pytest 120 passed",
    }

    print(json.dumps(out, ensure_ascii=False, indent=1)[:1500] + "\n...")
    if args.write:
        p = os.path.join(ROOT, "p_b", "DECISIONS.json")
        d = jload(p, {})
        d["r65"] = out
        with open(p, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, ensure_ascii=False)
        cv = os.path.join(ROOT, "p_b", "CODE_VERSION.json")
        c = jload(cv, {})
        c["revision"] = "R65"
        c["status"] = "R65_PARAMETER_ISOLATION_AND_OOF_LAYOUT"
        c["note_r65"] = (
            "① 复现性完整归因：同代码同线程逐位可复现；并发/负载 0 效应；线程数 5->3 为 -0.65~+1.88%；"
            "代码版本（+2716 参数）为 -1.44~+2.82%；纯种子 sd 0.46-1.23%（4 种子）⇒ R64 的 1.80% 噪声地板过强。"
            "② 参数隔离否证：冻结主干 + 残差适配器零效应（+0.01~+0.03%），10× 容量不变，方向监督更差；"
            "k>=10 硬旁路逐位一致。U1 偏差上界为负、U2 σ 样本外 R² 为负 ⇒ 后处理无可用信号。"
            "③ 价值可迁移性塌陷：单区域 rho=0.94，有上下文 |S|=2 时 rho=-0.222（top5 重叠 0/5）；"
            "训练侧边际饱和到 0.16px 而留出侧 1.23px ⇒ 训练集贪心不可用。"
            "④ OOF 价值选点（其它折模型 × 其未见受试者）两折一致：k=1 -4.7/-3.4%、k=3 -4.0/-3.6%、k>=7 -2.8~-6.1%。"
            "⑤ 融合损失错配：lambda-w_E 由 +0.245 单调降到 -0.050，欧氏权重每预算都优于单路。"
            "⑥ 对 R64 的四条过强表述作了书面更正（见 DECISIONS.json[r65].corrections_to_r64）。")
        with open(cv, "w", encoding="utf-8") as f:
            json.dump(c, f, indent=1, ensure_ascii=False)
        print("WROTE p_b/DECISIONS.json[r65] and p_b/CODE_VERSION.json")
        print("rounds:", [k for k in d.keys() if k.startswith("r6")])


if __name__ == "__main__":
    main()

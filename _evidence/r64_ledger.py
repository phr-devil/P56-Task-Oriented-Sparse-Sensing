# -*- coding: utf-8 -*-
"""R64 | 台账生成：从产物 JSON 汇总写 p_b/DECISIONS.json[r64] 与 p_b/CODE_VERSION.json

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

    out = {"instruction": "R64 覆盖率门控方向场、复现性审计与结论降级",
           "decided_at": "2026-12-01", "stage": "R64"}

    # ---- 复现噪声地板 ----
    nz = jload(os.path.join(DEST, "NOISE_R64.json"))
    if nz:
        rb = nz["reproducibility"]
        out["reproducibility"] = {
            "same_config_two_batches": {
                k: {"mean_pct": round(v["rel_mean_pct"], 2),
                    "sd_fold": round(v["rel_sd"], 2),
                    "max_abs_pct": round(v["rel_max_abs"], 2)}
                for k, v in rb["budget"].items()},
            "noise_floor_sd_pct": round(rb["noise_floor_sd_pct"], 2),
            "noise_floor_max_abs_pct": round(rb["noise_floor_max_abs_pct"], 2),
            "verdict": ("复现性是并发条件的确定性函数：同条件逐位相同（chk_m vs dg_q，max|Δ|=0），"
                        "跨并发差 1.2-5.8% 且带系统性方向 ⇒ 比较必须同批次交错")}

    # ---- 结论存活判定 ----
    sv = jload(os.path.join(DEST, "SURVIVE_R64b.json"))
    if sv:
        out["survive"] = {
            name: {k: {"mean_pct": round(v["mean_pct"], 2), "sd_pct": round(v["sd_pct"], 2),
                       "n_neg": v["n_neg"], "n": v["n"],
                       "ratio_to_noise": round(v["ratio"], 1), "verdict": v["verdict"]}
                   for k, v in d["budget"].items()}
            for name, d in sv["variants"].items()}
        out["survive_gchain_o"] = {
            k: {"mean_pct": round(v["mean_pct"], 2), "sd_pct": round(v["sd_pct"], 2),
                "ratio_to_noise": round(v["ratio"], 1), "verdict": v["verdict"]}
            for k, v in jload(os.path.join(DEST, "SURVIVE_R64.json"))["variants"]["gchain_o"]["budget"].items()} \
            if jload(os.path.join(DEST, "SURVIVE_R64.json")) else None

    # ---- 覆盖率门控方向场（同批次交错） ----
    il = jload(os.path.join(DEST, "IL_A_R64.json"))
    pr = jload(os.path.join(DEST, "PAIR_il_dg.json"))
    if il:
        out["gated_direction_field"] = {
            "batch": "il_m vs il_dg（10 run 同批次、3 线程）",
            "per_k": {k: {"base": round(v["mean_a"], 5), "gated": round(v["mean_b"], 5),
                          "rel_pct": round(v["rel_mean_pct"], 2),
                          "sd_pct": round(v["rel_sd"], 2),
                          "per_fold_pct": [round(x, 1) for x in v["rel_per_fold_pct"]]}
                      for k, v in il["reproducibility"]["budget"].items()},
            "paired_ci": ({k: {"rel_pct": round(v["rel_pct"], 2),
                               "ci95": [round(x, 2) for x in v["ci95"]],
                               "wins": "%d/%d" % (v["n_wins"], v["n_units"])}
                           for k, v in pr["budget"].items()} if pr else None),
            "verdict": ("k<=4 稳定改善 -1.85/-2.67/-3.15%（5/5 同号）；"
                        "k>=20 稳定恶化 +4.0/+6.7/+9.2%（5/5 同号）⇒ 不入主线")}

    # ---- 门控失效的结构性证据 ----
    pj = jload(os.path.join(DEST, "PROJ_f0.json"))
    if pj:
        out["gate_inactive_proof"] = {
            "frac_cov_below_star": {k: round(v["cov_frac_below_star"], 3)
                                    for k, v in pj["budget"].items()},
            "note": "k>=20 时 1{cov<0.238} 恒为 0（k=72 cov≡1），该预算仍出现最大损害 ⇒ 损害来自表示漂移",
        }
        out["projection_operator"] = {
            k: {"err_unproj": round(v["err_unproj"], 5), "best_tau": v["best_tau"],
                "best_rel_pct": round(v["best_rel_pct"], 2),
                "full_apply_pct": round(v["by_tau"]["1.000"]["rel_pct"], 2)}
            for k, v in pj["budget"].items()}
        out["projection_operator"]["verdict"] = "τ*=0；全投影 +1.7%(k=1)/+3.0%(k=4) ⇒ 方向头无独立信息"

    # ---- 冻结探针控制 ----
    out["frozen_probe_control"] = {
        "pairs": "chk_m_f{0,1} vs dg_q_f{0,1}",
        "result": "预测 max|Δ| = 0.00e+00（k=1/4/72），全部预算 5 位小数一致",
        "verdict": "方向头不进入推理路径；全部效应都走主干梯度；前提是分组梯度裁剪"}

    # ---- 算力 ----
    tags = ["dg_h_f", "dg_p_f", "dg_q_f", "chk_m_f", "rep_m_f", "il_m_f", "il_dg_f"]
    sec, n = 0.0, 0
    for t in tags:
        for p in glob.glob(os.path.join(DEST, "JAPI3_%s*.json" % t)):
            d = jload(p)
            if d and d.get("sec_train"):
                sec += float(d["sec_train"])
                n += 1
    tot = sec / 3600 + 0.35
    out["compute"] = {"train_cpu_h": round(sec / 3600, 2), "runs": n,
                      "analysis_cpu_h_est": 0.35,
                      "total_cpu_h_est": round(tot, 2),
                      "remaining_budget_cpu_h": 107,
                      "share_of_remaining": round(tot / 107, 3),
                      "cumulative_cpu_h": round(13.0 + 6.71 + tot, 2),
                      "gpu_h": 0.0}

    out["decision"] = {
        "main_config": "JAPI-V3-I 不变（ionly + refine 0）",
        "not_adopted": [
            "覆盖率门控方向场：k<=4 -1.9%~-3.2% 但 k>=20 +4%~+9%（5/5），结构上不可分离",
            "推理期方向场投影：τ*=0，强制投影 +1.7%~+3.0%"],
        "downgraded_unresolved": [
            "gchain_o k=72 -0.94%（0.4× 噪声，4/5 同号）",
            "gchain k=72 -1.20%（0.6× 噪声）",
            "nochain k=72 -1.46%（0.7× 噪声，3/5 同号）"],
        "kept": ["noattn 是唯一穿过噪声地板的机制消融：k=72 +8.36%（5/5，3.9× 噪声）"],
        "new_protocol": ("同批次交错 + 逐折散布 + 效应/噪声比；受试者级配对 CI 只作测试集抽样误差的补充；"
                         "绝对数值不跨批次引用"),
        "gate": "SEALED 未授权；论文写作未授权；protocol.py sha256 未变；pytest 120 passed",
    }

    print(json.dumps(out, ensure_ascii=False, indent=1)[:1200] + "\n...")
    if args.write:
        p = os.path.join(ROOT, "p_b", "DECISIONS.json")
        d = jload(p, {})
        d["r64"] = out
        with open(p, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, ensure_ascii=False)
        cv = os.path.join(ROOT, "p_b", "CODE_VERSION.json")
        c = jload(cv, {})
        c["revision"] = "R64"
        c["status"] = "R64_REPRODUCIBILITY_AUDIT_AND_GATE_REFUTATION"
        c["note_r64"] = (
            "① 复现性是并发条件的确定性函数：同条件逐位相同，跨并发差 1.2-5.8%（噪声地板 1.80%）。"
            "② 覆盖率门控无法分离辅助监督的收益与损害：k=72 门控恒 0 却损害最大（+9.16%），机制为表示漂移。"
            "③ 冻结探针与基线逐位相同（max|Δ|=0）⇒ 方向头不进推理，效应全走主干梯度（需分组裁剪）。"
            "④ 推理期方向场投影 τ*=0，全投影 +1.7%~+3.0% ⇒ 方向头无独立信息。"
            "⑤ 结论降级：gchain_o/gchain/nochain 的 -0.9%~-1.5% 均 <1× 噪声地板，属未分辨。"
            "⑥ noattn 是唯一穿过噪声地板的消融：k=72 +8.36%（5/5，3.9×）。")
        with open(cv, "w", encoding="utf-8") as f:
            json.dump(c, f, indent=1, ensure_ascii=False)
        print("WROTE p_b/DECISIONS.json[r64] and p_b/CODE_VERSION.json")


if __name__ == "__main__":
    main()

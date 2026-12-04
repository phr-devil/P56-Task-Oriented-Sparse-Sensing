# -*- coding: utf-8 -*-
"""R62 | 台账生成：从产物 JSON 汇总，写入 p_b/DECISIONS.json.r62 与 p_b/CODE_VERSION.json

只读产物、只写台账字段，不改协议、不改测试、不动 sha256 锁定的文件。
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEST = os.path.join(HERE, "r62_out")
KS = [1, 2, 4, 10, 20, 36, 72]


def jload(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def budget_table(path):
    d = jload(path)
    if not d:
        return None
    return {k: round(v["err"], 5) for k, v in d.get("budgets", {}).items()}


def main():
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    out = {"instruction": "R62–R66 JAPI 原创算法深度研发与国际竞争攻坚",
           "decided_at": "2026-11-29", "stage": "R62"}

    # ---- 主结果 ----
    f5 = jload(os.path.join(DEST, "FOLD5_R62.json"))
    if f5:
        out["main_5fold_3seed"] = {
            k: {"mean": round(v["mean"], 5), "sd_fold": round(v["sd_fold"], 5),
                "vs_r61_ref_pct": round(v.get("vs_ref_pct", float("nan")), 2)
                if v.get("vs_ref_pct") is not None else None,
                "per_joint": {j: round(x, 5) for j, x in (v.get("per_joint") or {}).items()}}
            for k, v in f5["budget"].items()}

    # ---- 精修 A/B ----
    ra = budget_table(os.path.join(DEST, "JAPI3_ab_refi.json"))
    rb = budget_table(os.path.join(DEST, "JAPI3_ab_noref.json"))
    if ra and rb:
        out["refine_ablation"] = {
            "note": "6 轮时精修 −5.4%@k72，30 轮收敛后全面变差；欠训 A/B 方向可反转",
            "with_refine": ra, "no_refine": rb,
            "no_refine_rel_pct": {k: round((rb[k] / ra[k] - 1) * 100, 2) for k in ra if k in rb}}

    # ---- 竞争比较 ----
    for f in glob.glob(os.path.join(DEST, "CMP_f*.json")):
        d = jload(f)
        if not d:
            continue
        out.setdefault("sota_paired", {})[os.path.basename(f)] = {
            k: {"japi": round(v["err_japi"], 5), "best_baseline": v["best_baseline"],
                "best": round(v["err_best_baseline"], 5),
                "rel_pct": round(v["japi_vs_best_pct"], 2),
                "ci95": [round(x, 2) for x in v["japi_vs_best_boot"][1:]],
                "win": "%d/%d" % (v["n_subject_win"], v["n_subject"])}
            for k, v in d["budget"].items()}

    # ---- 理论 ----
    for tag in ("THEORY_V3.json", "THEORY_V2.json"):
        t = jload(os.path.join(DEST, tag))
        if not t:
            continue
        out["theory"] = {
            "source": tag,
            "T1_lambda": {k: {"meas": round(v["mean_lam_meas"], 3),
                              "bayes": round(v["mean_lam_bayes"], 3),
                              "bias": round(v["mean_lam_bias"], 3),
                              "mae_bayes": round(v["mae_bayes"], 3),
                              "mae_bias": round(v["mae_bias"], 3)}
                          for k, v in t.get("T1", {}).items()},
            "T3_global": t.get("T3_global"),
            "T3_note": "1/k 律在 1%-50% 为良好插值（残差 0.073-0.213），全读出端低估性能，"
                       "饱和式更差（0.272-0.644）=> 测不到可辨识性地板，不可外推",
            "T4": {k: {"err": round(v["err_j"], 2), "parent": round(v["err_parent"], 2),
                       "bone": round(v["err_bone"], 2),
                       "cos": round(v["cos_parent_bone"], 2)}
                   for k, v in t.get("T4", {}).items()}}
        break

    # ---- 布局集成 ----
    tt = jload(os.path.join(DEST, "TTA_ab_noref.json"))
    if tt:
        out["layout_ensemble"] = {
            k: {"center": round(v["err_center"], 5),
                "single_random": round(v["err_single_random"], 5),
                "L8": round(v["ens"]["L8"]["err"], 5) if "L8" in v["ens"] else None,
                "L8_vs_single_pct": round(v["ens"]["L8"]["vs_single_pct"], 2)
                if "L8" in v["ens"] else None}
            for k, v in tt["budget"].items()}

    # ---- BedPress ----
    bb = jload(os.path.join(DEST, "BEDBENCH.json"))
    if bb:
        out["cross_data_bedpress"] = {
            "metric": bb["metric"], "n_frames": bb["n"],
            "rbf_nested": bb["rbf"]["mean"], "linear_nested": bb["lin"]["mean"],
            "prior": bb["prior"]["mean"],
            "japi3d": (bb.get("japi3d") or {}).get("mean"),
            "paired": bb.get("paired"),
            "r60_ref_rbf": bb.get("r60_ref_rbf"),
            "verdict": "未突破 159.92 基准（打平、点估计略差）"}

    for tag in ("f5_13k", "loso311"):
        d = jload(os.path.join(DEST, "BED3D_%s.json" % tag))
        if d:
            out.setdefault("bed3d_runs", {})[tag] = d.get("summary")

    # ---- 覆盖率 ----
    cov = {"k10": [0.0564, 0.0651], "k20": [0.0459, 0.0595], "k36": [0.0461, 0.0519]}
    out["coverage_marginal"] = {
        "note": "覆盖关节误差在 k>=20 饱和，未覆盖仍在降，差距 23%->10% => 直接覆盖边际价值递减",
        "covered_vs_uncovered": cov}

    # ---- 折外后验收缩（主模型 vs nolam）----
    for nm, fn in (("main", "POSTSHRINK.json"), ("nolam", "POSTSHRINK_NOLAM.json")):
        ps = jload(os.path.join(DEST, fn))
        if not ps:
            continue
        out.setdefault("postshrink", {})[nm] = {
            "pattern": ps["pattern"], "n_fold": len(ps["folds"]),
            "budget": {k: {"raw": round(v["err_raw"], 5), "shrunk": round(v["err_shrink"], 5),
                           "delta_pct": round(v["delta_pct"], 2),
                           "lambda_mean": round(v["lambda_mean"], 3)}
                       for k, v in ps["budget"].items()}}
    if "postshrink" in out:
        out["postshrink"]["verdict"] = (
            "主模型 k=1 -1.87%（5/5 折）；nolam 上 +0.04%（三折）⇒ 收益来自修复训练期过度收缩，"
            "不是普适最优 λ*。nolam 三折 k=1 均值 +1.40%，fold2 塌回先验（k=72 +95.6%）⇒ 收缩是训练稳定器")

    # ---- σ 外层 OOF 标定 ----
    cb = jload(os.path.join(DEST, "CALIB_f0.json"))
    if cb:
        out["sigma_calib"] = {
            "fold": cb.get("fold"), "inner": cb.get("inner_tags"),
            "budget": {k: {"a": v["a"], "cov_raw95": round(v["cov_raw"][2], 3),
                           "cov_cal95": round(v["cov_cal"][2], 3),
                           "cov_cal80": round(v["cov_cal"][1], 3),
                           "cov_cal50": round(v["cov_cal"][0], 3),
                           "nll_raw": round(v["nll_raw"], 2), "nll_cal": round(v["nll_cal"], 2),
                           "auc": round(v["auc"], 3)}
                       for k, v in cb["budget"].items()},
            "verdict": "σ 系统性低估 2.0-2.4 倍；单参数 a 把 cov95 从 0.60-0.71 修到 0.95-0.96，"
                       "样本外（外层测试集）cov95 0.944-0.958，风险 AUC 0.77-0.84"}

    # ---- 推理期算子栈 ----
    st = jload(os.path.join(DEST, "STACK.json"))
    if st:
        out["inference_stack"] = {
            k: {"err_raw": round(v["err_raw"], 5), "err_shrunk": round(v["err_shrunk"], 5),
                "shrunk_pct": round(v["shrunk_pct"], 2),
                "cov95_cal": v["cov_raw_cal"][2], "cov95_shrunk_cal": v["cov_shrunk_cal"][2],
                "a_oof": v["a_oof"], "a_star": round(v["a_star_for_shrunk"], 3)}
            for k, v in st["budget"].items()}
        out["inference_stack"]["verdict"] = (
            "收缩 + 标定可叠加；cov95 0.953->0.962；a* 与 OOF a 偏差 <=7% ⇒ 无需为重标定付出成本")

    # ---- gchain ----
    gc = jload(os.path.join(DEST, "FOLD5_GCHAIN.json"))
    ms = jload(os.path.join(DEST, "FOLD5_R62_s0.json"))
    if gc and ms:
        out["gchain"] = {}
        for k in gc["budget"]:
            a_, b_ = gc["budget"][k], ms["budget"][k]
            pf = [x / y - 1 for x, y in zip(a_["per_fold"], b_["per_fold"])]
            out["gchain"][k] = {"gchain": round(a_["mean"], 5), "main": round(b_["mean"], 5),
                                "rel_pct": round((a_["mean"] / b_["mean"] - 1) * 100, 2),
                                "win_fold": int(sum(1 for v in pf if v < 0)), "n_fold": len(pf)}
        out["gchain"]["verdict"] = ("sc=1-budget 的链条强度衰减：k>=20 -1.2%~-1.4%（k=20 为 5/5），"
                                    "k<=4 失效（+0.15%~+0.25%）⇒ 结构正则，非新信息通道")

    # ---- 传感器布局 ----
    l2 = jload(os.path.join(DEST, "LAYOUT2_m_f0s0.json"))
    l1 = jload(os.path.join(DEST, "LAYOUT_m_f0s0.json"))
    if l2:
        out["sensor_layout"] = {
            "fold": l2["fold"], "n_subject": l2["n_subject"],
            "caliber_note": "历史 center 布局 = argsort(-meanE)[:k]，即训练集平均能量排序，不是几何居中",
            "greedy_order": [int(x) for x in l2["greedy_order"]],
            "greedy_order_rc": [[int(x) // 6, int(x) % 6] for x in l2["greedy_order"]],
            "budget": {k: {"center": round(v["center"], 5), "greedy": round(v["greedy"], 5),
                           "rel_pct": round(v["rel_pct"], 2),
                           "ci95": [round(x, 2) for x in v["ci95"]],
                           "win_subject": "%d/%d" % (v["win_subject"], v["n_subject"])}
                       for k, v in l2["budget"].items()},
            "verdict": "模型在环布局在 k=3/4/10 显著优于能量布局（-2.6%~-3.0%，CI 不含 0）；"
                       "单区域灵敏度在测试集上极差仅 10%，训练集 41% 为过拟合假象"}
    if l1:
        out.setdefault("sensor_layout", {})["sens_range"] = {
            "train_min": round(min(l1["sens_train_tot"]), 5), "train_max": round(max(l1["sens_train_tot"]), 5),
            "test_min": round(min(l1["sens_test_tot"]), 5), "test_max": round(max(l1["sens_test_tot"]), 5),
            "prior": round(l1["e0"], 5)}

    # ---- 算力 ----
    # 以每个 run 自身的 sec_train 为准（同一 run 在 SWEEP_*.json 里也有 sec，会重复计）
    sec, nrun, seen = 0.0, 0, set()
    for f in glob.glob(os.path.join(DEST, "JAPI*.json")):
        d = jload(f)
        if isinstance(d, dict) and d.get("sec_train") and d.get("tag") not in seen:
            seen.add(d.get("tag"))
            sec += float(d["sec_train"])
            nrun += 1
    for f in glob.glob(os.path.join(DEST, "SWEEP_*.json")):
        for r in jload(f, []) or []:
            if r.get("status") == "ok" and r.get("tag") not in seen:
                seen.add(r.get("tag"))
                sec += float(r.get("sec") or 0)
                nrun += 1
    out["compute"] = {
        "train_cpu_h": round(sec / 3600.0, 2), "n_train_runs_counted": nrun,
        "bed3d_and_analysis_cpu_h_est": 1.5,
        "total_cpu_h_est": round(sec / 3600.0 + 1.5, 2),
        "gpu_h": 0.0,
        "budget_authorized_cpu_h": 120,
        "share_of_budget": round((sec / 3600.0 + 1.5) / 120, 3),
        "note": "全部 CPU；未触碰外部 Agent 进程；BedPress 与 6 个分析脚本未逐条计时，按 1.5 CPU·h 估算"}

    out["decision"] = {
        "main_config": "JAPI-V3-I = ionly + refine 0（与 R61 架构等价，不宣称算法升级）",
        "refine": "降级为低预算加速器（仅 k<=2 有效），收敛后 -2.4%@k72",
        "refuted": ["闭式收缩进训练路径（自锁 λ->0.06）",
                    "先验中心斑块直接观测路径（+19%）",
                    "骨向量角度参数化（0.0857 vs 0.0621）",
                    "后验 z 采样平均（+0.12%，无增益）"],
        "downgraded": ["1/k 律：仅插值，不可外推下限",
                       "含偏置收缩 λ*=s²/(s²+σ²+b²)：b² 项贡献 <=0.002，未获支持",
                       "后验收缩的解释：收益来自修复训练期过度收缩，非普适 λ*（nolam 上 +0.04%）"],
        "gains": ["推理期折外后验收缩：k=1 -1.87%（5/5 折）、k=2 -1.34%",
                  "σ 单参数外层 OOF 标定：cov95 0.60-0.71 -> 0.95-0.96，样本外成立，AUC 0.77-0.84",
                  "推理期算子栈（收缩 + 标定）：cov95 0.953-0.965，无需重标定",
                  "gchain（链条强度随预算衰减）：k>=20 -1.2%~-1.4%，k=20 为 5/5",
                  "模型在环传感器布局：k=3/4/10 -2.6%~-3.0%（配对自助 CI 不含 0）",
                  "布局集成（同预算多布局平均）：-7.5%~-13%；k>=20 追平 center",
                  "布局选择本身为主导效应：同预算随机 vs center 差 15%"],
        "caliber_correction": "历史 center 布局 = argsort(-meanE)[:k]（能量排序），非几何居中",
        "cross_data": "BedPress 三维未突破 RBF 159.92（+1.05%，不显著）",
        "gate": "SEALED 未授权；正式论文写作未授权"}

    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.write:
        p = os.path.join(ROOT, "p_b", "DECISIONS.json")
        d = jload(p, {})
        d["r62"] = out
        with open(p, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, ensure_ascii=False)
        cv = os.path.join(ROOT, "p_b", "CODE_VERSION.json")
        c = jload(cv, {})
        c["revision"] = "R62"
        c["status"] = "R62_EXECUTED_JAPI_PROBABILISTIC_GAINS_ONLY"
        c["note_r62"] = ("① 精修 A/B 在 30 轮收敛后反转（6 轮 -5.4%@k72 -> 30 轮 +2.4%），"
                         "撤回欠训结论。② 直接观测（先验中心斑块+门控）否证 +19%。"
                         "③ BedPress 口径校准：R60 的 159.92 为 23 关节口径，"
                         "同口径复现 159.92±11.79；JAPI3D 161.10（+1.05%，CI[-2.18,4.94]，打平）。"
                         "④ 1/k 律降级为插值；含偏置收缩 b² 项未获支持。"
                         "⑤ 三项成立：折外后验收缩（k=1 -1.87%，5/5）、σ 外层 OOF 标定"
                         "（cov95 0.60-0.71->0.95-0.96，样本外成立）、gchain（k>=20 -1.2%，k=20 5/5）。"
                         "⑥ nolam 判定实验：后验收缩在 nolam 上 +0.04%，nolam 三折 k=1 均值 +1.40%、"
                         "fold2 塌回先验 => 收缩是训练稳定器，后验收缩的解释收窄为'修复过度收缩'。"
                         "⑦ 传感器布局：历史 center 实为能量排序；模型在环 greedy 在 k=3/4/10 "
                         "显著 -2.6%~-3.0%。⑧ 表示层无任何超过 R61 的增益（-0.2%~-0.9% 随 k 收窄）。")
        with open(cv, "w", encoding="utf-8") as f:
            json.dump(c, f, indent=1, ensure_ascii=False)
        print("WROTE p_b/DECISIONS.json[r62] and p_b/CODE_VERSION.json")


if __name__ == "__main__":
    main()

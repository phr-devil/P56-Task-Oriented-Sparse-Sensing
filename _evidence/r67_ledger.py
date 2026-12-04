# -*- coding: utf-8 -*-
"""R67 | 台账生成：溯源/理论/算法/设计/可靠性 → p_b/DECISIONS.json[r67]

只读产物、只写台账；不动协议与 sha256 锁定文件。
"""
import argparse
import glob
import json
import os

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
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    out = {"instruction": "R67 任务信息价值泛化理论与传感器逆向设计",
           "decided_at": "2026-12-01", "stage": "R67"}

    # ---- A. 溯源与正式口径 ----
    pr = jload(os.path.join(DEST, "PROV67.json"))
    if pr:
        out["provenance"] = {
            "eval_model_overlap_with_te": {k: v["eval_model_overlap_with_te"]
                                           for k, v in pr["provenance"].items()},
            "strict_max_overlap": {k: v["strict_max_overlap"]
                                   for k, v in pr["provenance"].items()},
            "leak_overlap": {k: v["leak_models"][0]["overlap_te_F"]
                             for k, v in pr["provenance"].items()},
            "leak_frac_of_train": {k: round(v["leak_models"][0]["frac_of_train"], 3)
                                   for k, v in pr["provenance"].items()},
            "policy": "official 只允许 P2-clean 估计器；leak 类降级为 diagnostic",
            "official_artifacts": [m["pattern"] for m in pr["manifest"]
                                   if m["status"] == "official"],
            "diagnostic_artifacts": [m["pattern"] for m in pr["manifest"]
                                     if m["status"] == "diagnostic"],
        }

    off = jload(os.path.join(DEST, "OFFICIAL67.json"))
    if off:
        ks = off["ks_short"]
        pick = {}
        for k in ks:
            a_ = off["agg"].get("k%d" % k, {})
            pick["k%d" % k] = {n: round(v["rel_pct_mean"], 2)
                               for n, v in a_.items()
                               if isinstance(v, dict) and "rel_pct_mean" in v}
        subj = {}
        for k in ks:
            a_ = off["agg"].get("k%d" % k, {})
            subj["k%d" % k] = {n: [round(v["subj_delta_px"], 2)] + [round(x, 2) for x in v["ci95"]]
                               for n, v in a_.items()
                               if isinstance(v, dict) and "subj_delta_px" in v}
        out["official_table"] = {
            "rel_pct_vs_energy": pick, "subj_delta_px_vs_energy": subj,
            "energy_abs_px": {k: round(off["agg"]["k%d" % k]["_energy"]["err_px_mean"], 2)
                              for k in ks if "k%d" % k in off["agg"]}}

    # ---- B. 理论 ----
    th = jload(os.path.join(DEST, "THEORY67.json"))
    if th:
        ctx = th.get("contexts", {})
        out["theory"] = {
            "identity": "V_gen(S,r)=V_tr(S,r)+δ(S,r), δ=b(S)-b(S∪r)",
            "contexts": {k: {"rho": round(v["rho_spearman"], 3),
                             "slope": round(v["slope_vtr_on_vgen"], 3),
                             "sign_agree": round(v["sign_agree"], 3),
                             "regret_px": round(v["regret_px"], 2),
                             "rho_pred_additive": round(v["rho_pred_additive"], 3)}
                         for k, v in ctx.items()},
            "H1_additive_bias": "rejected（实测 ρ 远高于加性预测 0.48-0.62 vs 0.90-0.96）",
            "H2_sign_flip_iff_slope_neg": "supported（5/5 一致）",
            "H3_submodularity": th.get("submodularity", {}).get("f0"),
            "H4_regret_bound": th.get("regret_bound", {}),
            "H5_gap_law": th.get("gap_law", {}),
        }

    # ---- C. 算法 ----
    sel = {}
    for F in range(5):
        b = jload(os.path.join(DEST, "ORD67_f%d.json" % F))
        if not b:
            continue
        sel["f%d" % F] = {"orders": {k: v[:20] for k, v in b["orders"].items()},
                          "diag": {k: [{kk: d[kk] for kk in ("step", "r", "margin", "gap")}
                                       for d in v] for k, v in b.get("diag", {}).items()}}
    if sel:
        out["algorithm"] = {"per_fold": sel,
                            "note": "plain=β0、lcb=β1（方差惩罚）；k>12 候选限能量前 32"}
    st = jload(os.path.join(DEST, "STABM67.json"))
    if st:
        out["marginal_stability"] = st.get("per_fold", {})

    # ---- D. 设计 ----
    dz = jload(os.path.join(DEST, "DESIGN67.json"))
    if dz:
        out["design"] = {"kstar": {k: {n: (v.get("kstar_median"),
                                           round(v.get("saving_vs_energy_pct") or 0, 1))
                                      for n, v in e.items()}
                                   for k, e in dz.get("kstar", {}).items()},
                         "layout": {f: v.get("regions") for f, v in
                                    dz.get("layout", {}).get("per_fold", {}).items()}}

    # ---- E. 可靠性 ----
    ms = jload(os.path.join(DEST, "MEAS67.json"))
    if ms:
        agg = {}
        for F, d in ms["per_fold"].items():
            for k, kk in d["k"].items():
                for nm, e in kk.items():
                    key = "%s|%s" % (k, nm)
                    t = agg.setdefault(key, {"noise": {}, "drop": [], "shift": {}})
                    for s, v in e["noise"].items():
                        t["noise"].setdefault(s, []).append(v["rel_pct"])
                    t["drop"].append(max(v["unknown_pct"] for v in e["dropout"].values()))
                    for s, v in e["shift"].items():
                        t["shift"].setdefault(s, []).append(v["rel_pct"])
        out["reliability"] = {k: {"noise_pct": {s: round(sum(v) / len(v), 1)
                                                for s, v in t["noise"].items()},
                                  "dropout_worst_pct": round(sum(t["drop"]) / len(t["drop"]), 1),
                                  "shift_pct": {s: round(sum(v) / len(v), 1)
                                                for s, v in t["shift"].items()}}
                              for k, t in agg.items()}

    # ---- 算力 ----
    def sec_of(pattern):
        tot = 0.0
        for f in glob.glob(os.path.join(DEST, pattern)):
            b = jload(f, {})
            tot += float(b.get("sec_train", 0) or 0)
        return tot / 3600.0

    run_h = sec_of("JAPI3_sn_*.json") + sec_of("JAPI3_ep6_*.json")
    # 分析耗时：优先用实测台账 _timing67.json（每项 script -> cpu_h），否则用粗估
    tim = jload(os.path.join(HERE, "_timing67.json"), {})
    comp = tim.get("components", {})
    meas_h = round(sum(float(v) for v in comp.values()), 2) if comp else 6.6
    out["compute"] = {"note": ("R67 未训练新模型；训练侧沿用 R66 工件。"
                              "分析耗时为实测（_timing67.json：wall × 实测并发核心数）。"),
                      "nested_reuse_h": round(run_h, 2),
                      "analysis_cpu_h_est": meas_h,
                      "analysis_components_h": {k: round(float(v), 2) for k, v in comp.items()},
                      "analysis_timing_source": ("measured" if comp else "estimate")}
    prev = float(tim.get("cumulative_before_h", 47.0))
    out["compute"]["round_total_cpu_h"] = round(meas_h, 2)
    out["compute"]["cumulative_cpu_h"] = round(prev + meas_h, 2)
    out["compute"]["budget_cpu_h"] = 120
    out["compute"]["remaining_cpu_h"] = round(120 - (prev + meas_h), 2)

    out["decision"] = {
        "adopted": [
            "P1/P2 两级 OOF 审计固化为出数前置检查（r67_prov.py）",
            "正式数字只用 strict 工件；leak 工件降级为诊断",
            "V_tr≈β(S)V_gen：|S|=0 可用训练侧价值（β=1.43±0.04，ρ=0.94），|S|≥2 必须用无泄漏 OOF",
            "k*(ε) + 可靠性口径 + 布局贴片 作为传感器逆向设计的交付接口",
            "单一口径出表：r67_final.py 为唯一权威数字源（XEVAL66+XEVAL67 合并、重叠断言、一个自助实现）",
            "可辨识性协议：像素下限 0.25 px + 决策裕度 z=gap/se + 替换测试（r67_ident.py）三条并行",
            "选点帧数 600 帧即饱和（与 1200 帧序列首选 5/5 相同、top12 重合 9.8/12）",
        ],
        "rejected": [
            "加性独立偏差模型（H1）：实测 ρ 远高于其预测",
            "剩余间隙比法则在 |S|≥2 的适用性（H5 被证伪）",
            "贪心的有限样本保证（H4 界在全部 k≥3 空洞）",
            "静态 minimax 目标（全程 −0.6~−1.2 px）",
            "GenSelect 的 LCB 打分（P1 否证：k=5 −0.13、k=6 −0.03、k=12 +0.53，均不优于 plain）",
            "能量种子+LCB 尾巴（P2 否证：q90 16.78 > 16.72，均值 14.31 > 14.26）",
            "把 k=5/6 的 ±0.1 px 当作待修的算法缺陷（替换测试证明该处不可辨识）",
        ],
        "retired": ["残差适配器（R65）", "普通方向场（R64）", "低收益网络结构搜索",
                    "组合搜索类选点改进（在 0.25 px 分辨率下无可争夺空间）"],
        "open": ["k≥8 的 4.5% 收益是否可换更紧的 ε（当前 q90 在 ε≤13 不可达）",
                 "1/k 律渐近地板不可辨识（R66）",
                 "14 通道标签非一致运动链（数据质量）"],
    }

    if a.write:
        p = os.path.join(ROOT, "p_b", "DECISIONS.json")
        blob = jload(p, {}) or {}
        blob["r67"] = out
        json.dump(blob, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        cv = os.path.join(ROOT, "p_b", "CODE_VERSION.json")
        c = jload(cv, {}) or {}
        c["revision"] = "R67"
        json.dump(c, open(cv, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("written p_b/DECISIONS.json[r67], CODE_VERSION=R67")
    print(json.dumps({k: (list(v)[:4] if isinstance(v, dict) else v) for k, v in out.items()},
                     ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()

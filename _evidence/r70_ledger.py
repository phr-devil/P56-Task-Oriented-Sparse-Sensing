# -*- coding: utf-8 -*-
"""R70 | 台账生成：泄漏核查 / MDD 修正 / 两轴分解 / 条件代理 / 密度控制 → p_b/DECISIONS.json[r70]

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

CPU_S_PER_EVAL_2000 = 2.93
CUM_BEFORE = 75.65   # R62..R69 累计（r69_ledger 写入值）


def jload(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def count_evals():
    n = 0
    for pat in ("D70_f*.npz", "T70_f*.npz"):
        for p in glob.glob(os.path.join(DEST, pat)):
            z = np.load(p, allow_pickle=True)
            n += len([k for k in z.files if "|" in k])
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    out = {"instruction": "R70 布局上下文与扰动交互感知算法",
           "decided_at": "2026-12-02", "stage": "R70",
           "prereg": "无（本轮判定表 Q1–Q12 成文于分析期，报告 §6 已显式声明非预注册）"}

    au = jload(os.path.join(DEST, "AUDIT70.json"))
    if au:
        out["leak_audit"] = {
            "subject_channel": {k: v for k, v in au.get("subject_overlap", {}).items()},
            "layout_overlap_frac": {k: round(v["frac_mean"], 3)
                                    for k, v in au.get("overlap", {}).items()},
            "verdict": "两条通道都真实存在：te_F 100% 落在 design_G；k4 有 39% 候选布局跨折重复。"
                       "关掉后（P1/P2）选择变化 0.014–0.090 px，且 P1≡P2 ⇒ 对决策无实质影响，"
                       "但『未见布局』这一表述在 k4 不成立（§1.2）",
        }

    st = jload(os.path.join(DEST, "STRICT70.json"))
    if st:
        out["mdd_correction"] = {
            "repro_nonindependence": {
                k: {"V_obs": round(float(np.mean([r["V_obs"] for r in v.values()])), 3),
                    "V_samp": round(float(np.mean([r["V_samp"] for r in v.values()])), 3),
                    "V_bias": round(float(np.mean([r["V_bias"] for r in v.values()])), 3),
                    "bias_share": round(float(np.mean([r["share_bias"] for r in v.values()])), 2)}
                for k, v in st.get("noise", {}).items()},
            "se_inflation": {k: round(float(np.mean([r["inflation"] for r in v.values()])), 2)
                             for k, v in st.get("noise", {}).items()},
            "verdict": "4 个内层模型共享 3/4 训练数据 ⇒ 32–45% 的复现方差是共同偏置，"
                       "se 需放大 1.45–1.59×；修正后 se/spread = 0.65–0.95（R69 报 0.48–0.67）",
        }

    sg = jload(os.path.join(DEST, "SIG70.json"))
    if sg:
        keep = ["k4|plainrob", "k4|ecrw", "k4|proxyL", "k4|base/energy",
                "k8|plainrob", "k12|proxyL", "k16|plainrob"]
        out["significance"] = {
            "seen": {k: {"mu": round(v["mu"], 3), "se_pool": round(v["se_pool"], 3),
                         "se_re": round(v["se_re"], 3), "mdd_pool": round(v["mdd_pool"], 3),
                         "mdd_re": round(v["mdd_re"], 3),
                         "pass_pool": v["pass_pool"], "pass_re": v["pass_re"]}
                     for k, v in sg.get("seen", {}).items() if k in keep},
            "unseen": {k: {"mu": round(v["mu"], 3), "mdd_re": round(v["mdd_re"], 3),
                           "pass_re": v["pass_re"]}
                       for k, v in sg.get("unseen", {}).items()
                       if k in ("k4|plainrob", "k4|proxyL", "k12|proxyL")},
            "verdict": "折作随机效应后，全表只有 plainrob@k4 与 base/energy@k4 通过；"
                       "R69 的『唯一过 MDD 的负面结论』（proxyL@k12 +0.218，MDD 0.187）"
                       "在 MDD_re=0.477 下不再通过",
        }

    ca = jload(os.path.join(DEST, "CTXANA70.json"))
    al = jload(os.path.join(DEST, "ALG70.json"))
    if ca:
        out["two_axis"] = {
            "order_curve": {k: round(v, 3) for k, v in ca.get("curve", {}).items()},
            "additivity": {k: {"sum_over_whole": round(v["ratio"], 2),
                               "rho": round(v["rho"], 3), "n": v["n"]}
                           for k, v in ca.items() if k.startswith("add_")},
            "higher_order": {k: {"mean": round(v["mean"], 2), "frac_neg": round(v["frac_neg"], 2)}
                             for k, v in ca.items() if k.startswith("resid_")},
            "protocol_validity": {k: {"rho": round(v["rho"], 3), "n": v["n"]}
                                  for k, v in ca.items() if k.startswith("proto_")},
            "verdict": "Δ(f) 单调凹饱和；次可加性在 92–97% 的 (布局,方向) 成立，Σ 高估 2.4–4.1×；"
                       "共模与差模两轴排序 ρ=0.09–0.13（k12, n=24），近乎独立",
        }
    if al:
        out["algorithm"] = {
            "k4": {m: {"common": round(v["common"], 3),
                       "diff": round(v["diff"], 3),
                       "unseen": (round(v["unseen"], 3) if v["unseen"] is not None else None),
                       "nominal": round(v["nom_px"], 3)}
                   for m, v in al.get("method", {}).items()},
            "cost_per_candidate": al.get("cost"),
            "verdict": "9 个选择器里 8 个在两轴上反号；plainrob 共模 −0.408（过 MDD）但差模 +0.632；"
                       "diffrob 以 3 次前向/候选在差模轴反号（−0.276，CI 不含 0，未过 MDD_re 0.662），"
                       "名义代价 −0.019",
        }

    md = jload(os.path.join(DEST, "MODEL70.json"))
    if md:
        out["conditional_proxy"] = {
            "target_swap_rho": {"isolated_target": round(md.get("stageB_old", {}).get("rho", 0), 3),
                                "conditional_target": round(md.get("stageB_reg_x(原特征)", {}).get("rho", 0), 3)},
            "aggregation_by_m": {str(k): {"n": v["n"]} for k, v in md.get("by_order", {}).items()},
            "whole_endpoint": {"rho": round(md.get("stageA_whole", {}).get("rho", 0), 3),
                               "ratio": round(md.get("stageA_whole", {}).get("ratio", 0), 2),
                               "slope": round(md.get("stageA_whole", {}).get("slope", 0), 3),
                               "n": md.get("stageA_whole", {}).get("n")},
            "verdict": "换目标把 ρ 从 0.23 抬到 0.55（2.4×）但 R² 仅 0.28；"
                       "一阶聚合在 m=2/3 上 ρ=0.95/0.90，在整布局上 ρ=−0.055 ⇒ 共模不可由差模导出",
        }

    ne = count_evals()
    anal = ne * CPU_S_PER_EVAL_2000 / 3600.0
    out["compute"] = {
        "note": "R70 零训练；前向次数来自 D70/T70 缓存条目数（含 -pt/-dn/-rg 各套），"
                "按 2000 帧标定外推，属上限估计",
        "n_forward_evals": ne,
        "round_cpu_h_est": round(anal, 2),
        "cumulative_cpu_h": round(CUM_BEFORE + anal, 2),
        "budget_cpu_h": 120,
        "remaining_cpu_h": round(120 - CUM_BEFORE - anal, 2),
        "concurrency": "峰值 3 个进程 × 4–5 线程 = 14 线程，符合 HANDOFF §6",
    }

    out["decision"] = {
        "adopted": [
            "风险必须按轴声明：共模（整布局位移）与差模（部分位移）是两条近乎独立的轴",
            "差模风险的测量必须走逐区敏感度（2k 次前向）或 ≥8 次随机抽样；单个随机条件不可用",
            "k=4 默认选择器改为 diffrob（成本 3、名义代价 −0.019、两轴不劣）",
            "MDD 一律按折为随机效应报告（se_re），并与池化口径并列",
        ],
        "rejected": [
            "『ECR / 鲁棒重排』整条路线——优化的是与物理失效相反的轴，收益 0.41 px、代价 0.63 px",
            "『逐区代理求和 → 选布局』——整布局 ρ=−0.055，比常数预测还差",
            "『空间冗余（邻居数）解释单区敏感性』——corr +0.128，方向相反",
            "『覆盖密度解释 R69 的 k 依赖』——固定密度后位置跨度仍 9.82 pp 且非单调",
            "『proxyL@k12 是显著的负面结论』——MDD_re 0.477 > |0.218|",
        ],
        "retired": [
            "『未见布局上的泛化』这一表述（k4 有 39% 候选被拟合过）",
            "用单个随机部分偏移评价布局鲁棒性的做法",
        ],
        "open": [
            "共模损伤的曲率来源（overlap 只解释 ρ²≈0.27）",
            "差模风险需要多少次随机抽样才能稳定估计 E_S[Δ]",
            "k>4 的差模风险（m=8/16 落在低信噪比区）",
            "shift_set 静默丢弃越界区域（协议层修改，需授权）",
        ],
    }

    if a.write:
        p = os.path.join(ROOT, "p_b", "DECISIONS.json")
        d = jload(p, {})
        d["r70"] = out
        json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        cv = jload(os.path.join(ROOT, "p_b", "CODE_VERSION.json"), {})
        cv["revision"] = "R70"
        cv["date"] = "2026-12-02"
        cv["status"] = "R70_TWO_AXIS_ROBUSTNESS"
        json.dump(cv, open(os.path.join(ROOT, "p_b", "CODE_VERSION.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=1)
        print("written p_b/DECISIONS.json[r70], revision=R70")
    print(json.dumps(out["compute"], ensure_ascii=False))


if __name__ == "__main__":
    main()

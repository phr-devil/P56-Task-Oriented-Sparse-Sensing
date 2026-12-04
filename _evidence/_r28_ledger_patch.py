# -*- coding: utf-8 -*-
"""R28 台账写入（幂等）。更新 CODE_VERSION.json 与 DECISIONS.json 的 *_r28 块。"""
from __future__ import annotations

import glob
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.join(HERE, "..", "p_b")


def jdump(path, obj):
    txt = json.dumps(obj, ensure_ascii=False, indent=1)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt + "\n")
    back = json.load(open(path, encoding="utf-8"))
    assert json.dumps(back, ensure_ascii=False, indent=1) == txt, "round-trip mismatch"


def rt(pattern):
    tot = 0.0
    n = 0
    for fn in glob.glob(os.path.join(HERE, pattern)):
        try:
            d = json.load(open(fn, encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, dict) and "runtime_s" in d:
            tot += float(d["runtime_s"]); n += 1
    return tot, n


def main():
    parts = {}
    for name, pat in (("ects_grid", "R28E_*.json"), ("struct", "R28S_STRUCT_*.json"),
                      ("dp", "R28D_DP_*.json"), ("replay", "R28R_REPLAY_*.json"),
                      ("joint", "R28J_JOINT_*.json"), ("taf", "R28P_TAF_SCALE.json"),
                      ("base", "R28_BASE_PERFOLD.json")):
        s, n = rt(pat)
        if n:
            parts[name] = {"files": n, "s": round(s, 1)}
    total = round(sum(v["s"] for v in parts.values()), 1)

    cv_path = os.path.join(PB, "CODE_VERSION.json")
    cv = json.load(open(cv_path, encoding="utf-8"))
    cv["revision"] = "R28"
    cv["status"] = "EXECUTED_ECTS_AND_BUDGET_TIGHT_FRONTIER"
    cv["note_previous_revision_summary"] = cv.get("note", "")
    cv["note"] = (
        "R28 完成 ECTS（误差协同）+ 预算紧致联合优化。三条结构性修正："
        "(1) 预算利用率——R26/R27 的 n_cov=B//s 在 EGO 每帧只用 10.26/18，改为相位内 base+余数+相位外补读后每帧恰用满 B；"
        "(2) 选点准则——top-k 按均值改为按区间 SSE 贪心（嵌套序），跨库符号翻转（STAG -11.5%，D1 +7.6%，EGO +20.8%），必须训练侧选择；"
        "(3) 选择器——用内层 CV 实跑真实指标取代风险表代理，秩相关 0.79/0.93/0.89。"
        "结果：B=18 下 STAG -21.8%(82/82)、EGO -29.4%(11/11)、D1 -3.1%(16/22)；"
        "等性能读出节省 STAG >=67%（6 sensel 优于 18 sensel 基线）、EGO >=13%（网格受限）；"
        "联合选择（等深度族 + DP 族，38 候选）得 EGO 0.0559(-40.2%, 11/11)。"
        "否证：份额空间解码（三库全负，P=6 达 +42%；carry+归一化本就是隐式收缩估计）、"
        "相位同步/组成（D1 上 block≡rr）、TaF 归一化迁移（跨序列全负，单参数重标定仅 0.17/0.775）、"
        "风险加权深度（P=2 -5% 但 P=6 +8%，不稳定）。"
        "理论：恒等式数值核验 6e-15~2e-13；闭包投影增益 G 实测 D1 0.94-0.95 / EGO 0-0.31 / STAG 0.07-0.12，"
        "与跨区误差相关 rho_bar（0.70-1.00 / 0.16-0.30 / 0.06-0.15）一致，解释「D1 无论怎么分配都只有 -4%、STAG 能拿两位数」；"
        "滞后色散斜率 4e-4~2.8e-3/帧。GPU 未用：环境 torch 2.15.0+cpu，装 CUDA 版属重装核心依赖，按现行规则未执行。"
    )
    cv["changes_r28"] = [
        "r28_lib.Sched: 相位轮转 + 预算补齐（base=B//|Φ|，余数按优先序，相位外按 age×份额权重补读）",
        "r28_lib.greedy_order/bank_ols: 区间内按 OLS 残差平方和贪心构造嵌套选点序（替代 top-k 均值）",
        "r28_lib.SRD/SRDRatio/SRDAge: 份额空间 carry 三变体（结论：全部不优于数值空间 carry）",
        "r28_ects: 候选四轴（P / 相位分配 / 解码 / 选点准则）× 内层 CV 精确选择 × 外层全网格",
        "r28_struct: 恒等式核验、闭包投影增益 G、跨区误差相关 rho_bar、滞后色散斜率",
        "r28_dp: R27 TCSA/DP 骨架 + 选点准则替换（mse 风险表，dep/tcsa）",
        "r28_joint: 等深度族与 DP 族在同一内层 CV 中的联合选择（38 候选）",
        "r28_replay: R27 存储分配结构的固定重放（只换 bank / 解码）",
        "r28_taf: TaF 跨序列归一化不变性检验（含单参数重标定诊断）",
        "r28_base: 逐折 half2|mean / half2|ucb 基线落盘，供配对统计",
    ]
    cv["executed_r28"] = {"breakdown_s": parts, "script_reported_s": total,
                          "gpu_s": 0, "gpu_note": "torch 2.15.0+cpu；RTX 4080 在位但无 CUDA 构建，未重装"}
    jdump(cv_path, cv)

    dec_path = os.path.join(PB, "DECISIONS.json")
    dec = json.load(open(dec_path, encoding="utf-8"))
    dec["authorization_r28"] = {
        "scope": "现有六库 DEV、ECTS/JTSS 算法开发、CPU 训练、公开数据检索",
        "budget": {"cpu_limit_h": 24, "cpu_used_min": round(total / 60.0, 1),
                   "gpu_limit_h": 24, "gpu_used_min": 0},
        "forbidden": ["SEALED", "正式写作/投稿", "修改生产代码", "伪造/粉饰指标", "未经批准重装依赖"],
    }
    dec["budget_tight_r28"] = {
        "status": "STRUCTURAL_FIX_ADOPTED",
        "evidence": {"EGO_uni6_sensel": 10.26, "budget": 18,
                     "EGO_P2_full_budget": {"M4a": 0.0652, "sensel": 18.0, "rel": -0.302},
                     "R27_uni6": {"M4a": 0.0832, "sensel": 10.26, "rel": -0.109}},
        "note": "R26/R27 的 n_cov=B//s 在区容量异质时丢弃预算；EGO 丢弃 43%。补齐后同族收益由 -10.9% 升至 -30.2%。",
    }
    dec["subset_criterion_r28"] = {
        "status": "FIRST_ORDER_AND_DB_DEPENDENT",
        "deltas_ols_vs_mean": {"D1": {"P2": 0.083, "P4": 0.114},
                              "EGO": {"P2": 0.189, "P3": 0.208},
                              "STAG": {"P2": -0.116, "P3": -0.115}},
        "mechanism": "区间节点数（STAG 16-47 / D1 12-16 / EGO 12+72）决定「最大均值节点是否也是低噪声节点」",
        "deployable": "内层 CV 选择；STAG 66/82 折选 ols+P3，D1 21/22 折选 mean，EGO 10/11 折选 mean+P2",
    }
    dec["inner_cv_selection_r28"] = {
        "status": "ADOPTED", "rho_inner_vs_outer": {"D1": 0.79, "EGO": 0.93, "STAG": 0.89},
        "gap_selected_vs_posthoc": {"D1": 0.0027, "EGO": 0.0008, "STAG": 0.0002},
        "note": "R27 的风险表代理在 D1 上 argmin 偏一格；本轮直接以真实指标做内层 CV，差距降到 <2%。",
    }
    dec["closure_projection_r28"] = {
        "status": "VERIFIED_AND_QUANTIFIED",
        "identity_resid_max": 2e-13,
        "G_by_db": {"D1": [0.953, 0.948, 0.943, 0.942], "EGO": [0.004, 0.089, 0.078, 0.306],
                    "STAG": [0.124, 0.099, 0.071, 0.097]},
        "rho_bar_by_db": {"D1": [1.00, 0.78, 0.76, 0.70], "EGO": [0.16, 0.30, 0.28, 0.29],
                          "STAG": [0.07, 0.06, 0.08, 0.15]},
        "law": "Var(D_r)=sigma^2(1-rho)(1-1/n)：共同模在份额中抵消，只有差模需要靠读出设计去压",
        "corollary": "D1 的 95% 数值误差是共同模 ⇒ 分配收益天花板约 -4%；STAG 仅 7-12% ⇒ 选点收益两位数",
    }
    dec["share_space_decoder_r28"] = {
        "status": "REFUTED", "delta_vs_carry": {"D1": [0.0, 0.006, 0.019, 0.070],
                                                "EGO": [0.0, 0.011, 0.042, 0.123],
                                                "STAG": [0.0, 0.0, 0.026, 0.420]},
        "mechanism": "carry+归一化本身是隐式收缩估计；显式份额 carry 取消收缩并把总量估计噪声注入未读区",
    }
    dec["coherence_schedule_r28"] = {
        "status": "REFUTED_AT_SCHEDULE_LEVEL",
        "evidence": {"D1_block_vs_rr": "<0.001", "STAG_max_spread": 0.004,
                     "EGO_spread": 0.05, "EGO_attribution": "打包（单节点区必须与 12 节点区同相位才能用满预算）"},
    }
    dec["risk_weighted_depth_r28"] = {
        "status": "MIXED_NOT_ADOPTED",
        "evidence": {"D1_P2": {"uni": 0.1248, "alloc": 0.1184},
                     "D1_P6": {"uni": 0.1051, "alloc": 0.1140}},
        "note": "低 P（深读）时按边际 CVaR 分配有效，高 P 时把低风险区压到 1 点反而制造新尾部。",
    }
    dec["frontier_r28"] = {
        "status": "REPORTED_MATCHED_SENSEL",
        "B18": {"D1": {"strong": 0.1423, "sel": 0.1378, "rel": -0.031, "win": "16/22"},
                "EGO": {"strong": 0.0934, "sel": 0.0660, "rel": -0.294, "win": "11/11"},
                "STAG": {"strong": 0.0513, "sel": 0.0401, "rel": -0.218, "win": "82/82"}},
        "savings": {"STAG": ">=67% (6 sensel 0.0493 优于 18-sensel 基线 0.0513)",
                    "EGO": ">=35% (9 sensel 0.0807 优于 13.77-sensel 基线 0.0934)",
                    "D1": "0%"},
        "baseline_sensel": {"D1": 18.0, "EGO": 13.77, "STAG": 18.0},
    }
    dec["joint_selector_r28"] = {
        "status": "ADOPTED", "candidates": 38,
        "results": {"D1": {"M4a": 0.1383, "rel": -0.028, "t": -2.2, "win": "14/22", "sensel": 18.0},
                    "EGO": {"M4a": 0.0559, "rel": -0.402, "t": -10.3, "win": "11/11", "sensel": 18.0},
                    "STAG": {"M4a": 0.0402, "rel": -0.216, "t": -18.6, "win": "82/82", "sensel": 18.0}},
        "pick_mix": {"D1": "U 19/22 (P4 rr 7, P3/P6 block 6) + D 3/22",
                     "EGO": "D 11/11 (tcsa 6, dep 5)",
                     "STAG": "U 53/82 (P3 46) + D 29/82 (dep 20, tcsa 9)"},
        "note": "族选择由内层 CV 自动完成：EGO 全选 DP、D1 基本选等深度、STAG 近三分之二选等深度。",
    }
    dec["taf_normalization_r28"] = {
        "status": "PREDICTION_FALSIFIED",
        "within_med": {"raw|fz": 0.775, "raw|dir": 0.017, "raw|ratio": 0.186,
                       "share|fz": -0.413, "share|dir": -0.596, "share|ratio": -1.329},
        "cross_med": {"raw|fz": -0.283, "raw|dir": -0.672, "raw|ratio": -0.269,
                      "share|fz": -0.633, "share|dir": -0.407, "share|ratio": -0.145},
        "recal_1param": {"raw|fz": 0.174},
        "conclusion": "跨会话失效是 taxel→力 映射的结构性变化，不是共同模标度；归一化不能换取迁移。",
    }
    dec["gpu_blocked_r28"] = {
        "status": "RESOURCE_BLOCKED_NO_REINSTALL",
        "evidence": {"torch": "2.15.0+cpu", "cuda_available": False,
                     "gpu": "NVIDIA GeForce RTX 4080, 16376 MiB, cc 8.9"},
        "decision": "装 CUDA 版 torch 属替换核心依赖，按 PD-RW 现行规则未执行；需作者批准后在隔离 venv 内进行。",
    }
    dec["h8_r28"] = {
        "status": "PENDING_AUTHOR",
        "verdict": "CLAIM_SPLIT_BY_COHERENCE",
        "ask": [
            "主张是否改为「共同模占比决定分配收益」并以 D1(0.95)/EGO(0.2)/STAG(0.1) 三点支撑？",
            "STAG 的 -21.8% 与 67% 读出节省是否作为主表第一行（唯一同时满足两项冲刺目标的库）？",
            "EGO 的 -40.2% 来自 DP 族还是等深度族，需作者裁定主证据族；两族选择规则尚未给出解析判据。",
            "TaF 的归一化否证是否单独成段（物理小节）还是并入 R27 的跨序列结论？",
        ],
    }
    jdump(dec_path, dec)
    print("CODE_VERSION ok; DECISIONS ok; total_s =", total,
          "=%.1f min" % (total / 60.0))
    for k, v in parts.items():
        print("  ", k, v)


if __name__ == "__main__":
    main()

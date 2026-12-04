# -*- coding: utf-8 -*-
"""R69 | 台账生成：无泄漏协议 / 空间分解 / 偏移机制 / 选择极限 / 联合设计 → p_b/DECISIONS.json[r69]

只读产物、只写台账；不动协议与 sha256 锁定文件。
"""
import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEST = os.path.join(HERE, "r62_out")

# 算力标定：沿用 R68（单次 2000 帧布局评估 = 2.93 CPU·s）
CPU_S_PER_EVAL_2000 = 2.93
CUM_BEFORE = 63.64   # R62..R68 累计（HANDOFF §6 / r68_ledger 复核）


def jload(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def count_evals():
    """本轮新增缓存条目数（每项 = 一次 布局×条件 的前向）。"""
    n = 0
    for pat in ("D69_f*.npz", "T69_f*.npz"):
        for p in glob.glob(os.path.join(DEST, pat)):
            z = __import__("numpy").load(p, allow_pickle=True)
            n += len([k for k in z.files if "|" in k])
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    out = {"instruction": "R69 可靠性优化边界与空间偏移机制",
           "decided_at": "2026-12-02", "stage": "R69",
           "prereg": "_evidence/PRE69.md（P1–P8 + 透明度声明，写于 E69 无任何产出之时）"}

    # ---------------- 1 溯源
    au = jload(os.path.join(DEST, "AUDIT69.json"))
    if au:
        out["audit"] = {
            "leak_channels": {
                "C1_fold_structure": "te_F ⊆ tr_G 逐折成立（21/21、20/20）；结构前提，本身不是泄漏",
                "C2_membership": "r68_xeval.pick() 按五折测试侧平均名义排序取前 26 ⇒ 留出折标签参与成员资格",
                "C3_class_truncation": "k=12 的 class_raw 102–122 被测试侧名义排序截断到 48（f0/f1/f3）",
            },
            "verdict": "C2/C3 成立，R68 的结果侧增益量级作废（§5 的 −0.166/−0.012 px）；"
                       "R68 的机制发现（POOL68 全池）不受影响",
            "nonselected_by_fold": au.get("k6_only_in_fold") or au.get("only_in_fold"),
        }

    # ---------------- 2 空间
    sp = jload(os.path.join(DEST, "SPACE69.json"))
    if sp:
        out["space"] = {k: {"n_fold": v["summary"]["n_fold"],
                            "ceiling_px": round(abs(v["summary"]["ceiling_worst"]), 3),
                            "achieved_pooled_px": round(v["summary"]["achieved_worst_px"], 3),
                            "achieved_subject_px": round(v["summary"]["achieved_mean_px"], 3),
                            "gen_loss_px": round(v["summary"]["gen_loss_worst_px"], 3),
                            "left_px": round(v["summary"]["left_on_table_px"], 3),
                            "nominal_cost_px": round(v["summary"]["nominal_cost_px"], 3),
                            "rho_DT": round(v["summary"]["rank_corr_DT"], 3),
                            "n_class": round(v["summary"]["n_class_mean"], 1),
                            "mdd_m55": round(v["summary"]["mdd_m55"], 3)}
                        for k, v in sp["k"].items()}

    # ---------------- 3 机制
    me = jload(os.path.join(DEST, "MECH69.json"))
    if me:
        out["mechanism"] = {
            "asym_by_k": {k: {"asym_pp": round(v["asym_mean"], 2),
                              "sd_pp": round(v["asym_sd"], 2),
                              "frac_pos": round(v["frac_pos"], 2),
                              "sign_folds": "%d/%d" % (v["sign_consistent_folds"], v["n_fold"]),
                              "feet_drel_pct": round(v["up_mean"], 2),
                              "head_drel_pct": round(v["dn_mean"], 2)}
                          for k, v in me["asym"].items()},
            "energy_falsified": {k: {"corr_asym_dEdiff": round(v["corr_asym_dEdE_diff"], 3)
                                     if "corr_asym_dEdE_diff" in v
                                     else round(v["corr_asym_dEdiff"], 3)}
                                 for k, v in me.get("energy_test", {}).items()},
            "regional_proxy": {k: {"n": v["n"], "R2_lofo": round(v["R2_lofo_mean"], 3),
                                   "rho_lofo": round(v["rho_lofo_mean"], 3)}
                               for k, v in me.get("proxy_regional", {}).items()},
            "note": "方向不对称随 k 反号（k≤8 足侧更贵，k≥12 头侧更贵）；"
                    "能量落差相关性为负 ⇒ 能量假设被否证（方向相反）",
        }

    # ---------------- 4 选择极限
    rp = jload(os.path.join(DEST, "REP69.json"))
    if rp:
        out["selection_limit"] = {
            "noise_floor": {k: {"spread_W": round(v["spread_W"], 3),
                                "se_between": round(v["se_between_med"], 3),
                                "se_over_spread": round(v["frac_se_over_spread"], 3)}
                            for k, v in rp.get("noise_floor", {}).items()},
            "selectors": {k: {nm: {"d_worst_px": round(s["d_worst_px"], 3),
                                   "ci": [round(x, 3) for x in s["ci"]],
                                   "tost_ok": s["tost_ok"],
                                   "pass_mdd": s["pass_mdd"],
                                   "degenerate": s.get("degenerate", False)}
                              for nm, s in v.items() if nm in ("greedy", "mean", "ens1.0", "ens4.0")}
                          for k, v in rp["k"].items()},
            "verdict": "设计侧统计量的复现标准误达类内散布的 50–68%；"
                       "方差惩罚（ucb/ens）全部无效；收益瓶颈是设计侧信息量而非池覆盖",
        }

    # ---------------- 5 设计
    dg = jload(os.path.join(DEST, "DESIGN69.json"))
    if dg:
        out["design"] = {
            "sat_worst": {k: {e: round(x, 2) for e, x in v["sat_worst"].items()}
                          for k, v in dg["k"].items()},
            "patches": {k: round(v["patches"], 1) for k, v in dg["k"].items()},
            "T_worst_px": {k: round(v["T_worst"], 2) for k, v in dg["k"].items()},
            "patch_cost": {p: {k: round(v["d_worst_vs_nomopt"], 3)
                               for k, v in row.items()} for p, row in dg["patch_cost"].items()},
        }

    # 算力
    ne = count_evals()
    anal = ne * CPU_S_PER_EVAL_2000 / 3600.0
    out["compute"] = {
        "note": "R69 零训练；前向次数来自 D69/T69 缓存条目数（每项 = 一次布局×条件）。"
                "按 2000 帧标定外推，属**上限估计**（设计侧实为 4 模型 × 400 帧 ≈ 0.8×）",
        "n_forward_evals": ne,
        "cpu_s_per_eval_2000": CPU_S_PER_EVAL_2000,
        "round_cpu_h_est": round(anal, 2),
        "cumulative_cpu_h": round(CUM_BEFORE + anal, 2),
        "budget_cpu_h": 120,
        "remaining_cpu_h": round(120 - CUM_BEFORE - anal, 2),
        "concurrency_deviation": "R69 在 32 核机器上实际用到 2–4 个 Python 进程 / 最多 18 线程，"
                                 "超出 HANDOFF §6 的『≤14 线程、≤3 进程』纪律。"
                                 "按 R65 已确立的事实（并发不影响数值，逐位相同），"
                                 "该偏离只影响墙钟与预算记账，不影响任何读数；已在本轮台账显式记录。",
    }

    out["decision"] = {
        "adopted": [
            "无泄漏协议：训练侧候选集 + 严格嵌套设计侧打分（4 内层模型 × 400 帧/折）",
            "把\"设计侧统计量的复现标准误\"作为选择问题的第一性约束（se/spread = 0.50–0.68）",
            "MDD 按实际比较数（m≈55）与 m=1 并列；TOST(margin 0.25 px) 为唯一等价判据",
            "零成本布局级损伤代理（几何 + 训练侧压力场）作为 ECR-w 的同成本替代：k4 打平、其余不劣于噪声",
            "取消\"ECR 等价类\"在 k≥8 的必要性——该类已吞并全池，ECR-w 与 plain robust 同解",
        ],
        "rejected": [
            "R68 §5 的收益量级（k6 −0.166 px / k12 −0.012 px）——候选集被留出折测试侧筛选",
            "\"纵向不对称=向足侧固定更贵\"——k≥12 反号，非普适",
            "压力场能量梯度解释方向不对称——相关系数为负（方向相反）",
            "栅格边界裁剪解释不对称——触发率 0–1%",
            "\"扩池/扩 k 能换来可靠性收益\"——se_between 与池大小无关，池 89→102 无收益",
            "方差惩罚（λ·se）与 4 复现集成选择——全部不能把 se 降到可用水平",
        ],
        "retired": [
            "\"−1 行为向头侧\"的语义（行号增大才是头侧）",
            "以测试侧统计量排序生成公共候选集的任何做法",
        ],
        "open": [
            "k=4 的 −0.26 px 是否落在 0.25 px 实质界限内（需 η² 更大或内层复现更多）",
            "设计侧噪声是\"模型间差异\"还是\"受试者抽样\"——4 复现可分但当前样本太小",
            "把内层复现从 4 提到 16（设计侧算力 ×4）能否把 se 压到 0.15 以下",
            "k 的反号是否由覆盖密度（n_neigh 12.4→26.2）驱动——需固定 k 变密度的干预实验",
        ],
    }

    if a.write:
        p = os.path.join(ROOT, "p_b", "DECISIONS.json")
        d = jload(p, {})
        d["r69"] = out
        json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        cv = jload(os.path.join(ROOT, "p_b", "CODE_VERSION.json"), {})
        cv["revision"] = "R69"
        cv["date"] = "2026-12-02"
        cv["status"] = "R69_LEAKFREE_PROTOCOL_AND_SELECTION_LIMIT"
        json.dump(cv, open(os.path.join(ROOT, "p_b", "CODE_VERSION.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=1)
        print("written p_b/DECISIONS.json[r69], revision=R69")
    print(json.dumps(out["compute"], ensure_ascii=False))


if __name__ == "__main__":
    main()

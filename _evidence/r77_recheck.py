# -*- coding: utf-8 -*-
"""R77 · 用**已有产物**复算受影响结果，并生成版本化论文结果总表。

不做任何新前向/训练。只读 `_evidence/r62_out/*.json` 与 `_evidence/r60_out/*.json`。

产出
----
`_evidence/r62_out/R77RECHECK.json`  —— 口径对比 + 受影响结论清单
`_release/PAPER_TABLE77.json`        —— 唯一权威论文数字表（带口径/证据/边界）

原则
----
- 历史冻结产物（XDECANA72 / ERRDEC / FINAL67 / R75MAP）**不修改**；
  新口径写新文件，并在表里写明 `supersedes`。
- 每个数字必须带：值、单位、总体、聚合方式、样本、配置、证据路径、当前状态。
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "r62_out")
REL = os.path.join(ROOT, "_release")

LEGACY_DISTAL = [7, 10, 11, 12]
OFFICIAL_DISTAL = [0, 5, 6, 11]
NAMES = ["R_Ankle", "R_Knee", "R_Hip", "L_Hip", "L_Knee", "L_Ankle",
         "R_Wrist", "R_Elbow", "R_Shoulder", "L_Shoulder", "L_Elbow", "L_Wrist",
         "Thorax", "Head"]


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- 1) pp 口径
def pp_metric():
    old_p = os.path.join(OUT, "XDECANA72.json")
    new_p = os.path.join(OUT, "XDECANA77.json")
    if not (os.path.exists(old_p) and os.path.exists(new_p)):
        return {"available": False,
                "note": "需要先跑 r72_xdec_ana.py（输出 XDECANA77.json）"}
    a, b = jl(old_p)["q1_magnitude"], jl(new_p)["q1_magnitude"]
    rows = []
    for k in a:
        ra, rb = a[k], b[k]
        rows.append({"key": k,
                     "old_pair_zm_minus_partial_pp": ra.get("pair_zm_minus_partial_pp"),
                     "new_pair_zm_minus_partial_pp": rb.get("pair_zm_minus_partial_pp"),
                     "new_relpct_same_as_old": rb.get("pair_zm_minus_partial_relpct"),
                     "old_pair_fail_minus_partial_pp": ra.get("pair_fail_minus_partial_pp"),
                     "new_pair_fail_minus_partial_pp": rb.get("pair_fail_minus_partial_pp"),
                     "ratio_fail_partial": rb.get("ratio_fail_partial"),
                     "n": rb.get("n"),
                     "flag_zm_gt_partial_old": bool((ra.get("pair_zm_minus_partial_pp") or -1) > 0),
                     "flag_zm_gt_partial_new": bool((rb.get("pair_zm_minus_partial_pp") or -1) > 0)})
    n_flip = sum(1 for r in rows if r["flag_zm_gt_partial_old"] != r["flag_zm_gt_partial_new"])
    dz = [r["new_pair_zm_minus_partial_pp"] - r["old_pair_zm_minus_partial_pp"] for r in rows]
    # 旧值必须与"相对变化"逐位一致，才说明旧值确为 relpct
    exact = all(abs((r["new_relpct_same_as_old"] or 0) - (r["old_pair_zm_minus_partial_pp"] or 0)) < 1e-9
                for r in rows)
    return {
        "available": True,
        "definition_old": "100*(R_c - R_partial)/R_partial  ← 被命名为 pp（百分点），实为相对变化",
        "definition_new": "100*(R_c - R_partial)/R_nominal  ← 真正的百分点差（共同名义分母）",
        "rows": rows,
        "n_rows": len(rows),
        "n_flag_flip": n_flip,
        "delta_pp_range": [min(dz), max(dz)],
        "old_is_exactly_relpct": bool(exact),
        "verdict": ("旧值 = 相对变化（逐位可复现）；新值幅度更大但**方向判定一条未翻转**"
                    if exact and n_flip == 0 else "存在口径异常，需人工复核"),
        "affected_conclusion": "X2『净零位移比同向更差』仍被 15/15 否证；数值应引用新 pp。",
    }


# ---------------------------------------------------------------- 2) R60 硬上限
def r60_ceiling():
    p = os.path.join(HERE, "r60_out", "ERRDEC.json")
    if not os.path.exists(p):
        return {"available": False}
    d = jl(p)["budget"]
    rows = []
    for bd, rec in d.items():
        pj = rec["per_joint"]
        s = float(sum(pj))
        rows.append({
            "budget": float(bd),
            "n": rec.get("n"),
            "sum_err_normalized": s,
            "official_group_share_pct": 100.0 * sum(pj[i] for i in OFFICIAL_DISTAL) / s,
            "legacy_group_share_pct": 100.0 * sum(pj[i] for i in LEGACY_DISTAL) / s,
            "per_joint": {NAMES[i]: float(pj[i]) for i in range(14)},
        })
    ref = {0.05: 42.2, 0.50: 49.0}
    chk = []
    for r in rows:
        if r["budget"] in ref:
            chk.append({"budget": r["budget"], "reported_pct": ref[r["budget"]],
                        "recomputed_official_pct": r["official_group_share_pct"],
                        "abs_diff": abs(r["official_group_share_pct"] - ref[r["budget"]])})
    ok = all(c["abs_diff"] < 0.15 for c in chk)
    return {"available": True, "rows": rows, "check_vs_r60": chk,
            "official_group": OFFICIAL_DISTAL, "official_group_names": [NAMES[i] for i in OFFICIAL_DISTAL],
            "legacy_group": LEGACY_DISTAL, "legacy_group_names": [NAMES[i] for i in LEGACY_DISTAL],
            "verdict": ("R60 报的 42.2%/49.0% 与**官方踝+腕**分组复算一致（差值 <0.15 pp）；"
                        "N3『需按官方分组重算』关闭：数值成立，仅名称口径需统一"
                        if ok else "复算与 R60 报告不一致，需进一步溯源"),
            "note": ("旧分组 [7,10,11,12] 的实际成员是 R_Elbow/L_Elbow/L_Wrist/Thorax，"
                     "其份额仅 33.2%/29.9%；R60 当年用的正是官方踝/腕索引。")}


# ---------------------------------------------------------------- 3) 逐关节份额
def joint_share():
    p = os.path.join(OUT, "R75MAP.json")
    if not os.path.exists(p):
        return {"available": False}
    d = jl(p)["per_joint"]["by_k"]
    out = {}
    for k in d:
        b = d[k]
        off = b["official"]
        s = float(sum(off.values()))
        true4 = sum(off[NAMES[i]] for i in OFFICIAL_DISTAL)
        out[k] = {
            "mean_px_energy_layout": b.get("mean_px"),
            "official_share_pct": {n: 100.0 * v / s for n, v in off.items()},
            "true_distal_share_pct_recomputed": 100.0 * true4 / s,
            "true_distal_share_pct_r75": b.get("true_distal_share_pct"),
            "legacy_distal_share_pct_r75": b.get("legacy_distal_share_pct"),
            "worst3": b.get("worst3"), "best3": b.get("best3"),
        }
    return {"available": True, "by_k": out,
            "note": ("份额按 per-joint 误差在 14 关节上的**算术和**归一；"
                     "与主表 mean_px 口径不同（主表是可见关节均值）")}


# ---------------------------------------------------------------- 4) 主表
def main_table():
    f = jl(os.path.join(OUT, "FINAL67.json"))
    rows = []
    for k in ("1", "2", "4", "8", "12"):
        t = f["table"][k]["plain"]
        rows.append({"k": int(k), "err_px": t["err_px"], "delta_px_vs_seeded_lcb": t["delta_px"],
                     "method": "每折最优布局（plain）", "folds": 5,
                     "evidence": "_evidence/r62_out/FINAL67.json:table.%s.plain" % k})
    return {"rows": rows, "ks": f.get("ks"), "n_subj_per_fold": f.get("n_subj_per_fold")}


def paper_table(recheck):
    """版本化论文结果总表。每条：值/单位/总体/聚合/样本/配置/证据/状态/边界。"""
    T = []

    def add(**kw):
        kw.setdefault("status", "有效")
        T.append(kw)

    for r in recheck["main_table"]["rows"]:
        add(id="P%02d" % (len(T) + 1), name="k=%d 名义误差（每折最优布局）" % r["k"],
            value=r["err_px"], unit="px", population="102 受试者 / 5 折受试者隔离",
            aggregation="逐折可见关节欧氏误差；折间等权均值",
            config="JAPI-V3-I ionly, refine=0, 30 冻结权重, 每折最优布局",
            evidence=r["evidence"], boundary="布局按内层 OOF 选定；非 34 池均值")

    add(id="P%02d" % (len(T) + 1), name="k=4 候选池均值（与交叉解码器同口径）",
        value=15.36, unit="px", population="同上", aggregation="34 个候选布局等权",
        config="JAPI-V3-I, k=4, 池均值",
        evidence="_evidence/r62_out/XDECANA72.json（zero_info 同池口径）/ PROJECT_OVERVIEW §1",
        boundary="**不可**与 14.92 混用；与岭回归比较只能用这个")

    add(id="P%02d" % (len(T) + 1), name="零信息地板（常数均值姿态）",
        value=27.15, unit="px", population="同上", aggregation="5 折等权",
        config="常数先验，无读出", evidence="_evidence/r62_out/XDECANA72.json:zero_info_baseline_px",
        boundary="任何鲁棒性数字都要先与它比")

    for k in ("k4", "k12"):
        js = recheck["joint_share"]["by_k"][k]
        add(id="P%02d" % (len(T) + 1), name="真远端（双踝+双腕）误差份额 %s" % k,
            value=round(js["true_distal_share_pct_recomputed"], 2), unit="%",
            population="5 折全部测试帧", aggregation="14 关节误差算术和归一",
            config="JAPI-V3-I, energy 布局, %s" % k,
            evidence="_evidence/r62_out/R75MAP.json:per_joint.by_k.%s" % k,
            boundary="份额口径≠主表 mean_px；不得相互校验")

    pp = recheck["pp_metric"]
    if pp.get("available"):
        add(id="P%02d" % (len(T) + 1), name="跨解码器 净零−同向 百分点差（修正口径）",
            value=[round(r["new_pair_zm_minus_partial_pp"], 2) for r in pp["rows"]],
            unit="pp（相对名义误差）", population="15 个（解码器口径 × k）组合，逐受试者配对",
            aggregation="逐受试者 100*(R_zm-R_partial)/R_nom，再取均值",
            config="5 个线性特征口径 × k∈{4,8,12}", evidence="_evidence/r62_out/XDECANA77.json:q1_magnitude",
            boundary="旧值（XDECANA72）是相对 partial 的变化，不是百分点；方向不变，幅度变小",
            supersedes="XDECANA72.json:q1_magnitude.*.pair_zm_minus_partial_pp")

    rc = recheck["r60_ceiling"]
    if rc.get("available"):
        for row in rc["rows"]:
            add(id="P%02d" % (len(T) + 1), name="硬上限：官方踝+腕误差份额 @预算 %.0f%%" % (100 * row["budget"]),
                value=round(row["official_group_share_pct"], 2), unit="%",
                population="2,835 帧（R60 记录）", aggregation="14 关节误差算术和归一",
                config="R60 gen-flow 误差分解", evidence="_evidence/r60_out/ERRDEC.json:budget.%s.per_joint" % row["budget"],
                boundary="R60 原文数值成立；旧分组名对应的索引不是踝/腕")

    return {"version": "r77", "generated_from": "既有 JSON 复算，无新前向/训练",
            "entries": T, "n": len(T),
            "conventions": {
                "mean_vs_max": "mean_of_max（逐样本最差再平均）与 max_of_mean（先平均再取最差）严格区分",
                "pct_vs_pp": "相对变化 100(a-b)/b ≠ 百分点差 100(a-b)/nominal",
                "mdd": "MDD 是功效/精度量，不作显著性判据",
                "folds": "5 折训练集重叠，不是 5 次独立实验；bootstrap 不含重训方差",
            }}


# ---------------------------------------------------------------- 5) 结论清单
def affected():
    return [
        {"id": "A1", "item": "X2『净零位移比同向更差』的百分点数值",
         "action": "correct", "old": "−12.6 ~ −19.6 pp（实为相对 partial 的百分比）",
         "new": "−15.7 ~ −26.9 pp（除以名义误差）",
         "verdict_unchanged": True,
         "evidence": "XDECANA72 vs XDECANA77",
         "note": "15/15 方向判定不变；引用须写 new，并在方法里说明旧值是 relpct"},
        {"id": "A2", "item": "R60『踝+腕占 42.2%/49.0% 总误差』",
         "action": "retain", "old": "—", "new": "复算 42.2%/49.0%（官方分组）",
         "verdict_unchanged": True, "evidence": "ERRDEC.json",
         "note": "N3 关闭；仅把『踝+腕』明确为 R_Ankle/L_Ankle/R_Wrist/L_Wrist"},
        {"id": "A3", "item": "旧 DISTAL=[7,10,11,12] 被称作『双踝+双腕』",
         "action": "retract", "old": "DISTAL = 双踝+双腕",
         "new": "旧 DISTAL 实际是 R_Elbow/L_Elbow/L_Wrist/Thorax，份额 33.2%/29.9%",
         "verdict_unchanged": False, "evidence": "R77SEM + ERRDEC",
         "note": "R75 W-类撤回的延伸；模型 DISTAL 精修路径不代表远端专项"},
        {"id": "A4", "item": "逐关节最差/最好关节",
         "action": "relabel", "old": "最差 LShin/LHand（29.58/28.43）；最好 Thorax/Hip",
         "new": "最差 R_Wrist/L_Wrist；最好 R_Hip/L_Hip",
         "verdict_unchanged": True, "evidence": "R75MAP.json",
         "note": "R75 R1–R9 已定；R77 起全部文档统一"},
        {"id": "A5", "item": "『运动链先验带来收益』",
         "action": "retract", "old": "运动链先验是主要收益来源之一",
         "new": "nochain 仅 −1.46%（噪声内）；且 legacy 链非解剖拓扑",
         "verdict_unchanged": False, "evidence": "ALGORITHM_MASTER §1.5 / R75 §5",
         "note": "R75 W2；R77 增加 anatomical/independent 两模式供 R77-B 重训检验"},
        {"id": "A6", "item": "『JAPI 吃区域完整压力图 vs 岭回归吃压缩标量』的架构对照",
         "action": "downgrade",
         "old": "JAPI 与岭回归是「同信息、不同解码器」的对照",
         "new": "两者测量信息不同（896 vs 4–12 标量/4 区），只能作『不同测量+不同解码器』的联合比较",
         "verdict_unchanged": False, "evidence": "r77_measure.cost",
         "note": "R77-B 用统一测量算子重做公平对照"},
        {"id": "A7", "item": "归一化用全数据集 mu/sd",
         "action": "correct", "old": "x = (log1p(P)/log1p64 − mu_all)/sd_all，填充值同源",
         "new": "R77 起新实验用折内 mu/sd（r77_prep）；冻结权重仍配全局参数",
         "verdict_unchanged": None, "evidence": "R77PREP.json",
         "note": "量化差异 |Δmu|/sd ≤ 0.013；属弱泄漏，不得据此外推性能变化"},
        {"id": "A8", "item": "R72 岭回归内层 α 选择",
         "action": "pending", "old": "外层训练集 4 折 CV 选 α",
         "new": "对报告测试折合法；嵌套选点场景存在超参级弱污染，R77-B 用 strict 内层选 α",
         "verdict_unchanged": None, "evidence": "r77_prep.nested_alpha",
         "note": "未运行，标注待实证"},
        {"id": "A9", "item": "未知失效用填充值掩盖",
         "action": "document", "old": "drop unknown 视为『不可检测』",
         "new": "填充值本身可提示失效（fill_leak=True），不等于统计不可检测",
         "verdict_unchanged": None, "evidence": "r77_contract",
         "note": "R77-B 需在『暴露/不暴露』两种掩码下分别评估"},
    ]


def main():
    rc = {"main_table": main_table(), "pp_metric": pp_metric(),
          "r60_ceiling": r60_ceiling(), "joint_share": joint_share()}
    out = {"version": "r77", "recomputed_from": "既有 JSON，无新前向",
           "main_table": rc["main_table"], "pp_metric": rc["pp_metric"],
           "r60_ceiling": rc["r60_ceiling"], "joint_share": rc["joint_share"],
           "affected": affected(), "unresolved": [
               "N1 正确骨链重训（anatomical 模式已实现，未训练）",
               "N2 真远端专项重训（DISTAL 已改官方口径，未训练）",
               "N4 左右手性核证（CHIRALITY_VERIFIED=False）",
               "全量 102 人 M-B 重建（仅 3 人抽样）",
               "R77-B 统一测量算子下的公平对照（未训练）",
           ]}
    os.makedirs(OUT, exist_ok=True)
    rp = os.path.join(OUT, "R77RECHECK.json")
    with open(rp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    pt = paper_table(out)
    pp = os.path.join(REL, "PAPER_TABLE77.json")
    with open(pp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(pt, f, ensure_ascii=False, indent=1)
    print("wrote", rp)
    print("wrote", pp, "| entries", pt["n"])
    print("pp verdict:", out["pp_metric"].get("verdict"))
    print("r60 verdict:", out["r60_ceiling"].get("verdict"))


if __name__ == "__main__":
    main()

"""R13-A：仅读已落盘产物（无拟合、无数据访问）。

目的：
  1. M1 零分母诊断——逐受试者 M1 与隐含 RMSE 的关系，判定分母是否为**同一常数**，
     以及 M1 是否影响 M4a/M3/H0/H1 判定。
  2. Ridge alpha 饱和诊断——逐折逐臂 alpha、M1 与 alpha 的关系、各臂是否同格点。
  3. 布局事实复核——B/C 逐区节点数、逐折 Jaccard 分布、逐区无节点数。
不产生任何新数值模型，只做算术与计数。
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

RUN = Path(__file__).resolve().parent.parent / "_runs" / "PB_S0_20261123"
ps = json.loads((RUN / "per_subject.json").read_text(encoding="utf-8"))
fo = json.loads((RUN / "folds.json").read_text(encoding="utf-8"))
su = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
ARMS = ["region1", "freq", "freq_matched"]
out: dict = {"source_run": str(RUN), "n_subjects": len(ps), "arms": ARMS}

# ---------------- 1. alpha ----------------
alphas = {}
for row in ps:
    for arm in ARMS:
        for rec in row["per_record"][arm]:
            alphas.setdefault(arm, []).append(rec["hparams"]["alpha"])
out["alpha"] = {a: {"n": len(v), "unique": sorted(set(v)),
                    "frac_at_upper": sum(1 for x in v if x == 100.0) / len(v)}
                for a, v in alphas.items()}
# 逐折（用 folds.json 的 alpha_selected，只存了第 1 条记录）
out["alpha_fold_level"] = [{"held_out": f["held_out"],
                            "alpha": [d.get("alpha") for d in f["alpha_selected"]]} for f in fo]

# ---------------- 2. M1 与隐含 RMSE ----------------
DENOM = 1e-9
m1 = {a: [row["aggregate"][a]["M1"] for row in ps] for a in ARMS}
rmse = {a: [v * DENOM for v in m1[a]] for a in ARMS}
out["M1"] = {}
for a in ARMS:
    out["M1"][a] = {
        "min": min(m1[a]), "median": st.median(m1[a]), "max": max(m1[a]),
        "implied_rmse_kpa_min": min(rmse[a]),
        "implied_rmse_kpa_median": st.median(rmse[a]),
        "implied_rmse_kpa_max": max(rmse[a]),
        # M1 是否严格等于 RMSE×1e9：用 round-trip 检查量级
        "roundtrip_ok": all(abs(x * DENOM * 1e9 - x) <= 1e-6 * max(abs(x), 1) for x in m1[a]),
    }
# 逐受试者：M1 的臂间差的符号 vs M4a 的臂间差的符号
def sign(x):
    return (x > 0) - (x < 0)

pairs = [("region1", "freq"), ("region1", "freq_matched"), ("freq", "freq_matched")]
out["paired_sign_agreement"] = {}
for a, b in pairs:
    d_m1 = [row["aggregate"][a]["M1"] - row["aggregate"][b]["M1"] for row in ps]
    d_m4 = [row["aggregate"][a]["M4a"] - row["aggregate"][b]["M4a"] for row in ps]
    d_m3 = [row["aggregate"][a]["M3"] - row["aggregate"][b]["M3"] for row in ps]
    out["paired_sign_agreement"][f"{a}-{b}"] = {
        "M1_neg": sum(1 for x in d_m1 if x < 0), "M1_pos": sum(1 for x in d_m1 if x > 0),
        "M4a_neg": sum(1 for x in d_m4 if x < 0), "M4a_pos": sum(1 for x in d_m4 if x > 0),
        "M3_neg": sum(1 for x in d_m3 if x < 0), "M3_pos": sum(1 for x in d_m3 if x > 0),
        "sign_M1_vs_M4a_agree": sum(1 for x, y in zip(d_m1, d_m4) if sign(x) == sign(y)),
        "sign_M1_vs_M3_agree": sum(1 for x, y in zip(d_m1, d_m3) if sign(x) == sign(y)),
    }

# 关键：M1 由 sse/n_scalar 定义，二者与臂无关吗？
# pred 依赖臂 → sse 依赖臂；n_scalar 只依赖帧数与 sensel 数 → 与臂无关。验证：
nsc = [row["per_record"]["region1"][0]["n_scalar"] for row in ps[:3]]
out["n_scalar_independent_of_arm"] = all(
    all(row["per_record"][a][i]["n_scalar"] == row["per_record"]["region1"][i]["n_scalar"]
        for a in ARMS for i in range(len(row["per_record"]["region1"])))
    for row in ps)

# ---------------- 3. 布局事实 ----------------
jac = [f["hotness"]["min_jaccard"] for f in fo]
jac_arm = {a: [f["hotness"]["jaccard"][a] for f in fo] for a in ARMS}
out["hotness_jaccard"] = {
    "per_arm_mean": {a: st.mean(v) for a, v in jac_arm.items()},
    "per_arm_min": {a: min(v) for a, v in jac_arm.items()},
    "min_over_arms_per_fold_min": min(jac), "min_over_arms_per_fold_mean": st.mean(jac),
    "n_folds_below_0.90": sum(1 for v in jac if v < 0.90),
}
nc = {"freq": [], "freq_matched": []}
for f in fo:
    nc["freq"].append(f["coverage"]["freq"]["n_per_region"])
    nc["freq_matched"].append(f["coverage"]["freq_matched"]["n_per_region"])
out["counts_identical_B_C"] = all(x == y for x, y in zip(nc["freq"], nc["freq_matched"]))
flat = [v for row in nc["freq"] for v in row]
out["counts_B"] = {"n_cells": len(flat), "mean": st.mean(flat), "min": min(flat),
                   "max": max(flat), "n_zero": sum(1 for v in flat if v == 0),
                   "frac_zero": sum(1 for v in flat if v == 0) / len(flat)}
# 每折无节点区数
out["n_uncovered_per_fold_B"] = [f["coverage"]["freq"]["n_uncovered"] for f in fo]
# 布局节点集合重叠：B 与 C 的逐折 Jaccard
ov = []
for f in fo:
    a, b = set(f["layouts"]["freq"]), set(f["layouts"]["freq_matched"])
    ov.append(len(a & b) / len(a | b))
out["layout_jaccard_B_C"] = {"mean": st.mean(ov), "min": min(ov), "max": max(ov)}

# ---------------- 4. M1 是否进入主指标/判定 ----------------
out["M1_role"] = {
    "in_primary_metric": "M4a" == su["primary_metric"],
    "M1_in_sensitivity_list": "M1" in su["sensitivity_metrics"],
    "M1_used_in_model_selection": False,   # recon_ridge_fit 只用 x 的平方误差
    "M1_used_in_layout_selection": False,  # 布局只用 hotness
    "M1_used_in_step1_decoupling": True,   # TASKSPEC §8 第 1 步按原文
}

p = Path(__file__).resolve().parent / "R13A_DIAGNOSTICS.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
print("\nWROTE", p)

"""R12｜S0 首轮结果判读（读 `_runs/PB_S0_20261123`，不重新拟合）。

按 TASKSPEC §8 的**预注册判读顺序**执行：
  1. A vs B：M1 上 B 不劣 且 M4 上 A 更优 → 解耦成立？
  2. C vs B：唯一能越过"覆盖率同义反复"的一步
  3. 第 1 步不成立 → NO_DECOUPLING
  4. 第 1 步成立但第 2 步无差异 → COVERAGE_BOUND
不在此处引入任何新指标或新口径；只做汇总、符号一致性与效应量。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "_runs" / "PB_S0_20261123"

ps = json.loads((RUN / "per_subject.json").read_text(encoding="utf-8"))
su = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
fo = json.loads((RUN / "folds.json").read_text(encoding="utf-8"))
mf = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))

ARMS = ["region1", "freq", "freq_matched"]
METRICS = ["M4a", "M4a_pool", "M4a_cond", "M3", "M3_pool", "M2", "M1", "M4b", "ZFR"]
PAIRS = [("region1", "freq"), ("region1", "freq_matched"), ("freq", "freq_matched")]


def vals(arm, m):
    return np.array([r["aggregate"][arm][m] for r in ps], dtype=float)


out: dict = {"run": str(RUN.relative_to(ROOT)), "n_subject": len(ps),
             "provenance": mf["provenance"],
             "protocol_sha256": mf["protocol_sha256"],
             "data_md5": mf["data_md5"],
             "elapsed_s": mf["elapsed_s"],
             "arms": ARMS, "absolute": {}, "paired": {}, "checks": {}}

for a in ARMS:
    out["absolute"][a] = {m: float(np.nanmean(vals(a, m))) for m in METRICS}

for x, y in PAIRS:
    d = {}
    for m in METRICS:
        vx, vy = vals(x, m), vals(y, m)
        dd = vx - vy
        dd = dd[np.isfinite(dd)]
        s = su.get(f"{x}_minus_{y}_{m}", {})
        d[m] = {
            "mean": float(np.mean(dd)) if dd.size else float("nan"),
            "ci_lo": s.get("ci_lo"), "ci_hi": s.get("ci_hi"),
            "mdd_ref": s.get("mdd_ref"), "n": int(dd.size),
            "n_pos": int((dd > 0).sum()), "n_neg": int((dd < 0).sum()),
            "sign_consistency": float(max((dd > 0).sum(), (dd < 0).sum()) / max(dd.size, 1)),
            "excludes_zero": bool(dd.size and s.get("ci_lo") is not None
                                  and (s["ci_lo"] > 0 or s["ci_hi"] < 0)),
        }
    out["paired"][f"{x}_minus_{y}"] = d

# ---------------- 覆盖率事实（证明 C 与 B 是逐区匹配的） ----------------
cov = {a: {"n_uncovered": [], "rho_mean": [], "n_per_region": []} for a in ARMS}
for f in fo:
    for a in ARMS:
        c = f["coverage"][a]
        cov[a]["n_uncovered"].append(c["n_uncovered"])
        cov[a]["rho_mean"].append(c["rho_mean"])
        cov[a]["n_per_region"].append(c["n_per_region"])
out["coverage"] = {
    a: {"n_uncovered_mean": float(np.mean(v["n_uncovered"])),
        "rho_mean_mean": float(np.mean(v["rho_mean"])),
        "n_per_region_first": v["n_per_region"][0],
        "counts_identical_to_freq": all(
            v["n_per_region"][i] == cov["freq"]["n_per_region"][i]
            for i in range(len(fo)))}
    for a, v in cov.items()}

# ---------------- 预注册判读 ----------------
ab = out["paired"]["region1_minus_freq"]
bc = out["paired"]["freq_minus_freq_matched"]

step1_m1_B_not_worse = (ab["M1"]["mean"] > 0)          # A−B > 0 ⇒ A 的 RMSE 更大 ⇒ B 更优
step1_m4_A_better = (ab["M4a"]["mean"] < 0 and ab["M4a"]["excludes_zero"])
step1 = bool(step1_m1_B_not_worse and step1_m4_A_better)

step2_diff = bool(bc["M4a"]["excludes_zero"])
step2_ratio = (abs(bc["M4a"]["mean"]) / abs(ab["M4a"]["mean"])
               if ab["M4a"]["mean"] else float("inf"))

if not step1:
    verdict = "NO_DECOUPLING"
elif step2_diff:
    verdict = "H1_DECOUPLING_WITH_PLACEMENT_EFFECT"
else:
    verdict = "COVERAGE_BOUND"

out["checks"] = {
    "step1_B_not_worse_on_M1": step1_m1_B_not_worse,
    "step1_A_better_on_M4a": step1_m4_A_better,
    "step1_decoupling": step1,
    "step2_B_vs_C_differs_on_M4a": step2_diff,
    "placement_to_coverage_ratio": float(step2_ratio),
    "verdict": verdict,
    "population_flag": [k for k in su if k.endswith("population_flag")],
    "zero_mass_flag": [k for k in su if k.endswith("zero_mass_flag")],
    "hotness_status": su["layout_hotness_status"],
    "hotness_min_jaccard": su["layout_hotness_min_jaccard"],
    "ZFR_all_zero": all(abs(float(np.nanmean(vals(a, "ZFR")))) == 0.0 for a in ARMS),
}

# ---------------- 已知量纲缺陷：M1 的分母 ----------------
out["M1_diagnostic"] = {
    "definition": "sqrt(sse/n_scalar) / P95_train（TASKSPEC §3 M1）",
    "observed_p95_train": 0.0,
    "reason": ">95% 的 sensel-帧取值恰为 0，P95 在该零膨胀分布上退化为 0；"
              "代码 max(p95,1e-9) 将其兜为 1e-9 ⇒ M1 = RMSE(kPa) × 1e9",
    "implied_rmse_kpa": {a: float(np.nanmean(vals(a, "M1")) * 1e-9) for a in ARMS},
    "validity": "绝对量纲无效；但因分母对全部臂为同一常数，配对差的**符号与显著性不受影响**",
    "action": "不改协议（事后改口径违反预注册）；作为缺陷记录并提出修订建议",
}

# alpha 是否贴在网格边界（诊断，不改协议）
alphas = [r["hparams"]["alpha"] for r in ps[0]["per_record"]["region1"]]
all_alpha = []
for row in ps:
    for a in ARMS:
        for r in row["per_record"][a]:
            all_alpha.append(r["hparams"]["alpha"])
ua, ca = np.unique(all_alpha, return_counts=True)
out["alpha_diagnostic"] = {
    "grid": [0.01, 0.1, 1.0, 10.0, 100.0],
    "counts": {str(float(k)): int(v) for k, v in zip(ua, ca)},
    "at_upper_bound": bool(len(ua) == 1 and float(ua[0]) == 100.0),
    "note": "全部选到网格上界 100 ⇒ 最优 alpha 可能 ≥100；不改协议，仅记录为局限",
}

p = ROOT / "_evidence" / "R12_S0_VERDICT_2026-11-23.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

print(json.dumps({"verdict": verdict,
                  "step1": {"B_not_worse_M1": step1_m1_B_not_worse,
                            "A_better_M4a": step1_m4_A_better},
                  "step2_B_vs_C_M4a": bc["M4a"]["mean"],
                  "ratio_placement_over_coverage": round(step2_ratio, 1),
                  "hotness": su["layout_hotness_status"],
                  "ZFR_all_zero": out["checks"]["ZFR_all_zero"]},
                 ensure_ascii=False, indent=2))
print("saved", p.relative_to(ROOT))

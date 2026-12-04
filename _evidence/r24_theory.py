"""R24D：把 2×2 的交互项写成恒等式并核对，同时汇总跨库对照表。

核心恒等式（无任何模型假设）：
    I = M(1,1) − M(1,0) − M(0,1) + M(0,0)
      = [M(1,1) − M(0,1)] − [M(1,0) − M(0,0)]
      = (有探索时证据的边际价值) − (无探索时证据的边际价值)
第二项称为**固定点泄漏**（leakage）。若"证据单独"确实退化成一个不动点，则 leakage→0，
于是 `I ≈ 有探索时证据的边际价值`。

推论（可证伪）：
  R1  leakage 应显著小于 |I|（否则"自锁"不成立）；
  R2  leakage 的符号不稳定（它只反映初始静态集合 b 与 b+0.5σ 的差别，不含动态）；
  R3  I 的符号为负 ⇔ 联合策略优于"随机探索"；I 的幅度 ⇔ 联合策略优于"无自适应"的程度。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TAGS = [("D1", "D1"), ("EgoTactile", "EGO"), ("STAG", "STAG")]


def main() -> int:
    rows = []
    for name, tag in TAGS:
        a = json.loads((HERE / f"R24A_{tag}.json").read_text(encoding="utf-8"))
        c = json.loads((HERE / f"R24C_{tag}.json").read_text(encoding="utf-8"))
        M = a["M4a"]
        I_algebra = M["ucb"] - M["sb"] - M["rnd"] + M["sbs"]
        ev1 = M["ucb"] - M["rnd"]
        leak = M["sb"] - M["sbs"]
        dec = a["decomposition"]
        rows.append({
            "db": name,
            "n_folds": a["n_folds"], "nreg": a["nreg"],
            "M_sbs": M["sbs"], "M_sb": M["sb"], "M_rnd": M["rnd"], "M_ucb": M["ucb"],
            "I_reported": a["interaction"],
            "I_algebra": I_algebra,
            "I_identity_gap": abs(I_algebra - a["interaction"]),
            "value_of_evidence_given_exploration": ev1,
            "leakage_no_exploration": leak,
            "abs_leakage_over_abs_I": abs(leak) / max(abs(I_algebra), 1e-12),
            "rel_I": I_algebra / max(M["sbs"], 1e-12),
            "best_policy": min(M, key=lambda k: M[k]),
            "adaptive_gain_static_to_ucb": M["sb"] - M["ucb"],
            "coverage_tail": {k: dec[k]["cov_T"] for k in dec},
            "waste": {k: dec[k]["waste"] for k in dec},
            "age_at_T": {k: dec[k]["age_at_T"] for k in dec},
            "share_bias": c["share_bias"],
            "mass_ratio": c["mass_ratio"],
            "proto_best": min(c["M4a"], key=lambda k: c["M4a"][k]),
            "M4a_all_policies": c["M4a"],
            "vs_static_best_proto": c["vs_static"][min(c["vs_static"], key=lambda k: c["vs_static"][k]["delta"])],
        })

    # 跨库排序一致性（n=3，只作为线索，不作统计检验）
    def rank(key, get=None):
        v = [(r[key] if get is None else get(r)) for r in rows]
        return list(np.argsort(np.argsort(v)))

    out = {
        "label": "IDENTITY_AND_CROSS_DB_2026-11-24",
        "identity": "I = (value of evidence | exploration) − leakage；leakage = M(1,0) − M(0,0)",
        "rows": rows,
        "checks": {
            "R1_leakage_smaller_than_I": all(r["abs_leakage_over_abs_I"] < 0.35 for r in rows),
            "R2_leakage_sign_unstable": len({np.sign(r["leakage_no_exploration"]) for r in rows}) > 1,
            "R3_I_negative_all": all(r["I_algebra"] < 0 for r in rows),
            "identity_gap_zero": all(r["I_identity_gap"] < 1e-9 for r in rows),
        },
        "ordering_hint_n3": {
            "abs_I": rank("I_reported"),
            "share_bias_static": rank("share_bias", lambda r: r["share_bias"]["static"]),
            "mass_ratio_static": rank("mass_ratio", lambda r: r["mass_ratio"]["static"]),
            "note": "n=3，仅作方向线索：交互幅度与『无自适应预测器的系统偏差』同序",
        },
    }
    (HERE / "R24D_THEORY.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float),
                                           encoding="utf-8")
    for r in rows:
        print(f"{r['db']:11s} I={r['I_reported']:+.4f} ev1={r['value_of_evidence_given_exploration']:+.4f} "
              f"leak={r['leakage_no_exploration']:+.4f} ({100*r['abs_leakage_over_abs_I']:.0f}% of |I|) "
              f"relI={100*r['rel_I']:+.1f}%  best={r['best_policy']}  proto={r['proto_best']}")
    print(json.dumps(out["checks"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

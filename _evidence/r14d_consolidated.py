"""R14-D：四次运行（S0 / S3 / E3 / E3-as-coded）的合并稳健性表。

只读既有落盘结果，重新做**同一套**配对统计与同号计数，避免不同 Run 各自汇报口径不一。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))
import protocol as P  # noqa: E402

RUNS = {
    "S0_pre_registered": ROOT / "_runs" / "PB_S0_20261123",
    "S3_clip_dropped": ROOT / "_runs" / "EXP_E2_S3_20261124",
    "E3_rho_scaled": ROOT / "_runs" / "EXP_E3_RHO_20261124",
    "E1_dopt": ROOT / "_runs" / "EXP_E1_DOPT_20261124",
}
PAIRS = [("region1", "freq"), ("freq", "freq_matched"), ("region1", "dopt"),
         ("freq", "dopt"), ("freq_matched", "dopt")]


def load(run: Path) -> dict:
    d = json.loads((run / "per_subject.json").read_text(encoding="utf-8"))
    return {r["subject"]: r["aggregate"] for r in d}


def stat(A: dict, a: str, b: str, m: str, variant_b: str | None = None) -> dict:
    bb = variant_b or b
    d = np.array([A[s][a][m] - A[s][bb][m] for s in sorted(A)])
    st = P.paired_stats(d)
    nz = d[np.isfinite(d)]
    st["same_sign"] = f"{int((nz < 0).sum())}/{nz.size}"
    return st


def main() -> int:
    out = {}
    for name, run in RUNS.items():
        A = load(run)
        arms = sorted({k for s in A for k in A[s] if "|" not in k})
        out[name] = {
            "arms": arms,
            "absolute_M4a": {a: float(np.mean([A[s][a]["M4a"] for s in A])) for a in arms},
            "absolute_M4a_pool": {a: float(np.mean([A[s][a]["M4a_pool"] for s in A]))
                                  for a in arms},
            "absolute_M3": {a: float(np.mean([A[s][a]["M3"] for s in A])) for a in arms},
            "absolute_M1": {a: float(np.mean([A[s][a]["M1"] for s in A])) for a in arms},
            "pairs": {f"{a}-{b}": {m: stat(A, a, b, m)
                                   for m in ("M4a", "M3", "M1")}
                      for a, b in PAIRS if a in arms and b in arms},
        }
    # E3 的"照代码惩罚截距"变体：与主变体成对
    A3 = load(RUNS["E3_rho_scaled"])
    out["E3_rho_scaled"]["as_coded_vs_primary"] = {
        a: {
            "M4a_primary": float(np.mean([A3[s][a]["M4a"] for s in A3])),
            "M4a_as_coded": float(np.mean([A3[s][a + "|_as_coded"]["M4a"] for s in A3])),
            "delta": float(np.mean([A3[s][a + "|_as_coded"]["M4a"] - A3[s][a]["M4a"] for s in A3])),
        } for a in ("region1", "freq", "freq_matched", "dopt")}

    # 跨运行：同一臂的 M4a 变化（敏感性幅度）
    base = out["S0_pre_registered"]["absolute_M4a"]
    out["_shift_vs_S0"] = {
        name: {a: (v - base[a]) if a in base else None
               for a, v in out[name]["absolute_M4a"].items()}
        for name in RUNS if name != "S0_pre_registered"}

    p = ROOT / "_evidence" / "R14D_CONSOLIDATED.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{'run':<20}{'arm':<15}{'M4a':>9}{'M4a_pool':>10}{'M3':>9}{'M1(1e9)':>10}")
    for name in RUNS:
        for a in out[name]["arms"]:
            print(f"{name:<20}{a:<15}{out[name]['absolute_M4a'][a]:>9.4f}"
                  f"{out[name]['absolute_M4a_pool'][a]:>10.4f}"
                  f"{out[name]['absolute_M3'][a]:>9.4f}"
                  f"{out[name]['absolute_M1'][a]/1e9:>10.3f}")
    print("\n关键配对（M4a）:")
    for name in RUNS:
        for k, v in out[name]["pairs"].items():
            s = v["M4a"]
            print(f"  {name:<20} {k:<24} Δ={s['mean']:+.5f} "
                  f"CI=[{s['ci_lo']:+.5f},{s['ci_hi']:+.5f}] {s['same_sign']}")
    print("\nas-coded vs primary:")
    for a, v in out["E3_rho_scaled"]["as_coded_vs_primary"].items():
        print(f"  {a:<15} primary={v['M4a_primary']:.4f} as_coded={v['M4a_as_coded']:.4f} "
              f"Δ={v['delta']:+.4f}")
    print("\nWROTE", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())

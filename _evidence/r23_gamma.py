"""R23F：TRD（尾部导向解码）的 γ 上限诊断。

R23C 里 γ 由训练侧内层二折选出，22 折全部落在网格上界 1.4（边界解），
因此 0.1524 只能算"该网格下的结果"，不能算 TRD 的潜力。
本脚本给出**测试侧 oracle γ 曲线**（每折用该受试者的真值挑最优 γ），
仅用于判断"即使 γ 选得完美，还有多少空间"——不参与任何选择，也不进入主结果。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r23_lib as L      # noqa: E402

GRID = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6)


def main() -> int:
    t0 = time.time()
    act, region_pos, ns, na, rc = L.geom()
    _ = L.mass_data()
    stats = [L.accum_subject(s, act, region_pos) for s in range(ns)]
    curve = np.zeros((ns, len(GRID)))
    base = np.zeros(ns)
    for s in range(ns):
        tot = L.merge([stats[t] for t in range(ns) if t != s])
        recs = L.recs_cached(s, region_pos)
        n1 = L.top_nodes(tot, region_pos, 1)
        a1, b1 = L.fit_affine_subset(tot, region_pos, n1)
        Rt_by, Rh_by = {}, {}
        for j, Rt, X in recs:
            Rh = np.repeat(b1[:, None], Rt.shape[1], axis=1)
            for r in range(18):
                Rh[r] = np.maximum(a1[r] * X[np.asarray(n1[r], int), :].sum(0) + b1[r], 0.0)
            Rt_by[j] = Rt; Rh_by[j] = Rh
        base[s] = L._score(Rt_by, Rh_by)["M4a"]
        for i, g in enumerate(GRID):
            Rh2 = {j: b1[:, None] + g * (Rh - b1[:, None]) for j, Rh in Rh_by.items()}
            curve[s, i] = L._score(Rt_by, Rh2)["M4a"]
        print(f"  [fold {s:2d}] base={base[s]:.4f} " +
              " ".join(f"g{g}:{curve[s,i]:.4f}" for i, g in enumerate(GRID)), flush=True)
    mu = curve.mean(0)
    best_i = int(np.argmin(mu))
    out = {"label": "DIAGNOSTIC_ONLY_ORACLE_GAMMA",
           "warning": "oracle：每折用测试受试者真值挑 γ，仅上限诊断，不参与任何选择",
           "grid": list(GRID),
           "mean_M4a_by_gamma": [float(v) for v in mu],
           "best_gamma_mean": GRID[best_i],
           "best_mean_M4a": float(mu[best_i]),
           "base_M4a": float(base.mean()),
           "max_possible_gain_rel": float((base.mean() - mu[best_i]) / base.mean()),
           "per_fold_argmin_gamma": [GRID[int(np.argmin(curve[s]))] for s in range(ns)],
           "runtime_s": round(time.time() - t0, 1)}
    Path(HERE / "R23F_GAMMA.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n均值曲线:", {g: round(v, 4) for g, v in zip(GRID, mu)})
    print(f"oracle 最优 γ={GRID[best_i]} M4a={mu[best_i]:.4f} "
          f"(base {base.mean():.4f}, 上限增益 {100*out['max_possible_gain_rel']:.1f}%)")
    print(f"[done] {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

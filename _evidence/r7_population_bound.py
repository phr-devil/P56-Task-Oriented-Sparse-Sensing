"""R7 定向复算：CVaR 的统计总体对"理想化失明上界"的影响（纯描述性，零拟合）

背景：R6 的 0.2837 是在 FRAME_POOLED 口径下算的。Z-8 把主定义改为 ACTIVITY_EQUAL，
      于是必须回答：换总体后这个上界是否量级不变？若变化很大，则 R6 引用值需作废。

本脚本不重建、不选布局、不拟合；只读 presRaw 计算区域占比 CS，再对两种总体各算一次。
"失明上界"= 假设该区完全无节点、重建读作 0，则 ℓ_r(t)=CS_r(t)。

输出：_evidence/R7_POPULATION_BOUND_2026-11-23.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "p_b"))
import protocol as P  # noqa: E402

MAT = ROOT / "_DATA_STAGING" / "D1_ZENODO_4607289" / "dataset.mat"


def main() -> int:
    f = h5py.File(MAT, "r")
    g = f["dataset"]

    def arr(ref):
        return np.array(f[ref])

    blk = arr(g["iColRegion"][0, 0])
    regs = []
    for k in range(18):
        v = blk[k, 0]
        v = arr(v) if not isinstance(v, np.ndarray) else v
        regs.append(np.sort(np.atleast_1d(np.asarray(v)).astype(int).ravel()))
    X0 = arr(g["presRaw"][0, 0])                       # h5py 视图为 (725, N)
    act0 = np.where(~np.all(X0 == -1, axis=1))[0]
    raw2pos = {int(c) + 1: p for p, c in enumerate(act0)}
    region_pos = [np.array([raw2pos[int(c)] for c in regs[k]]) for k in range(18)]

    e_subj, p_subj = [], []
    e_region = np.full((22, 18), np.nan)
    p_region = np.full((22, 18), np.nan)
    n_zero = 0
    n_frames = 0

    for i in range(22):
        by_act = {}
        pool = [[] for _ in range(18)]
        for j in range(21):
            X = arr(g["presRaw"][i, j]).astype(np.float64)
            Xa = X[~np.all(X == -1, axis=1)]
            n_frames += Xa.shape[1]
            R = P.region_mass(Xa, region_pos)          # 与协议同一算子（负值截断）
            tot = R.sum(axis=0)
            ok = tot > 0
            n_zero += int((~ok).sum())
            if not ok.any():
                continue
            cs = R[:, ok] / tot[ok]                    # (18,T_a)
            by_act[j] = cs
            for k in range(18):
                pool[k].append(cs[k])
        # ACTIVITY_EQUAL（Z-8 主）
        acteq = P.cvar_region_activity({j: cs for j, cs in by_act.items()})
        e_subj.append(acteq["primary"])
        e_region[i] = [np.nan if v is None else v for v in acteq["per_region"]]
        # FRAME_POOLED（Z-8 敏感性）
        cs_pool = np.vstack([np.concatenate(pool[k]) for k in range(18)])
        pp = P.cvar_pooled(cs_pool)
        p_subj.append(pp["primary"])
        p_region[i] = [np.nan if v is None else v for v in pp["per_region"]]
    f.close()

    e = np.array(e_subj, dtype=float)
    q = np.array(p_subj, dtype=float)
    d = e - q
    mdd_e = float(2.80 * np.nanstd(e, ddof=1) / np.sqrt(e.size))
    mdd_p = float(2.80 * np.nanstd(q, ddof=1) / np.sqrt(q.size))

    out = {
        "note": "纯描述性；无重建、无布局选择、无拟合。'失明上界'假设某区完全无节点且重建读作 0，"
                "是理想化上界，不等于真实实验效应。",
        "frames_total": int(n_frames),
        "frames_zero_truth_removed": int(n_zero),
        "cvar_definition": "strict_top_k (k=(n+9)//10)",
        "population_primary": "ACTIVITY_EQUAL",
        "population_sensitivity": "FRAME_POOLED",
        "per_subject_activity_equal": [float(v) for v in e],
        "per_subject_frame_pooled": [float(v) for v in q],
        "per_region_activity_equal": [float(v) for v in np.nanmean(e_region, axis=0)],
        "per_region_frame_pooled": [float(v) for v in np.nanmean(p_region, axis=0)],
        "summary": {
            "activity_equal_mean": float(np.nanmean(e)),
            "activity_equal_sd": float(np.nanstd(e, ddof=1)),
            "frame_pooled_mean": float(np.nanmean(q)),
            "frame_pooled_sd": float(np.nanstd(q, ddof=1)),
            "paired_diff_mean": float(np.nanmean(d)),
            "paired_diff_sd": float(np.nanstd(d, ddof=1)),
            "ratio_pooled_over_acteq": float(np.nanmean(q) / np.nanmean(e)),
            "mdd_activity_equal": mdd_e,
            "mdd_frame_pooled": mdd_p,
            "sign_agreement_per_subject": float((np.sign(e) == np.sign(q)).mean()),
        },
    }
    (HERE / "R7_POPULATION_BOUND_2026-11-23.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    s = out["summary"]
    print(f"frames={n_frames}  zero-truth removed={n_zero} ({n_zero/max(n_frames,1):.4%})")
    print(f"\nACTIVITY_EQUAL(主) = {s['activity_equal_mean']:.4f} ± {s['activity_equal_sd']:.4f}"
          f"   MDD≈{s['mdd_activity_equal']:.4f}")
    print(f"FRAME_POOLED(敏)   = {s['frame_pooled_mean']:.4f} ± {s['frame_pooled_sd']:.4f}"
          f"   MDD≈{s['mdd_frame_pooled']:.4f}")
    print(f"paired E−P = {s['paired_diff_mean']:+.4f} ± {s['paired_diff_sd']:.4f}"
          f"   ratio P/E = {s['ratio_pooled_over_acteq']:.3f}")
    print(f"per-subject 符号一致率 = {s['sign_agreement_per_subject']:.3f}")
    print("\nWROTE _evidence/R7_POPULATION_BOUND_2026-11-23.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

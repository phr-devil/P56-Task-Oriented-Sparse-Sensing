"""R6 定向复算：CVaR 严格序位定义 vs 旧阈值定义（纯描述性，零拟合、零布局选择）

目的：R5 的"失明代价"数字是用旧阈值定义算的。既然该定义已判定为错（并列值稀释），
      必须用新定义重算，并量化两者差距，否则 STATE/RESEARCH_RECORD 中引用的数字不可用。

本脚本**不做任何重建、不做任何布局优化、不做任何拟合**；只读取 presRaw 并计算区域占比。
输出：_evidence/R6_CVAR_RECALC_2026-11-23.json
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

    # --- 18 区（权威 iColRegion，1-based 列号）→ 有效列中的位置索引 ---
    blk = arr(g["iColRegion"][0, 0])
    regs = []
    for k in range(18):
        v = blk[k, 0]
        v = arr(v) if not isinstance(v, np.ndarray) else v
        regs.append(np.sort(np.atleast_1d(np.asarray(v)).astype(int).ravel()))
    X0 = arr(g["presRaw"][0, 0])
    act0 = np.where(~np.all(X0 == -1, axis=1))[0]
    raw2pos = {int(c) + 1: p for p, c in enumerate(act0)}
    region_pos = [np.array([raw2pos[int(c)] for c in regs[k]]) for k in range(18)]

    # --- 每 (受试者, 区域) 汇集跨活动的 CS 值（与 B 的 L1 一致：受试者级池化）---
    per = [[[] for _ in range(18)] for _ in range(22)]
    n_frames = np.zeros(22, dtype=int)
    zero_frames = 0
    total_frames = 0
    for i in range(22):
        for j in range(21):
            X = arr(g["presRaw"][i, j])
            Xa = X[~np.all(X == -1, axis=1)]
            total_frames += Xa.shape[1]
            R = np.vstack([Xa[idx, :].sum(axis=0) for idx in region_pos])
            tot = R.sum(axis=0)
            ok = tot > 0
            zero_frames += int((~ok).sum())
            if not ok.any():
                continue
            cs = R[:, ok] / tot[ok]
            n_frames[i] += int(ok.sum())
            for k in range(18):
                per[i][k].append(cs[k])
    f.close()

    strict = np.full((22, 18), np.nan)
    legacy = np.full((22, 18), np.nan)
    tail_frac_legacy = np.full((22, 18), np.nan)

    for i in range(22):
        for k in range(18):
            a = np.concatenate(per[i][k]) if per[i][k] else np.array([])
            if a.size == 0:
                continue
            strict[i, k] = P.cvar_tail(a)
            legacy[i, k] = P.cvar_quantile_threshold_DEPRECATED(a)
            q = np.quantile(a, P.CVAR_ALPHA, method="linear")
            tail_frac_legacy[i, k] = float((a >= q).mean())

    subj_strict = np.nanmean(strict, axis=1)
    subj_legacy = np.nanmean(legacy, axis=1)
    sd = float(np.nanstd(subj_strict, ddof=1))
    mdd = float(2.80 * sd / np.sqrt(22))

    out = {
        "note": "纯描述性；无重建、无布局选择、无拟合。数值为'某区完全失明'的损失，"
                "是理想化上界，不等于真实实验效应。",
        "frames_total": int(total_frames),
        "frames_zero_removed": int(zero_frames),
        "cvar_definition": "strict_top_k: k=ceil(n/10)，整数运算",
        "per_region_mean_cvar90_strict": [float(np.nanmean(strict[:, k])) for k in range(18)],
        "per_region_mean_cvar90_legacy": [float(np.nanmean(legacy[:, k])) for k in range(18)],
        "per_region_legacy_tail_fraction": [float(np.nanmean(tail_frac_legacy[:, k])) for k in range(18)],
        "per_subject_strict": [float(v) for v in subj_strict],
        "per_subject_legacy": [float(v) for v in subj_legacy],
        "summary": {
            "strict_mean": float(np.nanmean(subj_strict)),
            "strict_sd": sd,
            "legacy_mean": float(np.nanmean(subj_legacy)),
            "legacy_sd": float(np.nanstd(subj_legacy, ddof=1)),
            "mdd_approx": mdd,
            "ratio_legacy_over_strict": float(np.nanmean(subj_legacy) / np.nanmean(subj_strict)),
        },
    }
    (HERE / "R6_CVAR_RECALC_2026-11-23.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"frames total={total_frames}  zero-removed={zero_frames} "
          f"({zero_frames/max(total_frames,1):.4%})")
    print(f"\n{'区':>3} {'sensels':>7} {'strict':>8} {'legacy':>8} {'旧尾部占比':>10}")
    for k in range(18):
        print(f"{k:3d} {len(regs[k]):7d} {out['per_region_mean_cvar90_strict'][k]:8.4f} "
              f"{out['per_region_mean_cvar90_legacy'][k]:8.4f} "
              f"{out['per_region_legacy_tail_fraction'][k]:10.3f}")
    s = out["summary"]
    print(f"\n每受试者 18 区等权失明损失：strict={s['strict_mean']:.4f}±{s['strict_sd']:.4f}"
          f"  legacy={s['legacy_mean']:.4f}±{s['legacy_sd']:.4f}"
          f"  ratio={s['ratio_legacy_over_strict']:.3f}")
    print(f"MDD(n=22, strict)≈{s['mdd_approx']:.4f}")
    print("\nWROTE _evidence/R6_CVAR_RECALC_2026-11-23.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

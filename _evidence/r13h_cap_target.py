"""R13-H：S1/S3 对**目标**的影响面（只读，无拟合）。

S1 = 不截断上限；S3 = 剔除触顶帧。两者都会改变"真值份额"本身。
本脚本只回答：在触顶帧上，截断把 18 区份额改变了多少（L1 与最大逐区偏移），
以及这些帧在活动/区域上的分布。**不触及任何预测，也不产生任何指标。**
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))
import protocol as P  # noqa: E402

f = h5py.File(ROOT / "_DATA_STAGING" / "D1_ZENODO_4607289" / "dataset.mat", "r")
g = f["dataset"]
ns, na = g["presRaw"].shape
blk = np.array(f[g["iColRegion"][0, 0]])
regions = []
for k in range(blk.shape[0]):
    v = blk[k, 0]
    v = np.array(f[v]).ravel() if (not isinstance(v, np.ndarray) or v.dtype == object) else np.atleast_1d(v)
    regions.append(np.sort(np.atleast_1d(np.array(v)).astype(int).ravel()))
x0 = np.array(f[g["presRaw"][0, 0]])
act = np.where(~np.all(x0 == -1, axis=1))[0]
raw2pos = {int(c) + 1: p for p, c in enumerate(act)}
region_pos = [np.array([raw2pos[int(c)] for c in r]) for r in regions]

l1s, maxreg = [], []
per_rec = []
region_shift = np.zeros(18)
for i in range(ns):
    for j in range(na):
        x = np.array(f[g["presRaw"][i, j]], dtype=np.float32)[act]
        clip = (x >= P.CAP_KPA).any(axis=0)          # 只在这些帧上比较
        if not clip.any():
            continue
        xc = np.minimum(x, P.CAP_KPA)
        R, Rc = P.region_mass(x, region_pos), P.region_mass(xc, region_pos)
        tot, totc = R.sum(0), Rc.sum(0)
        ok = clip & (tot > 0) & (totc > 0)
        if not ok.any():
            continue
        cs, csc = R[:, ok] / tot[ok], Rc[:, ok] / totc[ok]
        d = np.abs(cs - csc)
        l1s.append(d.sum(0))
        maxreg.append(d.max(0))
        per_rec.append({"s": i, "a": j, "n_clip_frames": int(ok.sum()),
                        "mean_l1": float(d.sum(0).mean()),
                        "max_l1": float(d.sum(0).max())})
        region_shift += d.sum(1)
    print("  subj", i, flush=True)
f.close()

l1 = np.concatenate(l1s); mr = np.concatenate(maxreg)
alltot = sum(r["n_clip_frames"] for r in per_rec)
scan = {
    "n_clipped_frames": int(l1.size),
    "n_records": len(per_rec),
    "target_share_L1_in_clipped_frames": {
        "mean": float(l1.mean()), "median": float(np.median(l1)),
        "p90": float(np.quantile(l1, 0.9)), "max": float(l1.max()),
        "frac_gt_0.05": float((l1 > 0.05).mean()),
        "frac_gt_0.10": float((l1 > 0.10).mean()),
    },
    "target_max_region_shift": {"mean": float(mr.mean()), "p90": float(np.quantile(mr, 0.9)),
                                "max": float(mr.max())},
    "total_frames": 324747,
    "share_of_frames": float(l1.size / 324747),
    "n_clipped_frames_in_data": 8114,
    "region_shift_share": (region_shift / max(region_shift.sum(), 1e-12)).tolist(),
    "worst_records": sorted(per_rec, key=lambda r: -r["mean_l1"])[:5],
    "note": ("只改**真值份额**的度量：截断后重新归一化，故 L1 = Σ_r|CS−CS_capped|。"
             "这些帧只占 2.5%，且 S1 还会同时改变输入——本表只覆盖目标侧，不覆盖输入侧。"),
}
p = Path(__file__).resolve().parent / "R13H_CAP_TARGET.json"
p.write_text(json.dumps(scan, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in scan.items() if k != "worst_records"}, ensure_ascii=False, indent=1))
print("WROTE", p)

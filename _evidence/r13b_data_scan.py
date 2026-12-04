"""R13-B：真实数据只读扫描（无拟合、无模型求解）。

Q1  M1 分母 p95 是否逐折恒为 0（用"非零元占比 < 5%"的精确等价判据）
Q2  517.11 kPa 上限的影响面（帧/质量/尾部构成上界）
Q3  热度口径与上限对**选点**的影响（ACT-EQ vs 帧加权；含/不含触顶帧；float32/float64）
Q4  区域几何与"热度-质心距离"可分离性（D 臂设计前的能力评估）

补充：k=18 边界处的**并列/近并列**程度——决定选点对数值噪声是否稳定。
产物：R13B_DATA_SCAN.json + r13b_cache.npz（一阶矩缓存，便于复算）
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

MAT = ROOT / "_DATA_STAGING" / "D1_ZENODO_4607289" / "dataset.mat"
CAP = P.CAP_KPA
CACHE = Path(__file__).resolve().parent / "r13b_cache_v2.npz"

f = h5py.File(MAT, "r")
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
assert sum(len(r) for r in region_pos) == 361

sc = np.array(f["senselCol"]).T
raw2rc = {}
for r in range(sc.shape[0]):
    for c in range(sc.shape[1]):
        raw2rc[int(sc[r, c])] = (r, c)
grid_rc = np.array([raw2rc[int(c) + 1] for c in act], dtype=float)

if CACHE.exists():
    z = np.load(CACHE)
    rec = {k: z[k] for k in z.files}
    print("cache hit", CACHE)
else:
    keys = ["N", "N_unclip", "n_nonzero_vals", "n_clip_frames", "n_over_vals",
            "mass_total", "mass_clip_frames", "mass_above_cap_after", "max_kpa",
            "sum_cap", "sum_uncap", "mean_cap", "mean_uncap", "mean_cap32",
            "sq_cap", "n_pos_cap"]
    acc = {k: [] for k in keys}
    for i in range(ns):
        for j in range(na):
            x = np.array(f[g["presRaw"][i, j]], dtype=np.float32)[act]
            xc = np.minimum(x, CAP)
            over = x >= CAP
            clip_frame = over.any(axis=0)
            R = P.region_mass(x, region_pos)
            Rc = P.region_mass(xc, region_pos)
            acc["N"].append(x.shape[1])
            acc["N_unclip"].append(int((~clip_frame).sum()))
            acc["n_nonzero_vals"].append(int((x > 0).sum()))
            acc["n_clip_frames"].append(int(clip_frame.sum()))
            acc["n_over_vals"].append(int(over.sum()))
            acc["mass_total"].append(float(R.sum()))
            acc["mass_clip_frames"].append(float(R[:, clip_frame].sum()))
            acc["mass_above_cap_after"].append(float((R - Rc).sum()))
            acc["max_kpa"].append(float(x.max()))
            acc["sum_cap"].append(xc.sum(axis=1, dtype=np.float64))
            acc["sum_uncap"].append(x.sum(axis=1, dtype=np.float64))
            acc["mean_cap"].append(xc.mean(axis=1, dtype=np.float64))
            acc["mean_uncap"].append(x.mean(axis=1, dtype=np.float64))
            acc["mean_cap32"].append(np.maximum(xc, 0).mean(axis=1))   # 与 protocol 同 dtype
            acc["sq_cap"].append((xc.astype(np.float64) ** 2).sum(axis=1))   # Σ_t y²（Gram 对角）
            acc["n_pos_cap"].append((xc > 0).sum(axis=1))
        print(f"  subject {i} done", flush=True)
    f.close()
    rec = {k: np.asarray(v) for k, v in acc.items()}
    rec["record_subject"] = np.repeat(np.arange(ns), na)
    np.savez_compressed(CACHE, **rec)

subj_of = rec["record_subject"]
N = rec["N"].astype(np.int64)
scan: dict = {"cap_kpa": CAP, "n_records": int(N.size),
              "n_frames_total": int(N.sum()),
              "n_values_total": int(N.sum()) * 361,
              "n_nonzero_values": int(rec["n_nonzero_vals"].sum()),
              "max_kpa": float(rec["max_kpa"].max())}
scan["frac_nonzero_values"] = scan["n_nonzero_values"] / scan["n_values_total"]

# ---------------- Q1 ----------------
q1 = []
for s_star in range(ns):
    m = subj_of != s_star
    nv = int(N[m].sum()) * 361
    nz = int(rec["n_nonzero_vals"][m].sum())
    q1.append({"held_out": s_star, "n_values": nv, "n_nonzero": nz,
               "frac_nonzero": nz / nv, "p95_is_zero": (1 - nz / nv) >= 0.95})
scan["Q1_p95_per_fold"] = q1
scan["Q1_all_folds_p95_zero"] = all(t["p95_is_zero"] for t in q1)
scan["Q1_frac_nonzero_range"] = [min(t["frac_nonzero"] for t in q1),
                                 max(t["frac_nonzero"] for t in q1)]

# ---------------- Q2 ----------------
cf = int(rec["n_clip_frames"].sum())
mt = float(rec["mass_total"].sum())
scan["Q2"] = {
    "n_clip_frames": cf, "frac_clip_frames": cf / scan["n_frames_total"],
    "n_records_with_clip": int((rec["n_clip_frames"] > 0).sum()),
    "n_over_values": int(rec["n_over_vals"].sum()),
    "frac_over_values": int(rec["n_over_vals"].sum()) / scan["n_values_total"],
    "frac_mass_in_clip_frames": float(rec["mass_clip_frames"].sum()) / mt,
    "frac_mass_lost_by_cap": float(rec["mass_above_cap_after"].sum()) / mt,
    "max_tail_share_from_clip_frames": min(1.0, (cf / scan["n_frames_total"]) / 0.10),
    "n_records_with_zero_unclipped": int((rec["N_unclip"] == 0).sum()),
    "min_unclipped_frames_in_record": int(rec["N_unclip"].min()),
}

# ---------------- Q3 ----------------
def px(v, mode, m):
    """按 protocol 定义在受试者子集 m 上重算热度（不归一化）。"""
    if mode == "ACT":
        return rec["mean_cap"][m].mean(axis=0)
    if mode == "ACT32":
        return rec["mean_cap32"][m].mean(axis=0)
    if mode == "ACT_UNC":
        return rec["mean_uncap"][m].mean(axis=0)
    if mode == "FW":
        return rec["sum_cap"][m].sum(axis=0) / N[m].sum()
    if mode == "FW_UNC":
        return rec["sum_uncap"][m].sum(axis=0) / rec["N_unclip"][m].sum()
    raise ValueError(mode)


saved = json.loads((ROOT / "_runs" / "PB_S0_20261123" / "folds.json").read_text(encoding="utf-8"))
q3 = []
for s_star in range(ns):
    m = subj_of != s_star
    L = {}
    for mode in ("ACT", "ACT32", "ACT_UNC", "FW", "FW_UNC"):
        h = px(None, mode, m)
        L[mode] = np.sort(P.layout_freq(h / h.mean()))
    base = np.sort(np.array(saved[s_star]["layouts"]["freq"]))
    fw_saved = np.sort(np.array(saved[s_star]["layouts_frame_weighted"]["freq"]))
    ov = lambda A, B: len(set(A.tolist()) & set(B.tolist()))
    q3.append({
        "held_out": s_star,
        "overlap_ACT_vs_saved": ov(L["ACT"], base),
        "overlap_ACT32_vs_saved": ov(L["ACT32"], base),
        "overlap_FW_vs_savedFW": ov(L["FW"], fw_saved),
        "jac_ACT_vs_FW": P.layout_jaccard(L["ACT"], L["FW"]),
        "jac_ACT_vs_ACT_UNC": P.layout_jaccard(L["ACT"], L["ACT_UNC"]),
        "jac_FW_vs_FW_UNC": P.layout_jaccard(L["FW"], L["FW_UNC"]),
        "jac_ACT32_vs_ACT": P.layout_jaccard(L["ACT32"], L["ACT"]),
    })
scan["Q3_per_fold"] = q3
arr = lambda key: np.array([r[key] for r in q3], dtype=float)
scan["Q3_summary"] = {
    "overlap_ACT_vs_saved_min": int(arr("overlap_ACT_vs_saved").min()),
    "overlap_ACT_vs_saved_mean": float(arr("overlap_ACT_vs_saved").mean()),
    "overlap_ACT32_vs_saved_min": int(arr("overlap_ACT32_vs_saved").min()),
    "exact_reproduce_all_folds": bool((arr("overlap_ACT_vs_saved") == 18).all()),
    "jac_ACT_vs_FW_mean": float(arr("jac_ACT_vs_FW").mean()),
    "jac_ACT_vs_FW_min": float(arr("jac_ACT_vs_FW").min()),
    "jac_ACT_vs_ACT_UNC_mean": float(arr("jac_ACT_vs_ACT_UNC").mean()),
    "jac_ACT_vs_ACT_UNC_min": float(arr("jac_ACT_vs_ACT_UNC").min()),
    "jac_ACT32_vs_ACT_mean": float(arr("jac_ACT32_vs_ACT").mean()),
}

# ---------------- Q5：k=18 边界并列程度 ----------------
gap = []
for s_star in range(ns):
    m = subj_of != s_star
    h = np.sort(px(None, "ACT", m))[::-1]
    gap.append({"held_out": s_star,
                "h18": float(h[17]), "h19": float(h[18]), "h1": float(h[0]),
                "rel_gap_18_19": float((h[17] - h[18]) / max(h[17], 1e-12)),
                "n_within_1pct_of_h18": int((h >= 0.99 * h[17]).sum()),
                "n_zero_hotness": int((h <= 0).sum())})
scan["Q5_k_boundary"] = gap
scan["Q5_summary"] = {
    "rel_gap_18_19_min": min(g["rel_gap_18_19"] for g in gap),
    "rel_gap_18_19_median": float(np.median([g["rel_gap_18_19"] for g in gap])),
    "n_within_1pct_of_h18_max": max(g["n_within_1pct_of_h18"] for g in gap),
    "h18_min": min(g["h18"] for g in gap), "h18_max": max(g["h18"] for g in gap),
    "n_zero_hotness_max": max(g["n_zero_hotness"] for g in gap),
}

# ---------------- Q4：区域几何 ----------------
mean_all = rec["mean_cap"].mean(axis=0)
feas = []
for r, idx in enumerate(region_pos):
    h = mean_all[idx]
    pts = grid_rc[idx]
    w = np.maximum(h, 0)
    cen = (pts * w[:, None]).sum(0) / w.sum() if w.sum() > 0 else pts.mean(0)
    d_cen = np.sqrt(((pts - cen) ** 2).sum(1))
    rk = lambda a: np.argsort(np.argsort(a)).astype(float)
    rho = (float(np.corrcoef(rk(h), rk(d_cen))[0, 1])
           if idx.size >= 5 and np.ptp(h) > 0 else float("nan"))
    dd = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    feas.append({"region": r, "size": int(idx.size),
                 "spearman_hotness_vs_dist_to_centroid": rho,
                 "diameter_grid": float(dd.max()),
                 "hot_top2_frac": float(np.sort(h)[-min(2 * idx.size, idx.size):].sum() / max(h.sum(), 1e-12))})
scan["Q4_region_geometry"] = feas
scan["grid_note"] = "距离单位为 senselCol 行列索引单位；均匀 pitch 假设下与 mm 成正比（未做 mm 标定）"

p = Path(__file__).resolve().parent / "R13B_DATA_SCAN.json"
p.write_text(json.dumps(scan, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n=== SUMMARY ===")
print(json.dumps({k: v for k, v in scan.items()
                  if k not in ("Q1_p95_per_fold", "Q3_per_fold", "Q4_region_geometry", "Q5_k_boundary")},
                 ensure_ascii=False, indent=2))
print("\nWROTE", p)

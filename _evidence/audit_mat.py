"""P-A 只读数据验收审计 (H6A-GLOVE / R4)

只读 dataset.mat，不写回、不拟合、不训练。
输出: _evidence/AUDIT_MAT_<date>.json + 标准输出摘要

审计项:
  A 结构/维度/记录数/受试者分布
  B 有效掩码 (361) 与 -1 静态性
  C iColRegion 区域定义与一致性
  D 压力饱和 / 超量程 / 截断平台
  E senselCol 权威映射 vs 图像推导公式
"""
import h5py, numpy as np, json, sys, collections

PATH = "_DATA_STAGING/D1_ZENODO_4607289/dataset.mat"
OUT = "_evidence/AUDIT_MAT_2026-11-23.json"

f = h5py.File(PATH, "r")
g = f["dataset"]
NS, NA = g["presRaw"].shape  # h5py: (subject, activity)

def arr(ref):
    return np.array(f[ref])

def txt(ref):
    a = arr(ref)
    return "".join(chr(c) for c in a.ravel()) if a.dtype.kind == "u" else str(a)

res = collections.OrderedDict()
res["file_header"] = open(PATH, "rb").read(116).decode("latin-1").strip("\x00")
res["h5py_root_keys"] = list(f.keys())
res["dataset_group_fields"] = list(g.keys())
res["n_subjects"], res["n_activities"] = NS, NA
res["tasks"] = [txt(g["task"][0, j]) for j in range(NA)]
res["subject_sex"] = [txt(g["subjectSex"][i, 0]) for i in range(NS)]

# ---------- A/B/D: 逐记录扫描 ----------
N_list, gap_counts, active_counts = [], [], []
neg1_in_active = []          # 每条记录里"有效列上出现 -1"的次数
nan_cnt = inf_cnt = 0
rec_max, rec_p999 = [], []
n_ge_517, n_gt_600, n_gt_700 = 0, 0, 0
frames_ge_517 = 0
total_frames = 0
saturated_frame_frac = []     # 每条记录中"至少一个 sensel >= 517"的帧占比
max_hist = []
per_record = []

SAT = 517.0  # 0-75 psi 满量程 (二手文献值), 仅作参照线

for i in range(NS):
    for j in range(NA):
        X = arr(g["presRaw"][i, j]).astype(np.float64)   # (725, N)
        n = X.shape[1]
        N_list.append(n); total_frames += n
        is_neg1 = (X == -1.0)
        gap_cols = np.all(is_neg1, axis=1)
        act = ~gap_cols
        gap_counts.append(int(gap_cols.sum())); active_counts.append(int(act.sum()))
        # -1 是否出现在有效列上 (动态丢点)
        bad = int(is_neg1[act].sum())
        neg1_in_active.append(bad)
        nan_cnt += int(np.isnan(X).sum()); inf_cnt += int(np.isinf(X).sum())
        Xa = X[act]
        mx = float(np.nanmax(Xa)) if Xa.size else float("nan")
        p999 = float(np.nanpercentile(Xa, 99.9)) if Xa.size else float("nan")
        rec_max.append(mx); rec_p999.append(p999)
        n_ge_517 += int((Xa >= SAT).sum()); n_gt_600 += int((Xa > 600).sum()); n_gt_700 += int((Xa > 700).sum())
        frame_has = np.any(Xa >= SAT, axis=0)
        frames_ge_517 += int(frame_has.sum())
        saturated_frame_frac.append(float(frame_has.mean()))
        per_record.append({"s": i, "a": j, "N": n, "gap": int(gap_cols.sum()),
                           "act": int(act.sum()), "neg1_on_active": bad,
                           "max": round(mx, 3), "p999": round(p999, 3),
                           "frac_frames_ge517": round(float(frame_has.mean()), 4)})

res["A_records"] = {
    "n_records_present": int(NS * NA),
    "N_min": int(min(N_list)), "N_max": int(max(N_list)),
    "N_median": float(np.median(N_list)), "N_mean": round(float(np.mean(N_list)), 2),
    "N_unique_values": len(set(N_list)),
    "total_frames": total_frames,
    "gap_cols_per_record_unique": sorted(set(gap_counts)),
    "active_cols_per_record_unique": sorted(set(active_counts)),
    "sex_counts": {k: v for k, v in collections.Counter(res["subject_sex"]).items()},
}
res["B_mask"] = {
    "neg1_on_active_total": int(sum(neg1_in_active)),
    "records_with_neg1_on_active": int(sum(1 for b in neg1_in_active if b > 0)),
    "nan_total": nan_cnt, "inf_total": inf_cnt,
    "gap_is_all_neg1_every_frame": bool(all(c in (364,) for c in gap_counts)),
}
res["D_saturation"] = {
    "reference_line_kPa": SAT,
    "global_max": round(max(rec_max), 3),
    "global_min_of_record_max": round(min(rec_max), 3),
    "records_max_above_517": int(sum(1 for m in rec_max if m > SAT)),
    "records_max_above_600": int(sum(1 for m in rec_max if m > 600)),
    "records_max_above_700": int(sum(1 for m in rec_max if m > 700)),
    "n_values_ge_517": n_ge_517,
    "n_values_gt_600": n_gt_600,
    "n_values_gt_700": n_gt_700,
    "frames_any_ge_517": frames_ge_517,
    "frames_total": total_frames,
    "frac_frames_any_ge_517": round(frames_ge_517 / max(total_frames, 1), 5),
    "per_record_frac_frames_ge517_summary": {
        "min": round(min(saturated_frame_frac), 4), "median": round(float(np.median(saturated_frame_frac)), 4),
        "max": round(max(saturated_frame_frac), 4),
        "records_with_any": int(sum(1 for s in saturated_frame_frac if s > 0)),
    },
    "per_record": per_record,
}

# ---------- C: iColRegion ----------
def deref_cell(x):
    """iColRegion 元素可能是 Reference 或 ndarray"""
    if isinstance(x, h5py.h5r.Reference):
        return arr(x).ravel()
    if isinstance(x, np.ndarray) and x.dtype == object:
        if x.size == 1 and isinstance(x.ravel()[0], h5py.h5r.Reference):
            return arr(x.ravel()[0]).ravel()
    return np.atleast_1d(np.array(x)).ravel()

reg_sets = []
for i in range(NS):
    for j in range(NA):
        cell = g["iColRegion"][i, j]
        blk = arr(cell)                       # (18,1) object
        sets = []
        for k in range(blk.shape[0]):
            v = blk[k, 0]
            try:
                vv = deref_cell(v)
            except Exception:
                vv = np.array([v])
            sets.append(np.sort(vv.astype(np.int64)))
        reg_sets.append(tuple(tuple(s.tolist()) for s in sets))

uniq = {s: reg_sets.count(s) for s in set(reg_sets)}
biggest = max(uniq.items(), key=lambda kv: kv[1])
regions = [list(map(int, r)) for r in biggest[0]]
allidx = np.concatenate([np.array(r) for r in regions])
res["C_regions"] = {
    "distinct_iColRegion_definitions_across_462_records": len(uniq),
    "most_common_definition_count": biggest[1],
    "n_regions": len(regions),
    "region_sizes": [len(r) for r in regions],
    "region_sizes_sum": int(len(allidx)),
    "min_index": int(allidx.min()), "max_index": int(allidx.max()),
    "n_unique_indices": int(len(np.unique(allidx))),
    "indexing_convention": "1-based (MATLAB)" if allidx.min() == 1 else "0-based",
    "regions": regions,
}

# ---------- E: senselCol 权威映射 ----------
SC = np.array(f["senselCol"]).T        # h5py (25,29) -> MATLAB (29,25)
CS = np.array(f["colSensel"]).T        # h5py (2,725) -> MATLAB (725,2)
res["E_mapping"] = {
    "senselCol_shape_matlab": list(SC.shape),
    "colSensel_shape_matlab": list(CS.shape),
    "senselCol_row0_first8": [int(v) for v in SC[0, :8]],
    "senselCol_range": [int(np.nanmin(SC)), int(np.nanmax(SC))],
    "colSensel_row0_first5": [int(v) for v in CS[:5, 0]],
    "colSensel_row0_last5": [int(v) for v in CS[-5:, 0]],
    "colSensel_has_nan": bool(np.isnan(CS).any()),
}

json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("WROTE", OUT)

# ---------- 摘要 ----------
print("\n=== A 结构 ===")
for k, v in res["A_records"].items():
    if k != "per_record": print(f"  {k}: {v}")
print("\n=== B 掩码 ===")
for k, v in res["B_mask"].items(): print(f"  {k}: {v}")
print("\n=== C 区域 ===")
c = res["C_regions"]
print("  definitions:", c["distinct_iColRegion_definitions_across_462_records"],
      "| n_regions:", c["n_regions"], "| sizes:", c["region_sizes"], "| sum:", c["region_sizes_sum"])
print("  unique idx:", c["n_unique_indices"], "| range:", c["min_index"], "-", c["max_index"], "|", c["indexing_convention"])
print("\n=== D 饱和 ===")
for k, v in res["D_saturation"].items():
    if k != "per_record": print(f"  {k}: {v}")
print("\n=== E 映射 ===")
for k, v in res["E_mapping"].items(): print(f"  {k}: {v}")

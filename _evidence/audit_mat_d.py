"""P-A 补充审计 R4-d: 截断对"关键接触"标签的扭曲 + 区域删失暴露

只读。输出 _evidence/AUDIT_MAT_2026-11-23_d.json

不依赖时间对齐: 直接在每条记录的 presRaw 原始帧上计算区域占比,
比较"原始"与"施加 517.11 截断后"两种口径下关键区域(share>=0.10)集合的差异。
"""
import h5py, numpy as np, json

PATH = "_DATA_STAGING/D1_ZENODO_4607289/dataset.mat"
OUT = "_evidence/AUDIT_MAT_2026-11-23_d.json"
CAP = 517.11
THR = 0.10

f = h5py.File(PATH, "r"); g = f["dataset"]
NS, NA = g["presRaw"].shape
def arr(ref): return np.array(f[ref])

blk = arr(g["iColRegion"][0, 0])
regions = []
for k in range(18):
    v = blk[k, 0]
    v = arr(v).ravel() if not isinstance(v, np.ndarray) or v.dtype == object else np.atleast_1d(v)
    regions.append(np.sort(np.atleast_1d(np.array(v)).astype(int).ravel()))

rows = []
clip_mass_by_region = np.zeros(18)
clip_cnt_by_region = np.zeros(18)
tot_mass_by_region = np.zeros(18)

# 静态掩码: raw 1-based 列号 -> 压缩后行号 (全库一致, 由首条记录确定)
X0 = arr(g["presRaw"][0, 0])
act0 = np.where(~np.all(X0 == -1, axis=1))[0]      # 0-based raw 列
raw2pos = {int(c) + 1: p for p, c in enumerate(act0)}   # 1-based raw col -> pos
reg_pos = [np.array([raw2pos[int(c)] for c in regions[k]]) for k in range(18)]

for i in range(NS):
    for j in range(NA):
        X = arr(g["presRaw"][i, j]).astype(np.float64)
        act = ~np.all(X == -1, axis=1)
        Xa = X[act]                        # (361, N)
        Xc = np.minimum(Xa, CAP)
        tot = Xa.sum(axis=0); totc = Xc.sum(axis=0)
        ok = tot > 0
        if not ok.any():
            continue
        R = np.vstack([Xa[reg_pos[k], :].sum(axis=0) for k in range(18)])
        Rc = np.vstack([Xc[reg_pos[k], :].sum(axis=0) for k in range(18)])
        S = np.zeros_like(R); Sc = np.zeros_like(Rc)
        S[:, ok] = R[:, ok] / tot[ok]; Sc[:, ok] = Rc[:, ok] / totc[ok]
        key_raw = S >= THR
        key_clip = Sc >= THR
        flips = int((key_raw != key_clip).sum())
        dshare = float(np.abs(S[:, ok] - Sc[:, ok]).sum(axis=0).mean())
        n_key_raw = int(key_raw[:, ok].sum())
        n_clip_vals = int((Xa >= CAP).sum())
        ex = np.maximum(Xa - CAP, 0.0)
        for k in range(18):
            clip_mass_by_region[k] += float(ex[reg_pos[k], :].sum())
            tot_mass_by_region[k] += float(Xa[reg_pos[k], :].sum())
            clip_cnt_by_region[k] += int((Xa[reg_pos[k], :] >= CAP).sum())
        rows.append({"s": i, "a": j, "N": int(Xa.shape[1]),
                     "n_vals_ge_cap": n_clip_vals,
                     "frac_frames_any_ge_cap": round(float(np.any(Xa >= CAP, axis=0).mean()), 4),
                     "key_region_frames_raw": n_key_raw,
                     "key_flips": flips,
                     "mean_abs_dshare": round(dshare, 5)})

n_aff = sum(1 for r in rows if r["n_vals_ge_cap"] > 0)
flip_records = [r for r in rows if r["key_flips"] > 0]
tot_key = sum(r["key_region_frames_raw"] for r in rows)
tot_flip = sum(r["key_flips"] for r in rows)

out = {
    "cap_kPa": CAP, "key_threshold": THR,
    "n_records": len(rows),
    "n_records_with_values_ge_cap": n_aff,
    "n_records_with_key_flips": len(flip_records),
    "total_key_region_frame_labels": tot_key,
    "total_flipped_labels": tot_flip,
    "flip_rate_of_key_labels": round(tot_flip / max(tot_key, 1), 6),
    "mean_abs_dshare_summary": {
        "median": round(float(np.median([r["mean_abs_dshare"] for r in rows])), 6),
        "p90": round(float(np.percentile([r["mean_abs_dshare"] for r in rows], 90)), 6),
        "max": round(float(np.max([r["mean_abs_dshare"] for r in rows])), 6),
    },
    "region_clip_exposure": [
        {"k": k, "n_sensels": len(regions[k]),
         "clip_value_mass_frac": round(float(clip_mass_by_region[k] / max(tot_mass_by_region[k], 1e-9)), 6),
         "clip_value_count": int(clip_cnt_by_region[k])}
        for k in range(18)],
    "worst_records": sorted(rows, key=lambda r: -r["key_flips"])[:10],
}
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("WROTE", OUT)
print("\n=== 截断暴露 ===")
for k in ["n_records", "n_records_with_values_ge_cap", "n_records_with_key_flips",
          "total_key_region_frame_labels", "total_flipped_labels", "flip_rate_of_key_labels"]:
    print(f"  {k}: {out[k]}")
print("  mean|Δshare|:", out["mean_abs_dshare_summary"])
print("\n=== 区域删失暴露 (截断损失质量占比) ===")
for r in out["region_clip_exposure"]:
    print(f"  region {r['k']:2d} n={r['n_sensels']:3d}  clip_mass_frac={r['clip_value_mass_frac']:.5f}  clip_count={r['clip_value_count']}")
print("\n=== 最差记录 ===")
for r in out["worst_records"][:6]: print(" ", r)

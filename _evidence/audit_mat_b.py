"""P-A 补充审计 R4-b: 区域拓扑 / 截断平台 / CGF 血缘

只读。输出 _evidence/AUDIT_MAT_2026-11-23_b.json
"""
import h5py, numpy as np, json, collections

PATH = "_DATA_STAGING/D1_ZENODO_4607289/dataset.mat"
OUT = "_evidence/AUDIT_MAT_2026-11-23_b.json"
f = h5py.File(PATH, "r"); g = f["dataset"]
NS, NA = g["presRaw"].shape
def arr(ref): return np.array(f[ref])

# --- 区域 (取记录 0,0) ---
blk = arr(g["iColRegion"][0, 0])
regions = []
for k in range(blk.shape[0]):
    v = blk[k, 0]
    v = arr(v).ravel() if not isinstance(v, np.ndarray) or v.dtype == object else np.atleast_1d(v)
    regions.append(np.sort(np.atleast_1d(np.array(v)).astype(int).ravel()))

SC = np.array(f["senselCol"]).T   # (29,25) grid row/col -> raw col
# 反查: raw col -> (row,col)
raw2grid = {}
for r in range(SC.shape[0]):
    for c in range(SC.shape[1]):
        raw2grid[int(SC[r, c])] = (r, c)

def mask_of(idx1):  # 1-based raw col -> boolean 29x25
    M = np.zeros((29, 25), bool)
    for i in idx1:
        rc = raw2grid.get(int(i))
        if rc: M[rc] = True
    return M

def n_components(M):
    """4-连通分量数"""
    seen = np.zeros_like(M); n = 0
    for r in range(29):
        for c in range(25):
            if M[r, c] and not seen[r, c]:
                n += 1; stack = [(r, c)]; seen[r, c] = True
                while stack:
                    y, x = stack.pop()
                    for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
                        ny, nx = y+dy, x+dx
                        if 0 <= ny < 29 and 0 <= nx < 25 and M[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; stack.append((ny, nx))
    return n

reg_info = []
for k, reg in enumerate(regions):
    M = mask_of(reg)
    reg_info.append({"k": k, "n": len(reg), "components": n_components(M),
                     "raw_cols_min": int(reg.min()), "raw_cols_max": int(reg.max())})

# 1-based vs 0-based 判定: 与真实有效掩码比对
X0 = arr(g["presRaw"][0, 0])
active = np.where(~np.all(X0 == -1, axis=1))[0]      # 0-based 列号
union1 = np.unique(np.concatenate(regions))           # 若 1-based
union0 = union1 - 1
eq1 = np.array_equal(np.sort(union1), np.sort(active + 1))   # union(1-based)==active+1
eq0 = np.array_equal(np.sort(union0), np.sort(active))

# --- 截断平台检测: 取每记录最大值出现次数 + 全局 top 值分布 ---
plateau = []
top_vals = collections.Counter()
rec_max = []
for i in range(NS):
    for j in range(NA):
        X = arr(g["presRaw"][i, j])
        Xa = X[X > -1]
        mx = float(Xa.max()); rec_max.append(mx)
        top_vals[round(mx, 2)] += 1
        n_at_max = int((Xa == Xa.max()).sum())
        plateau.append({"s": i, "a": j, "max": round(mx, 3), "n_at_max": n_at_max,
                        "n_frames": int(X.shape[1])})

max_repeat = sorted(plateau, key=lambda d: -d["n_at_max"])[:8]
n_records_plateau = sum(1 for p in plateau if p["n_at_max"] > 1)
n_strong_plateau = sum(1 for p in plateau if p["n_at_max"] >= 10)

# --- presInterpSync 上限与 -1 ---
ips_max, ips_n_ge517, ips_n_eq_cap = [], 0, 0
cap_candidates = collections.Counter()
for i in range(NS):
    for j in range(NA):
        P = arr(g["presInterpSync"][i, j])
        Pa = P[P > -1]
        m = float(Pa.max()); ips_max.append(m)
        ips_n_ge517 += int((Pa >= 517.0).sum())
        if m > 500: cap_candidates[round(m, 2)] += 1

# --- CGF 血缘: CGF_r(t) 与区域压强积分是否成比例 ---
lin = []
for (i, j) in [(0,0),(0,1),(5,3),(10,7),(21,20)]:
    P = arr(g["presInterpSync"][i, j])      # (725,101)
    C = arr(g["CGF"][i, j])                 # (18,101)
    G = arr(g["GF"][i, j]).ravel()          # (101,)
    rowsum = C.sum(axis=0)
    # 区域压强积分 (用 0-based 转 1-based 列号)
    denom = np.where(np.all(P == -1, axis=1))[0]
    Psafe = P.copy(); Psafe[Psafe == -1] = 0.0
    R = np.vstack([Psafe[regions[k] - 1, :].sum(axis=0) for k in range(18)])  # (18,101)
    Rt = R.sum(axis=0)
    # 逐帧比例一致性: 区域占比
    Pshare = R / np.where(Rt > 0, Rt, np.nan)
    ok = np.isfinite(Pshare).all(axis=0) & np.isfinite(C).all(axis=0)
    # 相关
    corrs = []
    for k in range(18):
        a = Pshare[k, ok]; b = C[k, ok]
        if a.std() > 0 and b.std() > 0:
            corrs.append(float(np.corrcoef(a, b)[0, 1]))
    # GF 与总压强积分相关
    GFc = float(np.corrcoef(G[ok], Rt[ok])[0, 1]) if Rt[ok].std() > 0 else float("nan")
    lin.append({"s": i, "a": j, "cgf_rowsum_min": round(float(rowsum.min()), 6),
                "cgf_rowsum_max": round(float(rowsum.max()), 6),
                "mean_region_share_corr": round(float(np.nanmean(corrs)), 4),
                "min_region_share_corr": round(float(np.nanmin(corrs)), 4),
                "GF_vs_pressuresum_corr": round(GFc, 4),
                "n_gap_cols_interp": int(len(denom))})

out = {
    "regions": reg_info,
    "region_union_equals_active_mask": {"1_based": bool(eq1), "0_based": bool(eq0)},
    "n_regions": len(regions),
    "region_sizes": [len(r) for r in regions],
    "total_components_over_regions": int(sum(r["components"] for r in reg_info)),
    "presRaw_max_summary": {
        "global_max": round(max(rec_max), 3),
        "n_top_value_clusters": len(top_vals),
        "most_common_record_max": top_vals.most_common(6),
        "records_with_value_repeated_at_max": n_records_plateau,
        "records_with_max_repeated_ge10": n_strong_plateau,
        "top_repeat_examples": max_repeat,
    },
    "presInterpSync": {
        "global_max": round(max(ips_max), 3),
        "min_of_record_max": round(min(ips_max), 3),
        "records_max_gt_500": sum(1 for m in ips_max if m > 500),
        "n_values_ge_517": ips_n_ge517,
        "cap_candidates_top": cap_candidates.most_common(6),
    },
    "cgf_lineage": lin,
}
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("WROTE", OUT)

print("\n=== 区域拓扑 ===")
for r in reg_info: print(f"  region {r['k']:2d}: n={r['n']:3d}  连通分量={r['components']}  cols {r['raw_cols_min']}-{r['raw_cols_max']}")
print("  总连通分量:", out["total_components_over_regions"], "| 区域数:", len(regions))
print("  union==active mask: 1-based", eq1, "| 0-based", eq0)
print("\n=== presRaw 最大值平台 ===")
for k, v in out["presRaw_max_summary"].items(): print(" ", k, ":", v)
print("\n=== presInterpSync 上限 ===")
for k, v in out["presInterpSync"].items(): print(" ", k, ":", v)
print("\n=== CGF 血缘 ===")
for d in lin: print(" ", d)

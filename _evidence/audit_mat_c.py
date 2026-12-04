"""P-A 补充审计 R4-c: CGF 恒等式 / GF 标定 / 逐记录上限 / 量化

只读。输出 _evidence/AUDIT_MAT_2026-11-23_c.json
"""
import h5py, numpy as np, json

PATH = "_DATA_STAGING/D1_ZENODO_4607289/dataset.mat"
OUT = "_evidence/AUDIT_MAT_2026-11-23_c.json"
f = h5py.File(PATH, "r"); g = f["dataset"]
NS, NA = g["presRaw"].shape
def arr(ref): return np.array(f[ref])

blk = arr(g["iColRegion"][0, 0])
regions = []
for k in range(18):
    v = blk[k, 0]
    v = arr(v).ravel() if not isinstance(v, np.ndarray) or v.dtype == object else np.atleast_1d(v)
    regions.append(np.sort(np.atleast_1d(np.array(v)).astype(int).ravel()))

# ---------- (a) CGF 恒等式 ----------
ident = []
for (i, j) in [(0,0),(0,1),(3,2),(7,11),(12,4),(21,20),(21,6)]:
    P = arr(g["presInterpSync"][i, j]); C = arr(g["CGF"][i, j]); G = arr(g["GF"][i, j]).ravel()
    Pz = P.copy(); Pz[Pz == -1] = 0.0
    R = np.vstack([Pz[regions[k]-1, :].sum(axis=0) for k in range(18)])
    tot = R.sum(axis=0)
    ok = tot > 0
    Cpred = np.zeros_like(R)
    Cpred[:, ok] = R[:, ok] / tot[ok]
    maxdiff = float(np.max(np.abs(Cpred - C)))
    # GF 标定常数
    a = float(np.sum(G[ok]*tot[ok]) / np.sum(tot[ok]**2)) if ok.any() else float("nan")
    resid = float(np.max(np.abs(G[ok] - a*tot[ok]))) if ok.any() else float("nan")
    rel = float(np.max(np.abs(G[ok] - a*tot[ok]) / np.maximum(G[ok], 1e-9))) if ok.any() else float("nan")
    ident.append({"s": i, "a": j, "max_abs_diff_CGF_vs_region_ratio": maxdiff,
                  "GF_scale_a": round(a, 8), "GF_abs_resid_max": round(resid, 6),
                  "GF_rel_resid_max": round(rel, 6)})

# ---------- (b) 逐记录上限 / 死记录 ----------
rows = []
for i in range(NS):
    for j in range(NA):
        X = arr(g["presRaw"][i, j]); Xa = X[X > -1]
        mx = float(Xa.max())
        n_at = int((Xa == mx).sum())
        # 量化台阶: 相邻唯一值最小差
        u = np.unique(Xa)
        step = float(np.min(np.diff(u))) if u.size > 1 else float("nan")
        rows.append({"s": i, "a": j, "max": round(mx, 4), "n_at_max": n_at,
                     "n_frames": int(X.shape[1]), "n_unique": int(u.size),
                     "min_step": round(step, 8) if np.isfinite(step) else None,
                     "max_frac": round(n_at/max(Xa.size,1), 6)})

maxs = np.array([r["max"] for r in rows])
dead = [r for r in rows if r["max"] < 1.0]
weak = [r for r in rows if r["max"] < 10.0]
plateau = [r for r in rows if r["n_at_max"] >= 10]

# ---------- (c) 平台值是否等于记录最大值, 且跨记录是否共用 ----------
from collections import Counter
pl_val = Counter(r["max"] for r in plateau)

out = {
    "cgf_identity": {"checks": ident,
                     "verdict_max_abs_diff": max(x["max_abs_diff_CGF_vs_region_ratio"] for x in ident)},
    "record_max_distribution": {
        "n": len(maxs), "min": round(float(maxs.min()), 4), "p05": round(float(np.percentile(maxs, 5)), 3),
        "median": round(float(np.median(maxs)), 3), "p95": round(float(np.percentile(maxs, 95)), 3),
        "max": round(float(maxs.max()), 3),
        "n_max_lt_1kPa": len(dead), "n_max_lt_10kPa": len(weak),
        "dead_examples": dead[:10],
    },
    "plateau_records": {
        "n_with_ge10_at_max": len(plateau),
        "plateau_value_counts": pl_val.most_common(10),
        "examples": sorted(plateau, key=lambda r: -r["n_at_max"])[:10],
    },
    "quantization": {
        "median_min_step": float(np.median([r["min_step"] for r in rows if r["min_step"]])),
        "n_records_single_value": sum(1 for r in rows if r["n_unique"] <= 1),
    },
}
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("WROTE", OUT)

print("\n=== (a) CGF 恒等式 ===")
for c in ident: print(" ", c)
print("  判定: max|CGF - R/sum(R)| =", out["cgf_identity"]["verdict_max_abs_diff"])
print("\n=== (b) 记录最大值分布 ===")
for k, v in out["record_max_distribution"].items():
    if k != "dead_examples": print(" ", k, ":", v)
print("  死记录示例:", out["record_max_distribution"]["dead_examples"][:5])
print("\n=== (c) 平台记录 ===")
print("  ≥10 次重复的记录数:", out["plateau_records"]["n_with_ge10_at_max"])
print("  平台值计数:", out["plateau_records"]["plateau_value_counts"])
print("\n=== (d) 量化 ===", out["quantization"])

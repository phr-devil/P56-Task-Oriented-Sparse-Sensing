"""R13-C：alpha 网格标度诊断 + D_peak_spread 可行性（全部只读/几何，无拟合）。

A. Ridge alpha 标度
   `fit_ridge` 惩罚加在 `G = YᵀY`（Y = [yᵀ,1]，行=帧）的对角上，故"有效正则强度"
   是 alpha / diag(G)。diag(G)_j = Σ_t y_j(t)²（**纯算术**，无需解方程）。
   逐折逐臂算该比值 ⇒ 判定 alpha=100 是"到位"还是"仍在数值零区"。

B. D_peak_spread 可行性
   以落盘 B 布局为基准，保持 k=18 与逐区节点数 n_r 完全不变，在"区内热度不低于
   τ·max"的候选池内最大化节点间离散度。报告热度保留率与可达离散度增益，
   给出该臂是否有统计功效的判定所需量。**不产生任何预测或指标。**
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))
import protocol as P  # noqa: E402

EV = Path(__file__).resolve().parent
z = np.load(EV / "r13b_cache_v2.npz")
subj_of = z["record_subject"]
N = z["N"].astype(np.int64)
sq = z["sq_cap"]                       # (462,361) Σ_t y²  （未加截距）
mean_cap = z["mean_cap"]

saved = json.loads((ROOT / "_runs" / "PB_S0_20261123" / "folds.json").read_text(encoding="utf-8"))
ns = 22
ARMS = ["region1", "freq", "freq_matched"]

# 区域几何
import h5py
f = h5py.File(ROOT / "_DATA_STAGING" / "D1_ZENODO_4607289" / "dataset.mat", "r")
g = f["dataset"]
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
sc = np.array(f["senselCol"]).T
f.close()
raw2rc = {int(sc[r, c]): (r, c) for r in range(sc.shape[0]) for c in range(sc.shape[1])}
grid_rc = np.array([raw2rc[int(c) + 1] for c in act], dtype=float)

out = {"A_alpha_scale": [], "B_D_feasibility": []}

# ---------------- A ----------------
for s_star in range(ns):
    m = subj_of != s_star
    n_frames = int(N[m].sum())
    h = mean_cap[m].mean(axis=0)
    h = h / h.mean()
    for arm in ARMS:
        sel = np.array(saved[s_star]["layouts"][arm])
        # diag(G)_j = Σ_t y_j²  + 1（截距列，不惩罚）
        d = sq[m][:, sel].sum(axis=0)
        scale = float(np.mean(d))
        out["A_alpha_scale"].append({
            "held_out": s_star, "arm": arm, "n_frames_train": n_frames,
            "alpha": 100.0,
            "gram_diag_mean": scale,
            "gram_diag_min": float(d.min()), "gram_diag_max": float(d.max()),
            "rel_alpha": 100.0 / scale,              # 有效正则强度（无量纲）
            "rel_alpha_x_max_alpha": 100.0 / scale * 100.0,   # 网格上界处的最大强度
            "frames_per_param": n_frames / 18.0,
            "sel_mean_hotness": float(h[sel].mean()),
        })

sc_by_arm = {}
for arm in ARMS:
    v = [r["gram_diag_mean"] for r in out["A_alpha_scale"] if r["arm"] == arm]
    ra = [r["rel_alpha"] for r in out["A_alpha_scale"] if r["arm"] == arm]
    sc_by_arm[arm] = {"gram_diag_mean": float(np.mean(v)), "rel_alpha_at_100": float(np.mean(ra)),
                      "sel_mean_hotness": float(np.mean(
                          [r["sel_mean_hotness"] for r in out["A_alpha_scale"] if r["arm"] == arm]))}
out["A_summary"] = {
    "by_arm": sc_by_arm,
    "rel_alpha_range": [min(r["rel_alpha"] for r in out["A_alpha_scale"]),
                        max(r["rel_alpha"] for r in out["A_alpha_scale"])],
    "rel_alpha_at_grid_max_range": [min(r["rel_alpha_x_max_alpha"] for r in out["A_alpha_scale"]),
                                    max(r["rel_alpha_x_max_alpha"] for r in out["A_alpha_scale"])],
    "ratio_scale_B_over_C": (sc_by_arm["freq"]["gram_diag_mean"]
                             / sc_by_arm["freq_matched"]["gram_diag_mean"]),
    "note": ("惩罚加在 YᵀY 对角（Y 行=帧），故有效强度 = alpha/diag ≈ alpha/(N·E[y²])；"
             "diag 越大，alpha 的相对作用越小。此量不含任何解方程。"),
}

# ---------------- B ----------------
def spread(pts):
    if len(pts) < 2:
        return 0.0
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    iu = np.triu_indices(len(pts), 1)
    return float(d[iu].mean())


def min_dist(pts, p):
    if len(pts) == 0:
        return np.inf
    return float(np.sqrt(((pts - p) ** 2).sum(1)).min())


def choose_spread(pool_pts, n):
    """确定性最远点抽样：先取离池质心最远者，再逐步取"离已选集合最远"者。"""
    c = pool_pts.mean(0)
    d0 = np.sqrt(((pool_pts - c) ** 2).sum(1))
    idx = [int(np.argmax(d0))]
    while len(idx) < n:
        rem = [i for i in range(len(pool_pts)) if i not in idx]
        best, bestv = None, -1
        for i in rem:
            v = min([float(np.sqrt(((pool_pts[i] - pool_pts[j]) ** 2).sum())) for j in idx])
            if v > bestv:
                best, bestv = i, v
        idx.append(best)
    return idx


for tau in (0.90, 0.80, 0.70):
    rows = []
    for s_star in range(ns):
        m = subj_of != s_star
        h = mean_cap[m].mean(axis=0)
        h = h / h.mean()
        B = np.array(saved[s_star]["layouts"]["freq"])
        n_r = P.counts_per_region(B, region_pos)
        D, moved, fallback, ret, spr, spr_B = [], 0, 0, [], [], []
        for r, idx in enumerate(region_pos):
            if n_r[r] == 0:
                continue
            b_r = np.array([i for i in B if i in set(idx.tolist())])
            if n_r[r] == 1:
                D.extend(b_r.tolist())
                ret.append(1.0); spr.append(1.0); spr_B.append(1.0)
                continue
            hmax = h[idx].max()
            pool = np.array([i for i in idx if h[i] >= tau * hmax])
            if pool.size < n_r[r]:
                D.extend(b_r.tolist()); fallback += 1
                ret.append(1.0); spr.append(1.0); spr_B.append(1.0)
                continue
            pts = grid_rc[pool]
            pick = choose_spread(pts, int(n_r[r]))
            d_r = pool[pick]
            D.extend(d_r.tolist())
            moved += len(set(d_r.tolist()) - set(b_r.tolist()))
            ret.append(float(h[d_r].mean() / h[b_r].mean()))
            spr.append(spread(grid_rc[d_r]) / max(spread(grid_rc[b_r]), 1e-9))
            spr_B.append(spread(grid_rc[b_r]))
        rows.append({
            "held_out": s_star, "k": len(D), "counts_matched": bool(np.array_equal(
                P.counts_per_region(np.array(D), region_pos), n_r)),
            "n_nodes_moved": moved, "n_fallback_regions": fallback,
            "hot_retention_min": float(min(ret)), "hot_retention_mean": float(np.mean(ret)),
            "spread_ratio_min": float(min(spr)), "spread_ratio_mean": float(np.mean(spr)),
            "spread_ratio_median": float(np.median(spr)),
            "n_regions_n_ge2": int((n_r >= 2).sum()),
            "nodes_in_multi_regions": int(sum(v for v in n_r if v >= 2)),
        })
    out["B_D_feasibility"].append({
        "tau": tau,
        "per_fold": rows,
        "summary": {
            "counts_matched_all": all(r["counts_matched"] for r in rows),
            "k_all_18": all(r["k"] == 18 for r in rows),
            "nodes_moved_mean": float(np.mean([r["n_nodes_moved"] for r in rows])),
            "hot_retention_min": float(min(r["hot_retention_min"] for r in rows)),
            "hot_retention_mean": float(np.mean([r["hot_retention_mean"] for r in rows])),
            "spread_ratio_mean": float(np.mean([r["spread_ratio_mean"] for r in rows])),
            "spread_ratio_min_of_foldmin": float(min(r["spread_ratio_min"] for r in rows)),
            "folds_spread_ratio_mean_ge1.5": int(sum(1 for r in rows if r["spread_ratio_mean"] >= 1.5)),
            "fallback_regions_total": int(sum(r["n_fallback_regions"] for r in rows)),
        },
    })

# 对照：C 臂相对 B 的"离散度"与"热度"差（说明 B−C 已在变动什么）
cmp_rows = []
for s_star in range(ns):
    m = subj_of != s_star
    h = mean_cap[m].mean(axis=0); h = h / h.mean()
    B = np.array(saved[s_star]["layouts"]["freq"])
    C = np.array(saved[s_star]["layouts"]["freq_matched"])
    rB = float(h[B].mean() / h.mean())
    rC = float(h[C].mean() / h.mean())
    sB = spread(grid_rc[B]); sC = spread(grid_rc[C])
    cmp_rows.append({"held_out": s_star,
                     "hot_B": rB, "hot_C": rC, "hot_ratio_C_over_B": rC / rB,
                     "spread_B": sB, "spread_C": sC, "spread_ratio_C_over_B": sC / max(sB, 1e-9),
                     "centroid_dist_B": float(np.sqrt(((grid_rc[B].mean(0) - grid_rc.mean(0)) ** 2).sum())),
                     "centroid_dist_C": float(np.sqrt(((grid_rc[C].mean(0) - grid_rc.mean(0)) ** 2).sum()))})
out["C_BC_contrast"] = {
    "per_fold": cmp_rows,
    "summary": {
        "hot_ratio_C_over_B_mean": float(np.mean([r["hot_ratio_C_over_B"] for r in cmp_rows])),
        "spread_ratio_C_over_B_mean": float(np.mean([r["spread_ratio_C_over_B"] for r in cmp_rows])),
    },
}

p = EV / "R13C_ALPHA_AND_D.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out["A_summary"], ensure_ascii=False, indent=2))
print(json.dumps(out["C_BC_contrast"]["summary"], ensure_ascii=False, indent=2))
for b in out["B_D_feasibility"]:
    print("tau=", b["tau"], json.dumps(b["summary"], ensure_ascii=False))
print("WROTE", p)

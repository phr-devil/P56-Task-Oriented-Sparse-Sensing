"""R13-D：D 臂可判别性（含 τ 前沿与"旋转替代"方案）+ 既有结果的事后机制诊断。

三块，全部**不新增拟合**：
  D1  τ 前沿：在"区内热度 ≥ τ·max"池内最大化离散度，扫描 τ，给出
      (可行/不可行, 节点搬动数, 热度保留率, 离散度增益) 的交换曲线。
      ⇒ 判定"保持 n_r 且保持热度 ⇒ 可改动离散度"是否可行。
  D2  D_rotate 可行性：区内绕热度质心 180° 旋转（保 n_r、近似保热度、改位置），
      逐区报告热度保留率与位移；这是"位置 vs 幅度"唯一可能可判别的形式。
  D3  既有 per-region M4a 的事后诊断：把 B−C 的逐区差回归到 Δlog 热度与节点位移，
      看"位置效应"更像幅度效应还是几何效应。**事后、描述性，不得升级为 Claim。**
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))
import protocol as P  # noqa: E402
import h5py  # noqa: E402

EV = Path(__file__).resolve().parent
z = np.load(EV / "r13b_cache_v2.npz")
subj_of, N, mean_cap = z["record_subject"], z["N"].astype(np.int64), z["mean_cap"]
ps = json.loads((ROOT / "_runs" / "PB_S0_20261123" / "per_subject.json").read_text(encoding="utf-8"))
saved = json.loads((ROOT / "_runs" / "PB_S0_20261123" / "folds.json").read_text(encoding="utf-8"))
ARMS = ["region1", "freq", "freq_matched"]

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
pos2region = {int(p): r for r, idx in enumerate(region_pos) for p in idx}

out: dict = {}


def hot(m):
    h = mean_cap[m].mean(axis=0)
    return h / h.mean()


def spread_of(pts):
    if len(pts) < 2:
        return 0.0
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    iu = np.triu_indices(len(pts), 1)
    return float(d[iu].mean())


def farthest(pool_pts, n):
    c = pool_pts.mean(0)
    idx = [int(np.argmax(np.sqrt(((pool_pts - c) ** 2).sum(1))))]
    while len(idx) < n:
        rem = [i for i in range(len(pool_pts)) if i not in idx]
        best, bv = None, -1.0
        for i in rem:
            v = min(float(np.sqrt(((pool_pts[i] - pool_pts[j]) ** 2).sum())) for j in idx)
            if v > bv:
                best, bv = i, v
        idx.append(best)
    return idx


# ---------------- D1：τ 前沿（逐折汇总；池不足则回退 B） ----------------
frontier = []
for tau in (0.90, 0.75, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10):
    moved, ret, spr, nfb, nres = [], [], [], 0, 0
    for s_star in range(22):
        h = hot(subj_of != s_star)
        B = np.array(saved[s_star]["layouts"]["freq"])
        n_r = P.counts_per_region(B, region_pos)
        for r, idx in enumerate(region_pos):
            if n_r[r] < 2:
                continue
            b_r = np.array([i for i in B if i in set(idx.tolist())])
            pool = np.array([i for i in idx if h[i] >= tau * h[idx].max()])
            if pool.size < n_r[r]:
                nfb += 1
                continue
            pick = pool[farthest(grid_rc[pool], int(n_r[r]))]
            nres += 1
            d = set(pick.tolist()) - set(b_r.tolist())
            moved.append(len(d))
            ret.append(float(h[pick].mean() / h[b_r].mean()))
            spr.append(spread_of(grid_rc[pick]) / max(spread_of(grid_rc[b_r]), 1e-9))
    frontier.append({"tau": tau, "n_resolved_region_folds": nres,
                     "n_fallback_region_folds": nfb,
                     "nodes_moved_mean": float(np.mean(moved)) if moved else 0.0,
                     "hot_retention_mean": float(np.mean(ret)) if ret else 1.0,
                     "hot_retention_min": float(np.min(ret)) if ret else 1.0,
                     "spread_ratio_mean": float(np.mean(spr)) if spr else 1.0})
out["D1_tau_frontier"] = frontier
out["D1_verdict"] = {
    "feasible_taus": [r["tau"] for r in frontier if r["nodes_moved_mean"] >= 0.5],
    "min_tau_with_manipulation": min([r["tau"] for r in frontier
                                      if r["nodes_moved_mean"] >= 0.5], default=None),
    "retention_at_that_tau": next((r["hot_retention_mean"] for r in frontier
                                  if r["nodes_moved_mean"] >= 0.5), None),
    "note": ("若可改动只在 τ<=0.5 且保留率显著 <1，则'保 n_r + 保热度 + 改离散度'三者在 k=18 上不可同时满足；"
             "该臂将退化为幅度操纵（与 B−C 已含的因子相同），不构成判别设计。"),
}

# ---------------- D2：D_rotate（区内绕热度质心 180°） ----------------
rot_rows = []
for s_star in range(22):
    h = hot(subj_of != s_star)
    B = np.array(saved[s_star]["layouts"]["freq"])
    n_r = P.counts_per_region(B, region_pos)
    D, per_region = [], []
    for r, idx in enumerate(region_pos):
        if n_r[r] == 0:
            continue
        b_r = np.array([i for i in B if i in set(idx.tolist())])
        w = np.maximum(h[idx], 0)
        cen = (grid_rc[idx] * w[:, None]).sum(0) / w.sum() if w.sum() > 0 else grid_rc[idx].mean(0)
        picks = []
        for p in b_r:
            tgt = 2 * cen - grid_rc[p]                      # 关于质心的中心对称点
            d = np.sqrt(((grid_rc[idx] - tgt) ** 2).sum(1))
            order = np.argsort(d)
            for cand in order:                              # 取最近、且未被占用
                q = int(idx[cand])
                if q not in picks:
                    picks.append(q)
                    break
        D.extend(picks)
        per_region.append({"region": r, "n": int(n_r[r]),
                           "hot_ratio": float(h[picks].mean() / h[b_r].mean()),
                           "shift_grid": float(np.mean([np.sqrt(((grid_rc[p] - grid_rc[q]) ** 2).sum())
                                                        for p, q in zip(b_r, picks)])),
                           "same_region": all(pos2region[q] == r for q in picks)})
    D = np.sort(np.unique(D))
    rot_rows.append({"held_out": s_star, "k": int(D.size),
                     "counts_matched": bool(np.array_equal(P.counts_per_region(D, region_pos), n_r)),
                     "n_moved": int(len(set(D.tolist()) - set(B.tolist()))),
                     "hot_retention_mean": float(np.mean([r["hot_ratio"] for r in per_region])),
                     "hot_retention_min": float(np.min([r["hot_ratio"] for r in per_region])),
                     "shift_grid_mean": float(np.mean([r["shift_grid"] for r in per_region])),
                     "regions_hot_ratio_ge_0.9": int(sum(1 for r in per_region if r["hot_ratio"] >= 0.9)),
                     "n_regions": len(per_region)})
out["D2_rotate"] = {
    "per_fold": rot_rows,
    "summary": {
        "k_all_18": all(r["k"] == 18 for r in rot_rows),
        "counts_matched_all": all(r["counts_matched"] for r in rot_rows),
        "n_moved_mean": float(np.mean([r["n_moved"] for r in rot_rows])),
        "hot_retention_mean": float(np.mean([r["hot_retention_mean"] for r in rot_rows])),
        "hot_retention_min_of_min": float(min(r["hot_retention_min"] for r in rot_rows)),
        "shift_grid_mean": float(np.mean([r["shift_grid_mean"] for r in rot_rows])),
        "regions_ge0.9_mean": float(np.mean([r["regions_hot_ratio_ge_0.9"] for r in rot_rows])),
        "n_regions_mean": float(np.mean([r["n_regions"] for r in rot_rows])),
    },
}

# ---------------- D3：既有 per-region M4a 的事后诊断 ----------------
rows = []
for f_i, row in enumerate(ps):
    s_star = row["subject"]
    h = hot(subj_of != s_star)
    B = np.array(saved[f_i]["layouts"]["freq"])
    C = np.array(saved[f_i]["layouts"]["freq_matched"])
    n_r = P.counts_per_region(B, region_pos)
    mB = row["aggregate"]["freq"]["per_region_M4a"]
    mC = row["aggregate"]["freq_matched"]["per_region_M4a"]
    for r, idx in enumerate(region_pos):
        if n_r[r] == 0 or mB[r] is None or mC[r] is None:
            continue
        b_r = np.array([i for i in B if i in set(idx.tolist())])
        c_r = np.array([i for i in C if i in set(idx.tolist())])
        if b_r.size == 0 or c_r.size == 0:
            continue
        d_c = np.sqrt(((grid_rc[b_r][:, None, :] - grid_rc[c_r][None, :, :]) ** 2).sum(-1))
        rows.append({"subject": s_star, "region": r,
                     "dM4a": float(mB[r] - mC[r]),
                     "dlog_hot": float(np.log(h[c_r].mean() / h[b_r].mean())),
                     "dist": float(d_c.mean()),
                     "n_r": int(n_r[r]),
                     "size": int(idx.size)})
y = np.array([r["dM4a"] for r in rows])
x1 = np.array([r["dlog_hot"] for r in rows])
x2 = np.array([r["dist"] for r in rows])
n_r_arr = np.array([r["n_r"] for r in rows])


def ols(y, X):
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    pred = X1 @ beta
    ss = ((y - y.mean()) ** 2).sum()
    return {"beta": [float(b) for b in beta],
            "r2": float(1 - ((y - pred) ** 2).sum() / ss) if ss > 0 else float("nan"),
            "corr": float(np.corrcoef(y, X if X.ndim == 1 else pred)[0, 1])}


out["D3_posthoc"] = {
    "n_cells": int(len(y)),
    "corr_dM4a_dloghot": float(np.corrcoef(y, x1)[0, 1]),
    "corr_dM4a_dist": float(np.corrcoef(y, x2)[0, 1]),
    "corr_dloghot_dist": float(np.corrcoef(x1, x2)[0, 1]),
    "ols_on_dloghot": ols(y, x1),
    "ols_on_dist": ols(y, x2),
    "ols_on_both": ols(y, np.column_stack([x1, x2])),
    "ols_both_plus_nr": ols(y, np.column_stack([x1, x2, n_r_arr])),
    "mean_dM4a": float(y.mean()),
    "frac_cells_positive": float((y > 0).mean()),
    "note": ("逐区 M4a 为 CVaR_0.90 的活动等权平均；本表为**事后描述性诊断**，"
             "不构成任何预注册检验，不得用于升级 C11 表述。"),
}

p = EV / "R13D_D_DESIGN.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out["D1_tau_frontier"], ensure_ascii=False, indent=1))
print(json.dumps(out["D1_verdict"], ensure_ascii=False, indent=1))
print(json.dumps(out["D2_rotate"]["summary"], ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in out["D3_posthoc"].items() if k != "note"}, ensure_ascii=False, indent=1))
print("WROTE", p)

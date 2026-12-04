"""R13-F：D-最优（贪心 QR 主元）布局 —— 仅做**选点**，不拟合、不评价。

目的：判定"B（全局最热 18 点）"与"信息论意义上的最优 18 点"相距多远。
  - 若重叠很高 ⇒ C11 的 B 臂已接近最优，新增优化臂的信息增量低；
  - 若重叠很低 ⇒ 存在一个更强基线，C11 的"边界"表述会被质疑，
    而"加一个 D-最优臂"成为**决定性**实验（比 D_peak_spread 更有信息量）。

算法：`G = Σ_t y yᵀ`（361×361，按受试者累加），贪心主元（每步取剩余 Gram 对角最大者，
再做 Schur 补），与列主元 QR 的前 18 个主元等价。**全程无方程求解、无预测、无指标。**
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

EV = Path(__file__).resolve().parent
CACHE = EV / "r13f_gram361.npz"
saved = json.loads((ROOT / "_runs" / "PB_S0_20261123" / "folds.json").read_text(encoding="utf-8"))
ps = json.loads((ROOT / "_runs" / "PB_S0_20261123" / "per_subject.json").read_text(encoding="utf-8"))
ARMS = ["region1", "freq", "freq_matched"]

f0 = h5py.File(ROOT / "_DATA_STAGING" / "D1_ZENODO_4607289" / "dataset.mat", "r")
g0 = f0["dataset"]
ns, na = g0["presRaw"].shape
blk = np.array(f0[g0["iColRegion"][0, 0]])
regions = []
for k in range(blk.shape[0]):
    v = blk[k, 0]
    v = np.array(f0[v]).ravel() if (not isinstance(v, np.ndarray) or v.dtype == object) else np.atleast_1d(v)
    regions.append(np.sort(np.atleast_1d(np.array(v)).astype(int).ravel()))
x0 = np.array(f0[g0["presRaw"][0, 0]])
act = np.where(~np.all(x0 == -1, axis=1))[0]
raw2pos = {int(c) + 1: p for p, c in enumerate(act)}
region_pos = [np.array([raw2pos[int(c)] for c in r]) for r in regions]
f0.close()

if CACHE.exists():
    d = np.load(CACHE)
    Gsub, Nsub = d["G"], d["N"]
    print("cache hit")
else:
    Gsub = np.zeros((ns, 361, 361))
    Nsub = np.zeros(ns, dtype=np.int64)
    f = h5py.File(ROOT / "_DATA_STAGING" / "D1_ZENODO_4607289" / "dataset.mat", "r")
    g = f["dataset"]
    for i in range(ns):
        for j in range(na):
            x = np.minimum(np.array(f[g["presRaw"][i, j]], dtype=np.float32)[act],
                           P.CAP_KPA).astype(np.float64)
            Gsub[i] += x @ x.T
            Nsub[i] += x.shape[1]
        print("  subj", i, flush=True)
    f.close()
    np.savez_compressed(CACHE, G=Gsub, N=Nsub)

# 逐受试者的一阶矩（热度）也由 G 对角给出：Σ y² / N ≠ 均值，需单独用缓存
z2 = np.load(EV / "r13b_cache_v2.npz")
subj_of, mean_cap = z2["record_subject"], z2["mean_cap"]


def greedy_dopt(G, k=18):
    A = G.copy()
    order = []
    for _ in range(k):
        j = int(np.argmax(np.diag(A)))
        order.append(j)
        p = A[:, j].copy()
        d = A[j, j]
        if d <= 0:
            break
        A -= np.outer(p, p) / d
        A[j, :] = 0
        A[:, j] = 0
    return np.array(order)


rows = []
for s_star in range(ns):
    tr = [s for s in range(ns) if s != s_star]
    G = Gsub[tr].sum(axis=0)
    dopt = np.sort(greedy_dopt(G, 18))
    m = subj_of != s_star
    h = mean_cap[m].mean(axis=0)
    h = h / h.mean()
    row = {"held_out": s_star, "k": int(dopt.size),
           "n_per_region": P.counts_per_region(dopt, region_pos).tolist(),
           "n_uncovered": int((P.counts_per_region(dopt, region_pos) == 0).sum()),
           "hot_mean": float(h[dopt].mean()),
           "overlap_region1": len(set(dopt.tolist()) & set(saved[s_star]["layouts"]["region1"])),
           "overlap_freq": len(set(dopt.tolist()) & set(saved[s_star]["layouts"]["freq"])),
           "overlap_freq_matched": len(set(dopt.tolist()) & set(saved[s_star]["layouts"]["freq_matched"]))}
    rows.append(row)

ov = lambda key: np.array([r[key] for r in rows])
summary = {
    "overlap_freq_mean": float(ov("overlap_freq").mean()),
    "overlap_freq_min": int(ov("overlap_freq").min()),
    "overlap_freq_max": int(ov("overlap_freq").max()),
    "overlap_region1_mean": float(ov("overlap_region1").mean()),
    "overlap_freq_matched_mean": float(ov("overlap_freq_matched").mean()),
    "n_uncovered_mean": float(np.mean([r["n_uncovered"] for r in rows])),
    "hot_mean_dopt": float(np.mean([r["hot_mean"] for r in rows])),
    "hot_mean_freq": float(np.mean([np.mean(
        [float(mean_cap[subj_of != r["held_out"]].mean(axis=0)[saved[r["held_out"]]["layouts"]["freq"]].mean())
         for r in rows])])),
}
out = {"per_fold": rows, "summary": summary,
       "note": ("贪心主元 = 列主元 QR 前 k 个主元，在未中心化 Gram G=Σyyᵀ 上等价；"
                "只做选点，不拟合、不预测、不产生指标。")}
p = EV / "R13F_DOPT_LAYOUT.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=1))
print("per-fold overlap with freq:", ov("overlap_freq").tolist())
print("per-fold uncovered:", [r["n_uncovered"] for r in rows])
print("sample dopt counts:", rows[0]["n_per_region"])
print("WROTE", p)

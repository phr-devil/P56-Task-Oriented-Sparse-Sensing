"""R13-E：输入协方差（描述统计）——三臂 18 节点输入集的条件数/有效秩。

不做任何求解：只累积 `C_arm = (1/N) Σ_t y yᵀ`（y = 该臂所选 18 个 sensel 的读数），
再取特征值。这是"这 18 个输入是否互相冗余"的**描述量**，不是模型系数，
也不产生任何预测。用途：检验"位置效应 ≈ 输入集条件化差异"这一机制假设。

为省一次 22 折重读，先按**全库被选节点的并集**(59 个)算 Gram，再按折取 18×18 子块——
子块等于单独算，因为 C 只是二阶矩。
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
saved = json.loads((ROOT / "_runs" / "PB_S0_20261123" / "folds.json").read_text(encoding="utf-8"))
ps = json.loads((ROOT / "_runs" / "PB_S0_20261123" / "per_subject.json").read_text(encoding="utf-8"))
ARMS = ["region1", "freq", "freq_matched"]
UNION = sorted({p for f in saved for a in ARMS for p in f["layouts"][a]})
pos2u = {p: i for i, p in enumerate(UNION)}
M = len(UNION)

CACHE = EV / "r13e_gram.npz"
if CACHE.exists():
    d = np.load(CACHE)
    gram, Nrec, subj_of = d["gram"], d["N"], d["subj"]
    print("cache hit")
else:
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
    f.close()
    idx_u = np.array(UNION)
    gram = np.zeros((ns * na, M, M))
    Nrec = np.zeros(ns * na, dtype=np.int64)
    subj_of = np.zeros(ns * na, dtype=np.int64)
    f = h5py.File(ROOT / "_DATA_STAGING" / "D1_ZENODO_4607289" / "dataset.mat", "r")
    g = f["dataset"]
    n = 0
    for i in range(ns):
        for j in range(na):
            x = np.array(f[g["presRaw"][i, j]], dtype=np.float32)[act]
            xc = np.minimum(x, P.CAP_KPA)[idx_u].astype(np.float64)     # (59,N)
            gram[n] = xc @ xc.T
            Nrec[n] = xc.shape[1]
            subj_of[n] = i
            n += 1
        print("  subj", i, flush=True)
    f.close()
    np.savez_compressed(CACHE, gram=gram, N=Nrec, subj=subj_of)
    print("cache written")

res = []
for s_star in range(22):
    m = subj_of != s_star
    for arm in ARMS:
        sel = [pos2u[p] for p in saved[s_star]["layouts"][arm]]
        idx = np.array(sel)
        G = gram[m][:, idx][:, :, idx].sum(axis=0)          # (18,18) 未中心化的 Σ y yᵀ
        n = Nrec[m].sum()
        C = G / n
        w = np.linalg.eigvalsh(C)
        w = np.sort(w)[::-1]
        wpos = w[w > 0]
        # 参与率有效秩（对线性相关谱的稳健度量）
        er = float(wpos.sum() ** 2 / (wpos ** 2).sum()) if wpos.size else float("nan")
        res.append({"held_out": s_star, "arm": arm,
                    "trace": float(np.trace(C)),
                    "lam_max": float(w[0]), "lam_min": float(w[-1]),
                    "cond": float(w[0] / w[-1]) if w[-1] > 0 else float("inf"),
                    "eff_rank": er,
                    "n_eig_below_1pct_max": int((w < 0.01 * w[0]).sum()),
                    "diag_mean": float(np.mean(np.diag(C))),
                    "offdiag_mean_abs": float(np.abs(C - np.diag(np.diag(C)))[np.triu_indices(18, 1)].mean())})

summ = {}
for arm in ARMS:
    v = [r for r in res if r["arm"] == arm]
    summ[arm] = {
        "cond_median": float(np.median([r["cond"] for r in v])),
        "cond_min": float(np.min([r["cond"] for r in v])),
        "cond_max": float(np.max([r["cond"] for r in v])),
        "eff_rank_mean": float(np.mean([r["eff_rank"] for r in v])),
        "trace_mean": float(np.mean([r["trace"] for r in v])),
        "diag_mean": float(np.mean([r["diag_mean"] for r in v])),
        "offdiag_over_diag": float(np.mean([r["offdiag_mean_abs"] for r in v])
                                   / np.mean([r["diag_mean"] for r in v])),
        "n_eig_below_1pct_max_mean": float(np.mean([r["n_eig_below_1pct_max"] for r in v])),
    }
# 与 M4a 的折内关联（描述性）
m4 = {}
for row in ps:
    for arm in ARMS:
        m4.setdefault((22 - 1 - row["subject"], arm), None)   # 仅占位，实际用 subject 索引
corr = {}
for arm in ARMS:
    xs, ys = [], []
    for r in res:
        if r["arm"] != arm:
            continue
        subj = r["held_out"]
        a = ps[subj]["aggregate"][arm]["M4a"]
        if np.isfinite(a):
            xs.append(np.log(r["cond"]))
            ys.append(a)
    corr[arm] = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 3 else float("nan")

out = {"union_size": M, "per_fold_arm": res, "by_arm": summ,
       "corr_logcond_M4a": corr,
       "note": ("C = (1/N)Σ y yᵀ 为输入二阶矩（描述统计）；未解任何方程、未产生预测。"
                "cond 越大表示 18 个输入越冗余（越难分离各自贡献）。")}
p = EV / "R13E_INPUT_CONDITIONING.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summ, ensure_ascii=False, indent=1))
print("corr(logcond, M4a):", corr)
print("WROTE", p)

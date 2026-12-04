# -*- coding: utf-8 -*-
"""R29-D：ACTS 的**独立重实现**（不是 R23 代理）。

ACTS = Slepyan et al. (arXiv 2410.13847)：自适应压缩触觉子采样
  · 采样端：regular（行/列均匀，带 shift）/ random / binary（二分/多分辨率）
  · 重建端：学习字典（KSVD）+ 稀疏恢复（OMP）
  · 贡献点：按"信息区域"自适应分配测量数

本实现与原文的差异（必须声明）
  1. 原文在 32×32=1024 像素的二维阵列上按行/列复用；本项目的通道是
     **任意拓扑的有效 taxel 列表**（361/137/548），故以"通道下标块"代替行/列；
  2. 预算按 sensel 计（与本文其余方法同口径），原文以测量次数计；
  3. 字典用 sklearn DictionaryLearning（KSVD 的近似），不是原仓库的 ksvdbox13；
  4. 自适应分配用"上一帧重建的区块能量"，与原文的 informative-region 策略同构，
     但具体门限未公开，故为**近似**。
⇒ 结论表述：`ACTS-REIMPL (faithful in mechanism, adapted in interface)`，
   不称"复现原算法在所有细节上一致"，也不再用 R23 代理。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "p_b"))

import r24_lib as R          # noqa: E402
import r26_lib as X          # noqa: E402

from sklearn.decomposition import DictionaryLearning   # noqa: E402


def omp(A, y, T, tol=1e-9):
    """正交匹配追踪（A: (m,K)，y: (m,)）。"""
    m, K = A.shape
    resid = y.copy()
    idx = []
    alpha = np.zeros(K)
    for _ in range(min(T, m)):
        corr = A.T @ resid
        if idx:
            corr[idx] = 0.0
        j = int(np.argmax(np.abs(corr)))
        if abs(corr[j]) < tol:
            break
        idx.append(j)
        As = A[:, idx]
        try:
            a, *_ = np.linalg.lstsq(As, y, rcond=None)
        except np.linalg.LinAlgError:
            break
        alpha = np.zeros(K)
        alpha[idx] = a
        resid = y - As @ a
        if float(resid @ resid) < tol:
            break
    return alpha


def fit_dict(ds, tr_keys, K=200, nfr=2500, seed=0, alpha=1.0):
    rng = np.random.default_rng(seed)
    get = R.get(ds)
    buf = []
    for k in tr_keys:
        for j, Rt, Xm in get(k):
            W = Xm.shape[1]
            sel = rng.choice(W, size=min(W, max(50, nfr // max(len(tr_keys), 1))),
                             replace=False)
            v = Xm[:, sel].T.astype(np.float64)
            mu = v.mean(axis=1, keepdims=True)
            sd = v.std(axis=1, keepdims=True) + 1e-9
            buf.append((v - mu) / sd)
            if len(buf) * v.shape[0] > nfr * 3:
                break
    V = np.vstack(buf)
    if V.shape[0] > nfr:
        V = V[rng.choice(V.shape[0], nfr, replace=False)]
    dl = DictionaryLearning(n_components=min(K, V.shape[1]), alpha=alpha,
                            max_iter=40, random_state=seed, fit_algorithm="cd",
                            transform_algorithm="omp", n_jobs=1)
    dl.fit(V)
    D = dl.components_.T
    D /= (np.linalg.norm(D, axis=0, keepdims=True) + 1e-12)
    mu = V.mean(axis=0)
    return D, mu


def blocks_of(ds, nb=18):
    """把通道下标切成 nb 个近似等长的块（代替原方法的行/列）。"""
    nch = ds.nch
    edges = np.linspace(0, nch, nb + 1).astype(int)
    return [np.arange(edges[i], edges[i + 1]) for i in range(nb)
            if edges[i + 1] > edges[i]]


def pick(mode, nch, B, blocks, prev_energy, rng, t):
    if mode == "regular":
        off = (t * B) % max(nch, 1)
        return (np.arange(B) * max(1, nch // B) + off) % nch
    if mode == "random":
        return rng.choice(nch, size=B, replace=False)
    if mode == "binary":
        # 二分：一半预算给"前半区"，一半细分——用固定分层模式近似
        lvl = int(np.floor(np.log2(max(B, 2))))
        idx = []
        step = max(1, nch // (2 ** lvl))
        idx = (np.arange(B) * step) % nch
        return idx
    # adaptive：按上一帧区块能量分配（ACTS 的 informative-region）
    e = np.maximum(prev_energy, 0.0) + 1e-9
    w = e / e.sum()
    alloc = np.maximum(1, np.round(w * B).astype(int))
    while alloc.sum() > B:
        alloc[int(np.argmax(alloc))] -= 1
    while alloc.sum() < B:
        alloc[int(np.argmax(w))] += 1
    out = []
    for bi, nb_ in enumerate(alloc):
        blk = blocks[bi % len(blocks)]
        if nb_ <= 0 or len(blk) == 0:
            continue
        take = min(nb_, len(blk))
        out.extend(rng.choice(blk, size=take, replace=False).tolist())
    out = np.array(sorted(set(out))[:B], int)
    if out.size < B:
        rest = np.setdiff1d(np.arange(nch), out)
        out = np.concatenate([out, rng.choice(rest, size=B - out.size, replace=False)])
    return out


def run_acts(ds, g, B, D, mu, mode, T=10, seed=0):
    rng = np.random.default_rng(seed)
    recs = R.get(ds)(g)
    blocks = blocks_of(ds, nb=min(18, ds.nreg))
    Rt_by, Rh_by = {}, {}
    nread, nfr = 0, 0
    for j, Rt, Xm in recs:
        W = Rt.shape[1]
        nch = Xm.shape[0]
        Rh = np.zeros((ds.nreg, W))
        prev = np.zeros(nch)
        for t in range(W):
            x = np.asarray(Xm[:, t], float)
            if mode == "adaptive":
                e = np.array([float(prev[blk].sum()) if len(blk) else 0.0
                              for blk in blocks])
                idx = pick(mode, nch, min(B, nch), blocks, e, rng, t)
            else:
                idx = pick(mode, nch, min(B, nch), blocks, None, rng, t)
            y = x[idx]
            A = D[idx, :]
            al = omp(A, y, T)
            xh = np.maximum(D @ al + mu, 0.0)
            prev = xh
            Rh[:, t] = [float(xh[np.asarray(p, int)].sum()) for p in ds.region_pos]
            nread += len(idx)
        Rt_by[j] = np.asarray(Rt, float)
        Rh_by[j] = Rh
        nfr += W
    o = R.score(Rt_by, Rh_by)
    o["sensel"] = nread / max(1, nfr)
    o.pop("per_region", None)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--budget", type=int, default=18)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--K", type=int, default=200)
    ap.add_argument("--modes", default="regular,random,binary,adaptive")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0,
                    help="主种子；逐折种子 = (seed*1000 + 折序号) % 997，进程间可复现")
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)[: args.folds]
    kpos = {k: i for i, k in enumerate(sorted(ds.folds))}   # 稳定折序号
    B = args.budget
    res = {}
    base = json.load(open(HERE / "R28_BASE_PERFOLD.json", encoding="utf-8"))[tag]
    bm = {str(k): min(a, b) for k, a, b in
          zip(base["folds"], base["half2_mean"], base["half2_ucb"])}
    for g in keys:
        tr = [k for k in ds.folds if k != g]
        t1 = time.time()
        sd = (args.seed * 1000 + kpos[g]) % 997          # 稳定，不依赖 str hash
        D, mu = fit_dict(ds, tr, K=args.K, seed=sd % 97)
        row = {}
        for mode in args.modes.split(","):
            o = run_acts(ds, g, B, D, mu, mode, T=args.T, seed=sd % 91)
            row[mode] = round(o["M4a"], 5)
            row["_s_" + mode] = round(o["sensel"], 2)
        res[str(g)] = row
        print(tag, g, {k: v for k, v in row.items() if not k.startswith("_")},
              f"{time.time()-t1:.0f}s", flush=True)
    summ = {"db": tag, "budget": B, "T": args.T, "K": args.K, "seed": args.seed,
            "perfold": res, "wall_s": round(time.time() - t0, 1),
            "note": "ACTS-REIMPL: mechanism faithful, interface adapted (see header)"}
    for mode in args.modes.split(","):
        v = np.array([res[k][mode] for k in res])
        b = np.array([bm[k] for k in res])
        summ[mode] = {"mean": round(float(v.mean()), 5),
                      "rel": round(float((v - b).mean() / b.mean()), 4),
                      "win": f"{int((v < b).sum())}/{len(v)}"}
    print(json.dumps({k: v for k, v in summ.items() if k != "perfold"},
                     ensure_ascii=False, indent=1))
    (HERE / f"R29A_ACTS_{tag}_b{B}{args.tag}.json").write_text(
        json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", f"R29A_ACTS_{tag}_b{B}{args.tag}.json")


if __name__ == "__main__":
    main()

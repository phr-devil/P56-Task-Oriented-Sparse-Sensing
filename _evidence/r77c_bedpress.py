# -*- coding: utf-8 -*-
"""R77-C · §5 外部验证：BedPress（压力垫 → 11 个压力质心）。

数据
----
`_data_staging/R55/bedpress_cfg.npz`（Zenodo 10.5281/zenodo.21714898, CC BY 4.0）
325 个静态配置 = 13 受试者 × 5 床垫 × 5 试次；压力图 26×64；标签 11 个质心坐标。
原 R55 缓存里 13000 帧是帧级抽样，帧间相关 0.996–1.0（伪重复），故这里只用
静态配置，**每受试者 25 个独立配置**。

任务与 SLP 的关系
----------------
同一个"稀疏多粒度测量 → 空间量预测"结构，但**原生任务、原生分辨率、原生主体
划分**完全不同：SLP 是 14 关节（身体坐标），BedPress 是 11 个压力质心（垫面
坐标）。因此**不把两者像素误差直接比较**，只检验方法论层面的可复现性：

1. 同标量预算下，"空间覆盖（region_mean）"是否仍优于"区内细节（sub2x2/region_stats）"；
2. 任务导向布局是否仍优于能量序 / 均匀 / 随机；
3. 联合粒度—布局搜索是否仍有增益。

设计侧/评价侧同样分离：布局只在训练受试者内部的设计验证集上选，外层受试者
只用于冻结评价。
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r77c_common as CM           # noqa: E402

NPZ = os.path.join(HERE, "..", "_data_staging", "R55", "bedpress_cfg.npz")
NH, NW = 13, 8                     # 区域网格
RH, CW = 26 // NH, 64 // NW        # 2 × 8 = 16 px / 区
NRG = NH * NW
PER = {"point": 1, "region_mean": 1, "region_stats": 3, "sub2x2": 4}
LOW = ("region_mean", "region_stats", "sub2x2")
UP = {"region_mean": "region_stats", "region_stats": "sub2x2", "sub2x2": None}
DOWN = {"sub2x2": "region_stats", "region_stats": "region_mean", "region_mean": None}


def load():
    z = np.load(NPZ, allow_pickle=True)
    return (np.asarray(z["P"], np.float32), np.asarray(z["C11"], np.float32),
            np.asarray(z["sid"]).astype(int), np.asarray(z["matt"]).astype(int),
            np.asarray(z["trial"]).astype(int))


def block(r):
    i, j = divmod(int(r), NW)
    return slice(i * RH, (i + 1) * RH), slice(j * CW, (j + 1) * CW)


def feats(P, layout, gran):
    """按逐区粒度测一批帧，返回 (n, sum per)。"""
    out = []
    for r, g in zip(layout, gran):
        ys, xs = block(r)
        blk = P[:, ys, xs].astype(np.float64)
        n = blk.shape[0]
        f = blk.reshape(n, -1)
        if g == "point":
            out.append(blk[:, RH // 2, CW // 2][:, None])
        elif g == "region_mean":
            out.append(f.mean(1)[:, None])
        elif g == "sub2x2":
            h2, w2 = RH // 2, CW // 2
            qs = [blk[:, :h2, :w2], blk[:, :h2, w2:], blk[:, h2:, :w2], blk[:, h2:, w2:]]
            out.append(np.stack([q.reshape(n, -1).mean(1) for q in qs], 1))
        elif g == "region_stats":
            out.append(np.stack([f.mean(1), f.max(1), f.std(1)], 1))
        else:
            raise ValueError(g)
    return np.concatenate(out, 1) if out else np.zeros((P.shape[0], 0))


def energy_order(P):
    x = P.reshape(len(P), NH, RH, NW, CW).mean((0, 2, 4)).reshape(-1)
    return np.argsort(-x)


def uniform_layout(k):
    pts = np.array([[i, j] for i in range(NH) for j in range(NW)], float)
    c = np.array([(NH - 1) / 2.0, (NW - 1) / 2.0])
    sel = [int(np.argmin(((pts - c) ** 2).sum(1)))]
    d = ((pts - pts[sel[0]]) ** 2).sum(1)
    while len(sel) < k:
        nxt = int(np.argmax(d))
        sel.append(nxt)
        d = np.minimum(d, ((pts - pts[nxt]) ** 2).sum(1))
    return sel


class Fit:
    """固定 α 的岭回归（目标已按训练侧标准差归一化）。"""

    def __init__(self, alpha=1.0):
        self.a = float(alpha)

    def fit(self, X, Y):
        self.mu = X.mean(0)
        sd = X.std(0)
        sd[sd < 1e-6] = 1.0          # 常数列（无接触区）不做标准化，避免数值爆炸
        self.sd = sd
        Z = np.hstack([(X - self.mu) / self.sd, np.ones((len(X), 1))])
        A = Z.T @ Z + self.a * np.eye(Z.shape[1])
        A[-1, -1] -= self.a
        self.W = np.linalg.solve(A, Z.T @ Y)
        return self

    def predict(self, X):
        Z = np.hstack([(X - self.mu) / self.sd, np.ones((len(X), 1))])
        return Z @ self.W


def err_px(pred, Y, scale):
    """pred/Y: (n,11,2) 原始单位。返回逐配置欧氏误差（原始单位）。"""
    d = np.linalg.norm((pred - Y) * scale, axis=-1)
    return d.mean(1)


def cost(gran):
    return int(sum(PER[g] for g in gran))


def run_fold(fold, n_folds=5, budget=12, seed=0):
    P, C, sid, _m, _t = load()
    subs = np.unique(sid)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(subs))
    te_s = set(subs[perm[fold::n_folds]].tolist())
    tr_m = np.array([s not in te_s for s in sid])
    te_m = ~tr_m
    tr_subs = np.unique(sid[tr_m])
    vs = np.random.RandomState(2026).permutation(len(tr_subs))
    n_val = max(1, int(round(len(tr_subs) * 0.25)))
    val_s = set(tr_subs[vs[:n_val]].tolist())
    dtr = tr_m & np.array([s not in val_s for s in sid])
    dva = tr_m & np.array([s in val_s for s in sid])

    x = np.log1p(P)
    mu, sd = x[dtr].mean(0), x[dtr].std(0) + 1e-9
    xn = (x - mu) / sd
    scale = np.array([C[:, :, 0].std(), C[:, :, 1].std()])      # 归一化尺度
    Yn = (C - C[dtr].reshape(-1, 2).mean(0)) / scale

    def mk(mask):
        return xn[mask], Yn[mask].reshape(-1, 11 * 2)

    Xd, Yd = mk(dtr)
    Xv, Yv = mk(dva)
    Xt, Yt = mk(te_m)
    prior = Yn[dtr].reshape(-1, 2).mean(0)
    Yva = Yn[dva]
    zi = float(np.mean(np.linalg.norm(np.repeat(prior[None, None], 11, 1) - Yva,
                                      axis=-1).mean(1)))

    cache = {}

    def score(lay, gran):
        key = (tuple(lay), tuple(gran))
        if key in cache:
            return cache[key]
        if cost(gran) > budget or not lay:
            cache[key] = np.inf
            return np.inf
        f = Fit(1.0).fit(feats(Xd, lay, gran), Yd)
        pred = f.predict(feats(Xv, lay, gran)).reshape(len(Yva), 11, 2)
        e = float(np.mean(err_px(pred, Yva, scale)))
        cache[key] = e
        return e

    # ---- 基线
    eo = energy_order(xn[dtr])
    lays = {"energy": (eo[:budget].tolist(), ["region_mean"] * budget),
            "uniform": (uniform_layout(budget), ["region_mean"] * budget)}
    lays["random"] = (np.random.RandomState(7).choice(NRG, budget, replace=False).tolist(),
                      ["region_mean"] * budget)
    # 固定粒度贪心
    lay, gran = [], []
    while len(lay) < budget:
        best = None
        for r in range(NRG):
            if r in lay:
                continue
            e = score(lay + [r], gran + ["region_mean"])
            if best is None or e < best[0]:
                best = (e, r)
        lay.append(best[1])
        gran.append("region_mean")
    lays["greedy_fixed"] = (lay, gran)
    # 联合（换区 + 粒度升级/降级）
    jl, jg, cur = list(lay), list(gran), score(lay, gran)
    for _ in range(6):
        best = None
        pool = [r for r in range(NRG) if r not in jl]
        for i in range(len(jl)):
            for r in np.random.RandomState(11 + i).choice(pool, size=min(12, len(pool)),
                                                          replace=False):
                nl = list(jl)
                nl[i] = int(r)
                if len(set(nl)) != len(nl):
                    continue
                e = score(nl, jg)
                if best is None or e < best[0]:
                    best = (e, nl, list(jg))
        for i, g in enumerate(jg):
            for up in (UP[g], DOWN[g]):
                if up is None:
                    continue
                ng = list(jg)
                ng[i] = up
                if cost(ng) > budget:
                    continue
                e = score(jl, ng)
                if best is None or e < best[0]:
                    best = (e, list(jl), ng)
        if best is not None and best[0] < cur - 1e-9:
            jl, jg, cur = best[1], best[2], best[0]
        else:
            break
    lays["jago"] = (jl, jg)

    rows = {}
    for name, (l, g) in lays.items():
        f = Fit(1.0).fit(feats(Xd, l, g), Yd)
        pred = f.predict(feats(Xt, l, g)).reshape(len(Yt), 11, 2) * scale + \
            C[dtr].reshape(-1, 2).mean(0)
        e = err_px(pred, C[te_m], np.array([1.0, 1.0]))
        rows[name] = {"err_px": float(np.mean(e)), "err_sd": float(np.std(e, ddof=1)),
                      "per_subject": {int(s): float(np.mean(e[sid[te_m] == s]))
                                      for s in sorted(te_s)},
                      "design_err": float(score(l, g)),
                      "layout": l, "gran": g, "scalars": cost(g), "k": len(l)}
    return {"fold": fold, "n_train": int(tr_m.sum()), "n_test": int(te_m.sum()),
            "zero_info_norm": zi, "rows": rows,
            "test_subjects": sorted(int(s) for s in te_s)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="R77C_BEDPRESS.json")
    a = ap.parse_args()
    cells = [run_fold(f, a.folds, a.budget) for f in range(a.folds)]
    names = list(cells[0]["rows"])
    summ = {}
    for n in names:
        vals = [c["rows"][n]["err_px"] for c in cells]
        summ[n] = {"err_px": float(np.mean(vals)),
                   "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                   "per_fold": vals,
                   "scalars": cells[0]["rows"][n]["scalars"],
                   "k": cells[0]["rows"][n]["k"],
                   "gran_mix": {g: cells[0]["rows"][n]["gran"].count(g)
                                for g in set(cells[0]["rows"][n]["gran"])}}
    CM.save_json({"version": "r77c-bedpress-v1",
                  "task": "26x64 压力图 → 11 个压力质心（原始单位欧氏距离）",
                  "source": "Zenodo 10.5281/zenodo.21714898 (CC BY 4.0), 325 静态配置",
                  "grid": [NH, NW], "block_px": [RH, CW], "budget": a.budget,
                  "note": "交叉任务不比较像素误差；只检验方法论可复现性",
                  "zero_info_norm": float(np.mean([c["zero_info_norm"] for c in cells])),
                  "summary": summ, "cells": cells}, a.out)
    print("\n=== BedPress（13 受试者 5 折，主体隔离；原始单位误差）===")
    for n in names:
        s = summ[n]
        print("  %-14s %.3f ± %.3f  scalars=%d k=%d %s"
              % (n, s["err_px"], s["sd"], s["scalars"], s["k"], s["gran_mix"]))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
r"""R70 · 任务 5：固定 k、改变纵向位置与形状的密度控制实验。

问题：R69 观测到"k≤8 向足侧更贵、k≥12 向头侧更贵"，但 k 与覆盖密度（`n_neigh` 12.4→26.2）
在观测数据里完全混杂。这里**固定 k=12、固定形状**（⇒ 内部密度完全相同），只平移位置，
把"位置效应"与"密度效应"分开。

形状（内部 4-邻域密度固定，与位置无关）：
  blk2x6  2 行 × 6 列（满宽）   —— 内部密度最高
  blk3x4  3 行 × 4 列
  blk6x2  6 行 × 2 列
  disp    12 个孤立区（行 0/2/4/6/8/10 × 列 0/3 平移）—— 内部密度最低

每折 13 个布局 × 5 条件（标称 / 整布局上下 / 半区上下）。两端都评，独立缓存。

输出 r62_out/DENS70_f{F}.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DEST = os.path.join(HERE, "r62_out")

import r70_lib as X            # noqa: E402

NR, NC = 12, 6


def tile(kind, r0, c0=0):
    out = []
    if kind == "blk2x6":
        for i in range(2):
            for j in range(6):
                out.append((r0 + i) * NC + j)
    elif kind == "blk3x4":
        for i in range(3):
            for j in range(4):
                out.append((r0 + i) * NC + c0 + j)
    elif kind == "blk6x2":
        for i in range(6):
            for j in range(2):
                out.append((r0 + i) * NC + c0 + j)
    elif kind == "disp":
        for i in range(0, 12, 2):
            for j in (0, 3):
                out.append(i * NC + j)
    else:
        raise ValueError(kind)
    out = sorted(set(r for r in out if 0 <= r // NC < NR and 0 <= r % NC < NC))
    return out


def layouts():
    L = []
    for r0 in (0, 2, 4, 6, 8, 10):
        L.append(("blk2x6@%d" % r0, tile("blk2x6", r0)))
    for r0 in (0, 6):
        for c0 in (0, 2):
            L.append(("blk6x2@%d,%d" % (r0, c0), tile("blk6x2", r0, c0)))
    for r0 in (0, 6):
        L.append(("blk3x4@%d" % r0, tile("blk3x4", r0, 0)))
    for r0 in (0, 6):
        L.append(("disp@%d" % r0, sorted(set(r + r0 * NC if r + r0 * NC < 72 else r
                                            for r in tile("disp", 0)))))
    return [(nm, sorted(set(l))) for nm, l in L if len(set(l)) == 12]


def density(lay):
    s = set(lay)
    nb = []
    for r in lay:
        i, j = divmod(r, NC)
        nb.append(sum(1 for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
                      if 0 <= i + di < NR and 0 <= j + dj < NC
                      and (i + di) * NC + j + dj in s))
    out = set()
    for r in lay:
        i, j = divmod(r, NC)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            i2, j2 = i + di, j + dj
            if 0 <= i2 < NR and 0 <= j2 < NC and (i2 * NC + j2) not in s:
                out.add(i2 * NC + j2)
    return float(np.mean(nb)), len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--test-frames", type=int, default=2000, dest="test_frames")
    ap.add_argument("--inner-frames", type=int, default=400, dest="inner_frames")
    a = ap.parse_args()

    F = a.fold
    t0 = time.time()
    ds, tr, te, dside, tside, meta = X.make_sides70(
        F, threads=a.threads, test_frames=a.test_frames, inner_frames=a.inner_frames,
        tag="-dn")
    L = layouts()
    print("[fold %d] %d 个控制布局" % (F, len(L)), flush=True)
    res = {"fold": F, "rows": []}
    for nm, lay in L:
        i = np.array([divmod(r, NC)[0] for r in lay])
        top = [lay[j] for j in np.argsort(i)[:6]]
        conds = [("nom", None, "nom", {}),
                 ("sh-1_+0", ("shift", -1, 0), "whole", {"dir": "up", "S": lay}),
                 ("sh+1_+0", ("shift", 1, 0), "whole", {"dir": "dn", "S": lay}),
                 ("pt0.5_-1_+0", ("sshift", top, -1, 0), "partial",
                  {"dir": "up", "S": top, "m": 6}),
                 ("pt0.5_+1_+0", ("sshift", top, 1, 0), "partial",
                  {"dir": "dn", "S": top, "m": 6})]
        D = X.blk_of(dside, lay, conds)
        T = X.blk_of(tside, lay, conds)
        dside.flush()
        tside.flush()
        dn, nn = density(lay)
        res["rows"].append({"name": nm, "layout": lay, "density": dn, "n_neigh": nn,
                            "mean_row": float(np.mean(i)), "D": D, "T": T})
        print("  %-12s 密度 %.2f  邻区 %2d  行均值 %.1f  %.0fs"
              % (nm, dn, nn, np.mean(i), time.time() - t0), flush=True)
    res["timing_s"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(DEST, "DENS70_f%d.json" % F), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("saved DENS70_f%d.json %.0fs" % (F, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

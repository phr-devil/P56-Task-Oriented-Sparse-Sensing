# -*- coding: utf-8 -*-
r"""R70 · 逐区条件敏感度（k=4 全部候选）：一阶基向量。

对每个候选布局 L 的每个区 r、每个方向 ±1 行，测 Δ(L → L 仅 r 移动)。
这给出**无条件噪声**的一阶基：任意子集 S 的一阶预测 = Σ_{r∈S} b_r，无需再抽 S。
k=4 ⇒ 每候选 8 次前向（与 plainrob 的 5 次同量级）。

输出 r62_out/REG4_f{F}.json（缓存 tag -rg，独立于其他实验）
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


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--test-frames", type=int, default=2000, dest="test_frames")
    ap.add_argument("--inner-frames", type=int, default=400, dest="inner_frames")
    a = ap.parse_args()

    F, k = a.fold, a.k
    t0 = time.time()
    E = jl(os.path.join(DEST, "E69_f%d.json" % F))
    full = E["k"]["k%d" % k]["full"]
    ds, tr, te, dside, tside, meta = X.make_sides70(
        F, threads=a.threads, test_frames=a.test_frames, inner_frames=a.inner_frames,
        tag="-rg")
    print("[fold %d k=%d] %d 候选 × %d 条件" % (F, k, len(full), 2 * k), flush=True)
    res = {"fold": F, "k": k, "rows": []}
    for ci, c in enumerate(full):
        lay = [int(x) for x in c["layout"]]
        conds = []
        for r in lay:
            for dr, tag in ((-1, "up"), (1, "dn")):
                i, j = divmod(r, 6)
                if not (0 <= i + dr < 12):
                    continue
                conds.append(("ss%d_%+d_+0" % (r, dr), ("sshift", [r], dr, 0), "single",
                              {"dir": tag, "S": [r]}))
        D = X.blk_of(dside, lay, conds)
        T = X.blk_of(tside, lay, conds)
        res["rows"].append({"idx": ci, "layout": lay, "D": D, "T": T})
        dside.flush()
        tside.flush()
        print("  [%2d/%2d] %.0fs" % (ci + 1, len(full), time.time() - t0), flush=True)
    res["timing_s"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(DEST, "REG4_f%d.json" % F), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("saved REG4_f%d.json %.0fs" % (F, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

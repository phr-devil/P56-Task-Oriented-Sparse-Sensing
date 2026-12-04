# -*- coding: utf-8 -*-
r"""R70 · 部分偏移（差模）评估：给候选池**全部**布局补 3 个"半区偏移"条件。

物理动机：贴片脱落/滑动通常只影响**部分**区，R67–R69 用的 5 个条件全是**整布局**位移（共模）。
若共模与差模对不同布局的排序不同，则此前的"鲁棒重排"优化的是错误的风险轴。

条件：随机一半区（按固定种子）× 向上/向下/横向，f = 0.5。
两端都评，缓存独立（tag 后缀 -pt），不与上下文实验的 npz 冲突。

输出 r62_out/PART70_f{F}_k{k}.json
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

DIRS = [(-1, 0), (1, 0), (0, 1)]
# 未见差模条件（R70 补测）：方向与子集都与已测的 3 个条件不同，
# 用于检验"差模收益是否只是拟合了它自己那 3 个条件"。
DIRS_ALT = [(-1, 0), (1, 0), (0, -1)]


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--draws", type=int, default=1)
    ap.add_argument("--test-frames", type=int, default=2000, dest="test_frames")
    ap.add_argument("--inner-frames", type=int, default=400, dest="inner_frames")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed-base", type=int, default=500, dest="seed_base")
    ap.add_argument("--alt-dirs", action="store_true", dest="alt_dirs")
    a = ap.parse_args()

    DIRS_USE = DIRS_ALT if a.alt_dirs else DIRS
    F, k = a.fold, a.k
    t0 = time.time()
    E = jl(os.path.join(DEST, "E69_f%d.json" % F))
    full = E["k"]["k%d" % k]["full"]
    ds, tr, te, dside, tside, meta = X.make_sides70(
        F, threads=a.threads, test_frames=a.test_frames, inner_frames=a.inner_frames,
        tag="-pt")
    print("[fold %d k=%d] %d 个候选，%d 个条件/候选（seed_base=%d, alt_dirs=%s）"
          % (F, k, len(full), len(DIRS_USE), a.seed_base, a.alt_dirs), flush=True)

    res = {"fold": F, "k": k, "seed_base": a.seed_base, "alt_dirs": bool(a.alt_dirs),
           "conds": ["pt0.5_%+d_%+d" % (dr, dc) for dr, dc in DIRS_USE],
           "rows": []}
    plans = []
    for ci, c in enumerate(full):
        lay = [int(x) for x in c["layout"]]
        m = max(1, len(lay) // 2)
        S = sorted(np.random.default_rng(a.seed_base + F * 31 + k + ci)
                   .permutation(lay)[:m].tolist())
        plans.append(S)

    for ci, c in enumerate(full):
        lay = [int(x) for x in c["layout"]]
        S = plans[ci]
        conds = [("pt0.5_%+d_%+d" % (dr, dc), ("sshift", S, dr, dc), "partial",
                  {"dir": "up" if dr < 0 else ("dn" if dr > 0 else "col"), "S": S, "m": len(S)})
                 for dr, dc in DIRS_USE]
        D = X.blk_of(dside, lay, conds)
        T = X.blk_of(tside, lay, conds)
        res["rows"].append({"idx": ci, "layout": lay, "S": S, "D": D, "T": T})
        dside.flush()
        tside.flush()
        if (ci + 1) % 5 == 0:
            print("  [%2d/%2d] %.0fs" % (ci + 1, len(full), time.time() - t0), flush=True)

    res["timing_s"] = round(time.time() - t0, 1)
    name = a.out or ("PART70_f%d_k%d.json" % (F, k))
    json.dump(res, open(os.path.join(DEST, name), "w", encoding="utf-8"), ensure_ascii=False)
    print("saved %s %.0fs" % (name, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

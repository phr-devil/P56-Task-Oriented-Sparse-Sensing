# -*- coding: utf-8 -*-
r"""R70 · 给上下文实验的基准布局补评"未见扰动"（6 个从未参与任何选择的强度/方向）。

复用 CTX70_f{F}.json 里已选的基准布局；把结果追加到同一文件（键 `U`）。
缓存与 r70_ctx_eval 共用 D70/T70 npz，重复条件自动命中。

输出：就地更新 r62_out/CTX70_f{F}.json（加 "U" 字段）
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
import r68_lib as B            # noqa: E402

UNSEEN = [("shift", 1, 1), ("shift", -1, -1), ("shift", 2, 0),
          ("shift", -2, 0), ("shift", 0, 2), ("noise", 0.30)]

# 未见但"部分偏移"的条件：强度 1 行的对角/横向 + 半区偏移，用于检验共同模/差模
PARTIAL = [(0.5, 1, 0), (0.5, -1, 0), (0.5, 0, 1)]


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--test-frames", type=int, default=2000, dest="test_frames")
    ap.add_argument("--inner-frames", type=int, default=400, dest="inner_frames")
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()

    F, k = a.fold, a.k
    p = os.path.join(DEST, "CTX70_f%d_k%d.json" % (F, k))
    d = jl(p)
    t0 = time.time()
    ds, tr, te, dside, tside, meta = X.make_sides70(
        F, threads=a.threads, test_frames=a.test_frames, inner_frames=a.inner_frames)
    print("[fold %d k=%d] %d 个基准布局" % (F, k, len(d["bases"])), flush=True)

    for bi, b in enumerate(d["bases"]):
        lay = [int(x) for x in b["layout"]]
        conds = [("sh%+d_%+d" % (u[1], u[2]) if u[0] == "shift" else "nz%.2f" % u[1],
                  u, "unseen", {"dir": "diag" if u[1] and u[2] else ("h" if u[2] else "v2"),
                                "S": lay}) for u in UNSEEN]
        if a.partial:
            rng = np.random.default_rng(900 + bi)
            for frac, dr, dc in PARTIAL:
                m = max(2, int(round(frac * len(lay))))
                S = sorted(rng.permutation(lay)[:m].tolist())
                key = "pt%.1f_%+d_%+d" % (frac, dr, dc)
                conds.append((key, ("sshift", S, dr, dc), "partial",
                              {"dir": "up" if dr < 0 else ("dn" if dr > 0 else "col"),
                               "S": S, "m": m}))
        D = X.blk_of(dside, lay, conds)
        T = X.blk_of(tside, lay, conds)
        b["U"] = D
        b["UT"] = T
        dside.flush()
        tside.flush()
        print("  [%2d/%2d] %d 条件  %.0fs" % (bi + 1, len(d["bases"]), len(conds),
                                              time.time() - t0), flush=True)

    d["unseen_conds"] = [c[0] for c in conds]
    json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("updated %s  %.0fs" % (os.path.basename(p), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

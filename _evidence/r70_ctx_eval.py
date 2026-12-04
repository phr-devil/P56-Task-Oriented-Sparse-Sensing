# -*- coding: utf-8 -*-
r"""R70 · 上下文实验的评估器（任务 2 的训练数据 + 任务 3 的阶数曲线）。

对每个 (fold, k) 取 B 个**基准布局**（按池内设计侧标称误差分位取，覆盖好/中/差三档），
对每个基准布局评：
  nom · 整布局 ±1 行（共模）· **逐区单移 ±1 行**（一阶，布局内条件损伤）
  · 随机子集 m∈{2,3,k/2,k-1} × 2 抽样 · 交替区 · 连续块（二阶/高阶/结构）
两端都评（设计侧 = 严格嵌套 4 模型；测试侧 = 留出折模型）。

断点：npz 缓存按 (layout|cond) 去重，重跑自动续；JSON 每折一个文件。
输出 r62_out/CTX70_f{F}.json
"""
import argparse
import json
import os
import re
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


def pick_bases(pool, nb, seed=0):
    """按 D_nom 分位取 nb 个布局，兼顾"最好"一段（用于与 E69 交叉校验）。"""
    rows = sorted(pool, key=lambda r: r["D_nom"])
    n = len(rows)
    idx = sorted(set([int(round((n - 1) * i / (nb - 1))) for i in range(nb)]))
    return [rows[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--nb", type=int, default=12, dest="nb")
    ap.add_argument("--nb-multi", type=int, default=4, dest="nb_multi")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--test-frames", type=int, default=2000, dest="test_frames")
    ap.add_argument("--inner-frames", type=int, default=400, dest="inner_frames")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    F, k = a.fold, a.k
    t0 = time.time()
    E = jl(os.path.join(DEST, "E69_f%d.json" % F))
    ktag = "k%d" % k
    ds, tr, te, dside, tside, meta = X.make_sides70(
        F, threads=a.threads, test_frames=a.test_frames, inner_frames=a.inner_frames)
    print("[fold %d k=%d] design %d 帧/%d 人 · test %d 帧/%d 人 (%.0fs)"
          % (F, k, meta["n_design_frames"], meta["n_design_subj"],
             meta["n_test_frames"], meta["n_test_subj"], time.time() - t0), flush=True)

    bases = pick_bases(E["k"][ktag]["pool"], a.nb)
    res = {"fold": F, "k": k, "meta": {"n_design_frames": meta["n_design_frames"],
                                       "n_design_subj": meta["n_design_subj"],
                                       "n_test_frames": meta["n_test_frames"],
                                       "n_test_subj": meta["n_test_subj"],
                                       "inner_frames": a.inner_frames,
                                       "test_frames": a.test_frames},
           "bases": []}
    for bi, b in enumerate(bases):
        lay = [int(x) for x in b["layout"]]
        multi = bi < a.nb_multi
        conds = X.conds_for(lay, multi=multi, seed=17 * F + bi)
        D = X.blk_of(dside, lay, conds)
        T = X.blk_of(tside, lay, conds)
        res["bases"].append({"layout": lay, "src": b["src"], "D_nom_pool": b["D_nom"],
                             "T_nom_pool": b["T_nom"], "multi": multi,
                             "patches": b["patches"], "n_neigh": b["n_neigh"],
                             "e_sum": b["e_sum"], "e_min": b["e_min"], "e_max": b["e_max"],
                             "ebdry": b["ebdry"], "D": D, "T": T})
        dside.flush()
        tside.flush()
        print("  [%2d/%2d] k=%d base %s  %d 条件  D_nom=%.3f  %.0fs"
              % (bi + 1, len(bases), k, ",".join(str(x) for x in lay[:3]) + "…",
                 len(conds), D["nom"]["err"], time.time() - t0), flush=True)

    # 与 E69 交叉校验：同一 (layout, nom/whole) 必须逐位一致
    chk = []
    full = {",".join(str(int(x)) for x in c["layout"]): c for c in E["k"][ktag]["full"]}
    for bb in res["bases"]:
        key = ",".join(str(int(x)) for x in bb["layout"])
        if key in full:
            c = full[key]
            for side, ref in (("D", c["D"]), ("T", c["T"])):
                for cd in ("nom", "sh-1_+0", "sh+1_+0"):
                    if cd in bb[side] and cd in ref:
                        chk.append(abs(bb[side][cd]["err"] - ref[cd]["err"]))
    res["consistency_max_abs"] = float(max(chk)) if chk else None
    print("  [check] 与 E69 重合条件的最大绝对差 = %s (n=%d)"
          % (res["consistency_max_abs"], len(chk)), flush=True)

    res["timing_s"] = round(time.time() - t0, 1)
    name = a.out or ("CTX70_f%d_k%d.json" % (F, k))
    json.dump(res, open(os.path.join(DEST, name), "w", encoding="utf-8"), ensure_ascii=False)
    print("saved %s  %.0fs" % (name, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

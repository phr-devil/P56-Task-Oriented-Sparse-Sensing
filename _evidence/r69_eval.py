# -*- coding: utf-8 -*-
r"""R69 · 双端评估（两阶段）。

阶段 1（全池）：候选池每个布局在 (设计侧=严格嵌套, 评估侧=留出折) 各评**标称**一次。
阶段 2（类内）：按**设计侧**标称排序取前 n2 个，补评其余 5 个扰动条件（两端都补）。
  ⇒ 选择只用设计侧信息；评估侧的扰动值只用于读数与 oracle。

输出 E69_f{F}.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r69_lib as K                # noqa: E402

DEST = K.DEST


def geom(lay, meanE):
    nb = set()
    for r in lay:
        i, j = divmod(int(r), K.NC)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            i2, j2 = i + di, j + dj
            if 0 <= i2 < K.NR and 0 <= j2 < K.NC and (i2 * K.NC + j2) not in lay:
                nb.add(i2 * K.NC + j2)
    return {"n_neigh": len(nb),
            "ebdry": float(np.mean([meanE[r] for r in nb])) if nb else 0.0,
            "e_sum": float(np.sum([meanE[r] for r in lay])),
            "e_min": float(np.min([meanE[r] for r in lay])),
            "e_max": float(np.max([meanE[r] for r in lay])),
            "patches": K.patches(lay)}


def blk(side, lay, conds):
    out = {}
    for cond in conds:
        st = side.stats(lay, cond)
        out[K.B.pkey(cond)] = {"err": st["err"], "q90": st["q90"], "worst": st["worst"],
                               "per_sub": [None if np.isnan(v) else float(v)
                                           for v in st["per_sub"]]}
    return out


def run_fold(F, ks, threads, test_frames, inner_frames, nswap1, nswap2, n2, tau, conds, out):
    t0 = time.time()
    ds, tr, te, dside, tside, meta = K.make_sides(F, threads=threads,
                                                  test_frames=test_frames,
                                                  inner_frames=inner_frames)
    meanE = meta["meanE"]
    print("[fold %d] design %d 帧/%d 人 · test %d 帧/%d 人 (%.0fs)"
          % (F, meta["n_design_frames"], meta["n_design_subj"],
             meta["n_test_frames"], meta["n_test_subj"], time.time() - t0), flush=True)
    res = {"fold": F,
           "meta": {"n_design_frames": meta["n_design_frames"],
                    "n_design_subj": meta["n_design_subj"],
                    "n_test_frames": meta["n_test_frames"],
                    "n_test_subj": meta["n_test_subj"],
                    "inner_frames": inner_frames, "test_frames": test_frames},
           "conds": [K.B.pkey(c) for c in conds], "k": {}}
    for k in ks:
        c = K.build_cand(F, k, meanE, nswap1, nswap2)
        pool = c["cand"]
        rows = []
        for item in pool:
            lay = item["layout"]
            d = geom(lay, meanE)
            st_d = dside.stats(lay, None)
            st_t = tside.stats(lay, None)
            rows.append({"layout": lay, "src": item["src"],
                         "D_nom": st_d["err"], "T_nom": st_t["err"], "q90_T": st_t["q90"],
                         "patches": d["patches"], "n_neigh": d["n_neigh"], "ebdry": d["ebdry"],
                         "e_sum": d["e_sum"], "e_min": d["e_min"], "e_max": d["e_max"]})
        rows.sort(key=lambda r: r["D_nom"])
        best = rows[0]["D_nom"]
        n_cls = sum(1 for r in rows if r["D_nom"] <= best + tau)
        sel = rows[:min(n2, len(rows))]
        print("    k=%-2d 池 %d · 类(设计侧 τ=%.2f) %d · 阶段2 %d · 设计最优 %.3f  (%.0fs)"
              % (k, len(rows), tau, n_cls, len(sel), best, time.time() - t0), flush=True)
        full = []
        for i, r in enumerate(sel):
            lay = r["layout"]
            full.append({"layout": lay, "src": r["src"], "in_class": r["D_nom"] <= best + tau,
                         "geom": {kk: r[kk] for kk in ("patches", "n_neigh", "ebdry",
                                                       "e_sum", "e_min", "e_max")},
                         "D": blk(dside, lay, conds), "T": blk(tside, lay, conds)})
            if (i + 1) % 10 == 0:
                print("      %2d/%2d %.0fs" % (i + 1, len(sel), time.time() - t0), flush=True)
        res["k"]["k%d" % k] = {
            "universe": c["universe"], "base": c["base"],
            "n_pool": len(rows), "n_class_design": n_cls, "best_design_nom": best,
            "pool": rows, "full": full}
        dside.flush()
        tside.flush()
        print("[fold %d] k=%-2d 完成 池=%d 明细=%d  %.0fs"
              % (F, k, len(rows), len(full), time.time() - t0), flush=True)
    res["timing_s"] = round(time.time() - t0, 1)
    name = out or ("E69_f%d.json" % F)
    json.dump(res, open(os.path.join(DEST, name), "w", encoding="utf-8"), ensure_ascii=False)
    print("saved %s  %.0fs" % (name, time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0")
    ap.add_argument("--ks", default="4,6,8,12,16")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--test-frames", type=int, default=2000, dest="test_frames")
    ap.add_argument("--inner-frames", type=int, default=400, dest="inner_frames")
    ap.add_argument("--nswap1", type=int, default=80)
    ap.add_argument("--nswap2", type=int, default=15)
    ap.add_argument("--n2", type=int, default=34)
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    for F in [int(x) for x in a.folds.split(",")]:
        run_fold(F, [int(x) for x in a.ks.split(",")], a.threads, a.test_frames,
                 a.inner_frames, a.nswap1, a.nswap2, a.n2, a.tau, list(K.CONDS), a.out)


if __name__ == "__main__":
    main()

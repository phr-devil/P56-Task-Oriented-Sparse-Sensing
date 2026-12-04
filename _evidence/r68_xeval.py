# -*- coding: utf-8 -*-
r"""R68-D · 公共候选集上的全折评估矩阵（供留一折前瞻验证）

R68-A 的候选池是**逐折**生成的，无法做"在其它折上设计、在这一折验证"。
本脚本把各折等价类的并集整理成一个**公共候选集**，在全部 5 折的同一评估帧集上重评，
得到 (布局 × 折 × 扰动) 的完整矩阵。

扰动条件（7 个，覆盖三类）：
  nom            标称
  sh+1_+0/-1_+0  纵向偏移 1 个区域（体轴向）
  sh+0_+1        横向偏移 1 个区域（左右）
  nz0.20         读数噪声 σ=0.2
  dp_maxE/minE   去掉布局中能量最高/最低的区域且未检出（单点失效）

产物：X68_f{F}.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r68_lib as B               # noqa: E402
import r65_layout as LY           # noqa: E402
import r55_sparse as SP           # noqa: E402

DEST = B.DEST
CONDS = [None, ("shift", 1, 0), ("shift", -1, 0), ("shift", 0, 1), ("noise", 0.2)]


def load_classes(folds, k):
    """返回 {布局元组: [(fold, nom, robust_mean, patches, ebdry, layout)]}"""
    acc = {}
    for F in folds:
        p = os.path.join(DEST, "POOL68_f%d.json" % F)
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))["per_fold"]["f%d" % F]["k"].get("k%d" % k)
        if not d:
            continue
        # 同时并入基线序列（即使不在类内，用于对照）
        for c in d["class"]:
            key = tuple(sorted(c["layout"]))
            acc.setdefault(key, []).append(
                (F, c["nom"], c["robust_mean"], c["patches"], c["ebdry"], c["layout"]))
    return acc


def pick(acc, cap=40):
    rows = []
    for key, lst in acc.items():
        noms = [x[1] for x in lst]
        robs = [x[2] for x in lst]
        rows.append({"key": key, "layout": lst[0][5], "n_fold": len(lst),
                     "nom": float(np.mean(noms)), "rob": float(np.mean(robs))})
    rows.sort(key=lambda r: r["nom"])
    sel = rows[:cap]
    rest = [r for r in rows if r not in sel]
    rest.sort(key=lambda r: r["rob"])
    for r in rest:
        if len(sel) >= cap:
            break
        if r["key"] not in {s["key"] for s in sel}:
            sel.append(r)
    return [{k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()} for r in sel]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--ks", default="6,12")
    ap.add_argument("--cap", type=int, default=40)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    res = {"frames": a.frames, "conds": [B.pkey(c) for c in CONDS] + ["dp_maxE", "dp_minE"],
           "per_fold": {}}
    t00 = time.time()
    for F in folds:
        t0 = time.time()
        ds, tr, te, net, prior, meanE = B.load(F, threads=a.threads)
        idx = LY.spread(te, a.frames)
        pe = B.PertProbe(net, ds, idx, prior,
                         os.path.join(DEST, "X68_f%d.npz" % F), tag="ev%d" % a.frames)
        out = {"n_frames": int(len(idx)), "n_subj": int(len(pe.usid)), "k": {}}
        for k in [int(x) for x in a.ks.split(",")]:
            acc = load_classes([0, 1, 2, 3, 4], k)   # 公共候选集必须读全部折，与 --folds 无关
            cand = pick(acc, a.cap)
            have = {tuple(sorted(c["layout"])) for c in cand}
            o67 = json.load(open(os.path.join(DEST, "ORD67_f%d.json" % F), encoding="utf-8"))["orders"]
            o66 = json.load(open(os.path.join(DEST, "ORD66_f%d.json" % F), encoding="utf-8"))["orders"]
            for nm, seq in (("task_plain", o67["task_plain"]), ("task_lcb", o67["task_lcb"]),
                            ("seeded", o67["task_seeded_lcb"]), ("energy", o66["energy"]),
                            ("task_strict", o66.get("task_strict", [])),
                            ("p16", o66.get("task_p16", []))):
                if len(seq) < k:
                    continue
                lay = [int(x) for x in seq[:k]]
                key = tuple(sorted(lay))
                if len(set(lay)) == k and key not in have:
                    have.add(key)
                    cand = cand + [{"key": key, "layout": lay, "src": "base/" + nm}]
            kk = {}
            for c in cand:
                lay = [int(x) for x in c["layout"]]
                e = {"nom": pe.stats(lay, None)}
                for cond in CONDS[1:]:
                    e[B.pkey(cond)] = pe.stats(lay, cond)
                hi = int(max(lay, key=lambda r: meanE[r]))
                lo = int(min(lay, key=lambda r: meanE[r]))
                e["dp_maxE"] = pe.stats(lay, ("drop", hi, "unknown"))
                e["dp_minE"] = pe.stats(lay, ("drop", lo, "unknown"))
                for nm in list(e):
                    e[nm] = {"err": e[nm]["err"], "q90": e[nm]["q90"],
                             "worst": e[nm]["worst"],
                             "per_sub": {int(s): None if np.isnan(v) else float(v)
                                         for s, v in zip(pe.usid, e[nm]["per_sub"])}}
                kk[",".join(str(x) for x in lay)] = e
            out["k"]["k%d" % k] = kk
            pe.flush()
            print("[fold %d] k=%-2d %d 候选 %.0fs" % (F, k, len(kk), time.time() - t0), flush=True)
        res["per_fold"]["f%d" % F] = out
        print("[fold %d] done %.0fs" % (F, time.time() - t0), flush=True)
    name = a.out or ("X68_f%s.json" % a.folds.replace(",", ""))
    json.dump(res, open(os.path.join(DEST, name), "w", encoding="utf-8"), ensure_ascii=False)
    print("saved %s %.0fs" % (name, time.time() - t00))


if __name__ == "__main__":
    main()

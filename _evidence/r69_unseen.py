# -*- coding: utf-8 -*-
r"""R69 · T4 未见扰动的验证：对 SEL69.json 选中的布局补评 CONDS_UNSEEN。

未见条件（选择阶段从未使用）：对角 ±(1,1)、行 ±2、列 +2、噪声 σ=0.30。
输出 U69_f{F}.json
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
KS = ("k4", "k12")   # 两个极端体制：k4 唯一正效应档 / k12 符号反转 + 设计侧可预测性最差档
METHODS = ("nomopt", "ecrw", "proxy", "proxyL", "plainrob",
           "base/task_plain", "base/task_strict")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--test-frames", type=int, default=2000, dest="test_frames")
    ap.add_argument("--inner-frames", type=int, default=400, dest="inner_frames")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    F = a.fold
    sel = json.load(open(os.path.join(DEST, "SEL69.json"), encoding="utf-8"))["sel"]
    t0 = time.time()
    ds, tr, te, dside, tside, meta = K.make_sides(F, threads=a.threads,
                                                  test_frames=a.test_frames,
                                                  inner_frames=a.inner_frames)
    res = {"fold": F, "conds": [K.B.pkey(c) for c in K.CONDS_UNSEEN], "k": {}}
    for ktag in KS:
        if ktag not in sel or str(F) not in sel[ktag]:
            continue
        todo = {}
        for m in METHODS:
            if m in sel[ktag][str(F)]:
                lay = [int(x) for x in sel[ktag][str(F)][m]["layout"]]
                todo[",".join(str(x) for x in lay)] = lay
        out = {}
        for key, lay in todo.items():
            e = {"layout": lay}
            for side_name, side in (("D", dside), ("T", tside)):
                e[side_name] = {}
                for cond in [None] + list(K.CONDS_UNSEEN):
                    st = side.stats(lay, cond)
                    e[side_name][K.B.pkey(cond)] = {
                        "err": st["err"], "q90": st["q90"], "worst": st["worst"],
                        "per_sub": [None if np.isnan(v) else float(v) for v in st["per_sub"]]}
            out[key] = e
            print("  %s %d 区  %.0fs" % (ktag, len(lay), time.time() - t0), flush=True)
        res["k"][ktag] = out
        dside.flush()
        tside.flush()
    res["timing_s"] = round(time.time() - t0, 1)
    name = a.out or ("U69_f%d.json" % F)
    json.dump(res, open(os.path.join(DEST, name), "w", encoding="utf-8"), ensure_ascii=False)
    print("saved %s %.0fs" % (name, time.time() - t0))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
r"""R71 · 真实失效轴上的选择实验（压轴）。

动机：R70/R71 的"差模"（`sshift`）测的是**滑动**，而真实贴片失效是**脱落**。
PERT71 已证明两者不同量级（k=12、丢 6 区 +23.9% vs 移 6 区 +5.1%，比值 4.6×），
且**排序几乎不相关**（ρ=0.042）。因此"扰动感知重排无效"这个结论不能直接外推到失效。

本脚本在**完整候选池**（34 个/折）上测失效条件，使"按失效鲁棒性选布局"成为可检验的问题：
  条件：丢 alt 子集 / 丢 blk 子集 / 丢行序首区（单片脱落，最贴近实际）
  然后由 `r71_alg4.py` 比较 nomopt / failrob / diffrob3 / rob6 在失效轴上的表现。

输出 FAIL71_f{F}.json
"""
import argparse
import json
import os
import time

import numpy as np

import r71_lib as X

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def jd(p, o):
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def s2(st, **kw):
    def f(x):
        x = float(x)
        return None if not np.isfinite(x) else x
    d = {"err": f(st["err"]), "q90": f(st["q90"]), "worst": f(st["worst"]),
         "per_sub": [f(x) for x in st["per_sub"]]}
    d.update(kw)
    return d


def conds_fail(lay):
    out = []
    for rule in ("alt", "blk"):
        S = X.subset_rule(lay, rule)
        out.append((X.pkey71(("dropm", S, "hidden")), ("dropm", S, "hidden"),
                    "fail", {"rule": rule, "m": len(S), "S": S}))
    S1 = X.subset_rule(lay, "blk", frac=0.25)[:1]
    if S1:
        out.append((X.pkey71(("dropm", S1, "hidden")), ("dropm", S1, "hidden"),
                    "fail", {"rule": "one", "m": 1, "S": S1}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--test-frames", type=int, default=2000, dest="test_frames")
    ap.add_argument("--inner-frames", type=int, default=400, dest="inner_frames")
    a = ap.parse_args()

    F, k = a.fold, a.k
    t0 = time.time()
    E = jl(os.path.join(DEST, "E69_f%d.json" % F))
    full = E["k"]["k%d" % k]["full"]
    ds, tr, te, dside, tside, meta = X.make_sides71(
        F, threads=a.threads, test_frames=a.test_frames, inner_frames=a.inner_frames, tag="")
    print("[fold %d k=%d] %d 候选 · 失效条件 3/候选" % (F, k, len(full)), flush=True)

    res = {"fold": F, "k": k, "rows": []}
    for ci, c in enumerate(full):
        lay = [int(x) for x in c["layout"]]
        D, T = {}, {}
        for key, pert, grp, m in conds_fail(lay):
            D[key] = s2(dside.stats(lay, pert), group=grp, **m)
            T[key] = s2(tside.stats(lay, pert), group=grp, **m)
        res["rows"].append({"idx": ci, "layout": lay, "D": D, "T": T})
        if (ci + 1) % 8 == 0:
            dside.flush()
            tside.flush()
            print("  [%2d/%2d] %.0fs" % (ci + 1, len(full), time.time() - t0), flush=True)

    res["audit"] = {"n_forward_test": int(tside.calls), "n_forward_design": int(dside.calls),
                    "design": dside.drop_audit()}
    dside.flush()
    tside.flush()
    jd(os.path.join(DEST, "FAIL71_f%d.json" % F), res)
    print("saved FAIL71_f%d.json  %.0fs  前向 T=%d D=%d"
          % (F, time.time() - t0, tside.calls, dside.calls), flush=True)


if __name__ == "__main__":
    main()

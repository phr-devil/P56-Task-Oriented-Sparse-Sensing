# -*- coding: utf-8 -*-
r"""R71 · 四类扰动对照：whole / partial / zeromean / failure。

R70 只测了前两类（`shift` = 共模、`sshift` = S 内同向），并把它们当作"两条轴"。
本脚本补上后两类，检验"两轴"是否其实是"四类"：

  whole    整布局位移          —— 相对几何不变，净平移 ≠ 0
  partial  S 内同向位移        —— 相对几何被破坏，净平移 ≠ 0
  zeromean S 内上下等数        —— 相对几何被破坏，**净平移 = 0**（纯形变）
  failure  S 内丢失读数        —— 不是位移，是信息缺失

若 partial 与 zeromean 的损伤量级/排序一致 ⇒ "破坏相对几何"是机制；
若 failure 与 partial 明显不同 ⇒ 此前把"脱落"当"滑动"建模是错的。

在 CTX 的 16 个基准布局（k=12）上补测，复用已有 whole/single/subset 条件。
输出 PERT71_f{F}.json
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


def conds4(lay):
    out = []
    for rule in ("alt", "blk"):
        pr, bad = X.valid_zeromean(lay, rule)
        if pr and bad == 0:
            out.append((X.pkey71(("mshift", pr, "zm")), ("mshift", pr, "zm"),
                        "zeromean", {"rule": rule, "m": len(pr),
                                     "S": sorted(r for r, _, _ in pr)}))
    for rule in ("alt", "blk"):
        S = X.subset_rule(lay, rule)
        for mode, tg in (("hidden", "h"), ("known", "k")):
            out.append((X.pkey71(("dropm", S, mode)), ("dropm", S, mode),
                        "failure", {"rule": rule, "mode": tg, "m": len(S), "S": S}))
    S1 = X.subset_rule(lay, "alt")[:1]
    if S1:
        out.append((X.pkey71(("dropm", S1, "hidden")), ("dropm", S1, "hidden"),
                    "failure", {"rule": "one", "mode": "h", "m": 1, "S": S1}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--test-frames", type=int, default=2000, dest="test_frames")
    ap.add_argument("--inner-frames", type=int, default=400, dest="inner_frames")
    a = ap.parse_args()

    F = a.fold
    t0 = time.time()
    C = jl(os.path.join(DEST, "CTX70_f%d_k12.json" % F))
    ds, tr, te, dside, tside, meta = X.make_sides71(
        F, threads=a.threads, test_frames=a.test_frames, inner_frames=a.inner_frames, tag="")
    print("[fold %d] %d 基准布局 · 补测 zeromean/failure" % (F, len(C["bases"])), flush=True)

    res = {"fold": F, "k": C["k"], "rows": []}
    for bi, b in enumerate(C["bases"]):
        lay = [int(x) for x in b["layout"]]
        cd = conds4(lay)
        D = {"nom": s2(dside.stats(lay, None))}
        T = {"nom": s2(tside.stats(lay, None))}
        for key, pert, grp, m in cd:
            D[key] = s2(dside.stats(lay, pert), group=grp, **m)
            T[key] = s2(tside.stats(lay, pert), group=grp, **m)
        res["rows"].append({"bi": bi, "layout": lay, "multi": b.get("multi"),
                            "D": D, "T": T})
        print("  [%2d/%2d] %s" % (bi + 1, len(C["bases"]), " ".join(
            "%s=%.2f" % (k, v["err"]) for k, v in T.items() if v["err"] is not None)), flush=True)
        dside.flush()
        tside.flush()

    res["audit"] = {"n_forward_test": int(tside.calls), "n_forward_design": int(dside.calls),
                    "design_audit": dside.drop_audit()}
    jd(os.path.join(DEST, "PERT71_f%d.json" % F), res)
    print("saved PERT71_f%d.json  %.0fs  前向 T=%d D=%d"
          % (F, time.time() - t0, tside.calls, dside.calls), flush=True)


if __name__ == "__main__":
    main()

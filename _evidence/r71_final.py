# -*- coding: utf-8 -*-
r"""R71 · DiffRob 最终验证：确定性共同子集 + 3/6 次前向 + 同成本基线。

修 R70 的一处口径：`PART70`/`PART2` 的子集是**逐候选随机抽样**（含 ci），
因此"移哪些区"在候选间不同 —— 这本身就是 §2.3 测得 ρ≈0.1 的那个噪声源。
本轮子集由**布局结构规则**确定（alt/blk/tail），对所有候选是同一个规则。

条件表（每候选）：
  选择用 6  = alt×{↑,↓,→} + blk×{↑,↓,→}          （确定性、可重复）
  未见   4  = tail×{↑,↓,→} + mix(alt↑ + tail∖alt↓) （新规则 + 混合方向）
  零均值 2  = zm-alt{↑,↓}（净平移为 0 的纯形变）
  nom       = 1
共 13 条件/候选。

输出 FIN71_f{F}.json
"""
import argparse
import json
import os
import time

import numpy as np

import r71_lib as X

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")

DIRS3 = ((-1, 0, "up"), (1, 0, "dn"), (0, 1, "rt"))


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def jd(p, o):
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def s2(st, **kw):
    """stats -> JSON 安全（nan -> None，ndarray -> list）。"""
    def f(x):
        x = float(x)
        return None if not np.isfinite(x) else x
    d = {"err": f(st["err"]), "q90": f(st["q90"]), "worst": f(st["worst"]),
         "per_sub": [f(x) for x in st["per_sub"]]}
    d.update(kw)
    return d


def conditions(lay):
    """返回 [(pkey, pert, group)]，group ∈ sel/unseen/zm。"""
    out = []
    for rule in ("alt", "blk"):
        S = X.subset_rule(lay, rule)
        for dr, dc, tg in DIRS3:
            out.append((X.pkey71(("sshift", S, dr, dc)), ("sshift", S, dr, dc),
                        "sel", {"rule": rule, "dir": tg, "S": S}))
    S = X.subset_rule(lay, "tail")
    for dr, dc, tg in DIRS3:
        out.append((X.pkey71(("sshift", S, dr, dc)), ("sshift", S, dr, dc),
                    "unseen", {"rule": "tail", "dir": tg, "S": S}))
    alt = set(X.subset_rule(lay, "alt"))
    tail = X.subset_rule(lay, "tail")
    pairs = [(r, -1, 0) for r in sorted(alt)] + [(r, 1, 0) for r in tail if r not in alt]
    out.append((X.pkey71(("mshift", pairs, "mx")), ("mshift", pairs, "mx"), "unseen",
                {"rule": "mix", "dir": "mix", "S": sorted(alt | set(tail))}))
    for rule in ("alt",):
        pr, bad = X.valid_zeromean(lay, rule)
        if bad == 0 and pr:
            out.append((X.pkey71(("mshift", pr, "zm")), ("mshift", pr, "zm"), "zm",
                        {"rule": rule, "dir": "zm", "S": sorted(r for r, _, _ in pr)}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--test-frames", type=int, default=2000, dest="test_frames")
    ap.add_argument("--inner-frames", type=int, default=400, dest="inner_frames")
    ap.add_argument("--limit", type=int, default=0, help="冒烟用：只跑前 N 个候选")
    a = ap.parse_args()

    F, k = a.fold, a.k
    t0 = time.time()
    E = jl(os.path.join(DEST, "E69_f%d.json" % F))
    full = E["k"]["k%d" % k]["full"]
    if a.limit:
        full = full[:a.limit]
    ds, tr, te, dside, tside, meta = X.make_sides71(
        F, threads=a.threads, test_frames=a.test_frames, inner_frames=a.inner_frames,
        tag="")
    print("[fold %d k=%d] %d 候选 · %d 帧(T) / %d 帧(D)"
          % (F, k, len(full), a.test_frames, a.inner_frames), flush=True)

    res = {"fold": F, "k": k, "n_cand": len(full), "rows": [], "audit": {}}
    for ci, c in enumerate(full):
        lay = [int(x) for x in c["layout"]]
        conds = conditions(lay)
        blkD, blkT = {}, {}
        for key, pert, grp, m in [("nom", None, "nom", {})] + conds:
            blkD[key] = s2(dside.stats(lay, pert), group=grp, **m)
            blkT[key] = s2(tside.stats(lay, pert), group=grp, **m)
        res["rows"].append({
            "idx": ci, "layout": lay,
            "rules": {r: X.subset_rule(lay, r) for r in ("alt", "blk", "tail")},
            "D": blkD, "T": blkT})
        if (ci + 1) % 6 == 0:
            dside.flush()
            tside.flush()
            print("  [%2d/%2d] %.0fs" % (ci + 1, len(full), time.time() - t0), flush=True)

    res["audit"] = {"design": dside.drop_audit(), "test": tside.drop_audit(),
                    "n_forward_test": int(tside.calls), "n_forward_design": int(dside.calls)}
    dside.flush()
    tside.flush()
    jd(os.path.join(DEST, "FIN71_f%d.json" % F), res)
    nb = sum(1 for _, v in res["audit"]["test"].items() if v.get("dropped", 0) > 0)
    print("saved FIN71_f%d.json  %.0fs  越界条件 %d  前向 T=%d D=%d"
          % (F, time.time() - t0, nb, tside.calls, dside.calls), flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
r"""R68-B · 子模性的定量测量（替代 R67 的"违例率 0/1%"）

R67 用"平均边际降幅"报告违例率，这既不是子模性的定义，也无法区分"真违反"与"分辨率以下"。
本脚本直接测两个标准量：

  1) 递减回报（DR）：对 A ⊂ B、r ∉ B，应有 v(A,r) ≥ v(B,r)，
     其中 v(S,r) = f(S) − f(S∪{r})（f = 平均误差，越小越好）。
     报告违例占比、违例幅度（px），并以 0.25 px 作为"可分辨"阈值分开统计。
  2) 子模性比 γ（Das & Kempe 2011）：
     γ_{A,B} = Σ_{i∈B\A} v(A,{i}) / [f(A) − f(A∪B)]，γ=1 即加性，γ≥1 违反。

固定帧集 1000 帧；A 取 rank-24 候选中随机 2 个，B=A∪2 个，r 随机。
产物：SUBMOD68_f{F}.json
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

DEST = B.DEST


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--triples", type=int, default=60)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = {"frames": a.frames, "per_fold": {}}
    t00 = time.time()
    for F in [int(x) for x in a.folds.split(",")]:
        t0 = time.time()
        ds, tr, te, net, prior, meanE = B.load(F, threads=a.threads)
        idx = LY.spread(te, a.frames)
        pe = B.PertProbe(net, ds, idx, prior,
                         os.path.join(DEST, "S68_f%d.npz" % F), tag="ev%d" % a.frames)
        o67 = json.load(open(os.path.join(DEST, "ORD67_f%d.json" % F), encoding="utf-8"))["orders"]
        o66 = json.load(open(os.path.join(DEST, "ORD66_f%d.json" % F), encoding="utf-8"))["orders"]
        pool = []
        for seq in (o67["task_plain"], o66.get("task_strict", []),
                    o66.get("task_p16", []), o66["energy"]):
            if not seq:
                continue
            for r in seq[:6]:
                if int(r) not in pool:
                    pool.append(int(r))
        for r in o66["energy"][:12]:
            if int(r) not in pool:
                pool.append(int(r))
        pool = pool[:24]
        rng = np.random.default_rng(500 + F)
        rows = []
        for _ in range(a.triples):
            A = sorted(rng.choice(pool, 2, replace=False).tolist())
            rest = [x for x in pool if x not in A]
            Bs = sorted(A + rng.choice(rest, 2, replace=False).tolist())
            out = [x for x in pool if x not in Bs]
            if not out:
                continue
            r = int(rng.choice(out))
            fA = pe.stats(A)["err"]
            fB = pe.stats(Bs)["err"]
            fAr = pe.stats(sorted(A + [r]))["err"]
            fBr = pe.stats(sorted(Bs + [r]))["err"]
            vA = fA - fAr
            vB = fB - fBr
            extra = [x for x in Bs if x not in A]
            v_i = [fA - pe.stats(sorted(A + [i]))["err"] for i in extra]
            fAB = fB
            denom = fA - fAB
            gam = (sum(v_i) / denom) if abs(denom) > 1e-9 else np.nan
            rows.append({"A": A, "B": Bs, "r": r, "fA": fA, "fB": fB, "fAr": fAr, "fBr": fBr,
                         "vA": vA, "vB": vB, "dr": vB - vA,
                         "gamma": None if not np.isfinite(gam) else float(gam),
                         "denom": denom})
        res["per_fold"]["f%d" % F] = rows
        pe.flush()
        vA = np.array([q["vA"] for q in rows])
        vB = np.array([q["vB"] for q in rows])
        print("[fold %d] n=%d  vA %.3f±%.3f  vB %.3f±%.3f  违例 %d/%d  %.0fs"
              % (F, len(rows), vA.mean(), vA.std(ddof=1), vB.mean(), vB.std(ddof=1),
                 int((vB > vA).sum()), len(rows), time.time() - t0), flush=True)
    res["timing_s"] = round(time.time() - t00, 1)
    name = a.out or ("SUBMOD68_f%s.json" % a.folds.replace(",", ""))
    json.dump(res, open(os.path.join(DEST, name), "w", encoding="utf-8"), ensure_ascii=False)
    print("saved %s %.0fs" % (name, time.time() - t00))


if __name__ == "__main__":
    main()

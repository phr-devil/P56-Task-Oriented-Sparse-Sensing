# -*- coding: utf-8 -*-
r"""R68-C/D · 预算曲线（k≤32）× 可靠性口径

R67 的 k*(ε) 只到 k=16 且只有标称口径；R68 要求"给定目标精度 + 可靠性要求的最小观测设计"。
本脚本把序列延长到 32 位，在 k ∈ {4,6,8,10,12,16,20,24,28,32} 上取四种条件：

  nom          标称
  sh+1_+0      纵向偏移 1 个区域（体轴向）
  sh+0_+1      横向偏移 1 个区域
  nz0.20       读数噪声 σ=0.2

序列：energy（数据自由基线）、task_plain（R67 严格 OOF 贪心）、p16、strict32。
k>16 由 energy 序列补足（R67 §2.3：k>12 边际 <0.4 px，序内次序不作结论）。

产物：RK68_f{F}.json（逐 k / 序列 / 条件 / 受试者误差）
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
CONDS = [None, ("shift", 1, 0), ("shift", 0, 1), ("noise", 0.2)]


def extend(src, e, k=32):
    s = []
    for r in list(src) + list(e):
        if int(r) not in s:
            s.append(int(r))
        if len(s) >= k:
            break
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--ks", default="4,6,8,10,12,16,20,24,28,32")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    KS = [int(x) for x in a.ks.split(",")]
    res = {"frames": a.frames, "ks": KS, "conds": [B.pkey(c) for c in CONDS], "per_fold": {}}
    t00 = time.time()
    for F in [int(x) for x in a.folds.split(",")]:
        t0 = time.time()
        ds, tr, te, net, prior, meanE = B.load(F, threads=a.threads)
        idx = LY.spread(te, a.frames)
        pe = B.PertProbe(net, ds, idx, prior,
                         os.path.join(DEST, "R68c_f%d.npz" % F), tag="ev%d" % a.frames)
        o67 = json.load(open(os.path.join(DEST, "ORD67_f%d.json" % F), encoding="utf-8"))["orders"]
        o66 = json.load(open(os.path.join(DEST, "ORD66_f%d.json" % F), encoding="utf-8"))["orders"]
        e = [int(x) for x in o66["energy"]]
        seqs = {"energy": e,
                "task_plain": extend([int(x) for x in o67["task_plain"]], e),
                "strict32": extend([int(x) for x in o66["task_strict"]]
                                   + [int(x) for x in o67["task_plain"]], e)}
        if len(o66.get("task_p16", [])) >= 4:
            seqs["p16"] = extend([int(x) for x in o66["task_p16"]], e)
        out = {"n_frames": int(len(idx)), "n_subj": int(len(pe.usid)), "k": {}}
        for k in KS:
            kk = {}
            for nm, s in seqs.items():
                if len(s) < k:
                    continue
                lay = s[:k]
                cc = {}
                for cond in CONDS:
                    st = pe.stats(lay, cond)
                    cc[B.pkey(cond)] = {
                        "err": st["err"], "q90": st["q90"], "worst": st["worst"],
                        "per_sub": {int(sid): (None if np.isnan(v) else float(v))
                                    for sid, v in zip(pe.usid, st["per_sub"])}}
                kk[nm] = {"layout": lay, "cond": cc}
            out["k"]["k%d" % k] = kk
            print("  k=%-2d " % k + " ".join(
                "%s %.2f(q90 %.2f)" % (nm, kk[nm]["cond"]["nom"]["err"],
                                       kk[nm]["cond"]["nom"]["q90"]) for nm in kk), flush=True)
        res["per_fold"]["f%d" % F] = out
        pe.flush()
        print("[fold %d] %.0fs" % (F, time.time() - t0), flush=True)
    res["timing_s"] = round(time.time() - t00, 1)
    name = a.out or ("RK68_f%s.json" % a.folds.replace(",", ""))
    json.dump(res, open(os.path.join(DEST, name), "w", encoding="utf-8"), ensure_ascii=False)
    print("saved %s %.0fs" % (name, time.time() - t00))


if __name__ == "__main__":
    main()

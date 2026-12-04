# -*- coding: utf-8 -*-
r"""R68-C · Q90 预算曲线扩展到 k=32

R67 的 k*(ε) 只到 k=16，q90 口径在 ε≤13 px 处"不可达"。本脚本把序列延长到 32 位，
在 2000 帧评估集上取 k ∈ {12,16,20,24,28,32}，输出逐受试者误差（供受试者级 q90 与配对自助）。

序列延长规则（无新搜索，避免为尾部再跑一遍贪心）：
  energy32  = energy 原始 72 长序列
  plain32   = task_plain(16) + energy 序列补足
  strict32  = task_strict(12) + task_plain 余部 + energy 补足
  p16_32    = task_p16(12) + energy 补足
k>16 时各序列的边际 <0.4 px（R67 §2.3），序内次序差异不作为结论。

产物：ORD68_f{F}.json（延长的序列）、Q90_68_f{F}.json（逐 k/逐序列/逐受试者）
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


def extend(seqs, k=32):
    """按"前缀优先、energy 补足"构造长度 k 的序列。"""
    e = seqs["energy"]
    out = {}
    for nm, src in (("energy32", e), ("plain32", seqs["task_plain"]),
                    ("strict32", seqs["task_strict"] + seqs["task_plain"]),
                    ("p16_32", seqs["task_p16"])):
        s = []
        for r in list(src) + list(e):
            if int(r) not in s:
                s.append(int(r))
            if len(s) >= k:
                break
        out[nm] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--eval-frames", type=int, default=2000, dest="eval_frames")
    ap.add_argument("--ks", default="12,16,20,24,28,32")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    KS = [int(x) for x in a.ks.split(",")]
    res = {"ks": KS, "per_fold": {}, "timing": {}}
    t00 = time.time()
    for F in [int(x) for x in a.folds.split(",")]:
        t0 = time.time()
        ds, tr, te, net, prior, meanE = B.load(F, threads=a.threads)
        idx = LY.spread(te, a.eval_frames)
        pe = B.PertProbe(net, ds, idx, prior,
                         os.path.join(DEST, "Q68_f%d.npz" % F), tag="ev%d" % a.eval_frames)
        o67 = json.load(open(os.path.join(DEST, "ORD67_f%d.json" % F), encoding="utf-8"))["orders"]
        o66 = json.load(open(os.path.join(DEST, "ORD66_f%d.json" % F), encoding="utf-8"))["orders"]
        seqs = {"energy": [int(x) for x in o66["energy"]],
                "task_plain": [int(x) for x in o67["task_plain"]],
                "task_strict": [int(x) for x in o66["task_strict"]],
                "task_p16": [int(x) for x in o66["task_p16"]]}
        ext = extend(seqs, 32)
        json.dump({"fold": F, "orders": ext,
                   "note": "R68 延长序列：k>16 由 energy 补足，无新搜索"},
                  open(os.path.join(DEST, "ORD68_f%d.json" % F), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        row = {}
        for k in KS:
            kk = {}
            for nm, s in ext.items():
                if len(s) < k:
                    continue
                st = pe.stats(s[:k], None)
                ps = {int(sid): float(v) for sid, v in zip(pe.usid, st["per_sub"])
                      if not np.isnan(v)}
                kk[nm] = {"layout": s[:k], "err": st["err"], "q90": st["q90"],
                          "worst": st["worst"], "med": st["med"], "per_sub": ps}
            if "energy32" in kk:
                be = kk["energy32"]["err"]
                for nm in kk:
                    kk[nm]["rel_vs_energy_pct"] = (kk[nm]["err"] / be - 1) * 100
                    kk[nm]["q90_vs_energy_pct"] = (kk[nm]["q90"] / kk["energy32"]["q90"] - 1) * 100
            row["k%d" % k] = kk
            print("  k=%-2d " % k + " ".join(
                "%s %.2f/%.2f" % (nm.replace("32", ""), kk[nm]["err"], kk[nm]["q90"])
                for nm in kk), flush=True)
        res["per_fold"]["f%d" % F] = {"n_frames": int(len(idx)), "n_subj": int(len(pe.usid)),
                                      "k": row}
        res["timing"]["f%d" % F] = round(time.time() - t0, 1)
        pe.flush()
        print("[fold %d] %.0fs" % (F, time.time() - t0), flush=True)
    res["timing"]["total_s"] = round(time.time() - t00, 1)
    name = a.out or ("Q90_68_f%s.json" % a.folds.replace(",", ""))
    json.dump(res, open(os.path.join(DEST, name), "w", encoding="utf-8"), ensure_ascii=False)
    print("saved %s %.0fs" % (name, time.time() - t00))


if __name__ == "__main__":
    main()

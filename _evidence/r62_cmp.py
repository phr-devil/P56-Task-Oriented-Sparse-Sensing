# -*- coding: utf-8 -*-
"""R62-B | 竞争比较：JAPI-V3 vs pflow（强概率流基线）vs gen-flow（R59 生成式），同一测试帧配对

pflow 用 r60_stack.pflow_mean 现算（任何预算都能算，所以 k=1/2 也有基线）；
gen-flow 只有 4 个预算的落盘样本池（KCURVE），因此仅 k=4/10/20/36 可比。
配对统计：逐受试者自助 2000 次（同一测试帧上的同分布重采样）。
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r56_lib as L  # noqa: E402
from r55_data import NJ, joint_err  # noqa: E402
from r60_stack import pflow_mean  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
JN = ["Head", "Neck", "Thorax", "Waist", "Hip", "LThigh", "LShin",
      "LFoot", "RThigh", "RShin", "RFoot", "LHand", "RHand", "?"]
GKEY = {4: "0.05", 10: "0.14", 20: "0.28", 36: "0.5"}


def metric(pred, gt, vis):
    return float(np.mean(np.nanmean(joint_err(pred, gt, vis), axis=1)))


def boot_pair(sub, e_a, e_b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    us = np.unique(sub)
    out = []
    for _ in range(n):
        pick = rng.choice(us, len(us), replace=True)
        idx = np.concatenate([np.where(sub == u)[0] for u in pick])
        va, vb = np.nanmean(e_a[idx]), np.nanmean(e_b[idx])
        out.append((va / vb - 1) * 100)
    out = np.array(out)
    return float(out.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--tag", default="v3_f0s0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    ds = L.Data()
    tr, te = ds.folds(5, 0)[args.fold]
    gt, vis = ds.J[te], ds.V[te] > 0
    sub = ds.sid[te]
    zj = np.load(os.path.join(DEST, "pred_%s.npz" % args.tag))
    assert np.array_equal(zj["te"], te), "测试帧不一致"

    def pk(k):
        for key in ("pk%d" % k, "k%d" % k):
            if key in zj.files:
                return zj[key].astype(np.float32)
        raise KeyError("missing budget k=%d in pred_%s.npz" % (k, args.tag))
    res = {"fold": args.fold, "tag": args.tag, "budget": {}}
    for k in [1, 2, 4, 10, 20, 36, 72]:
        b = k / 72.0
        Pj = pk(k)
        Pf, _ = pflow_mean(ds, args.fold, b)
        row = {"err_japi": metric(Pj, gt, vis), "err_pflow": metric(Pf, gt, vis),
               "frac": k / 72.0, "k": k}
        base, bname = Pf, "pflow"
        gk = GKEY.get(k)
        if gk is not None:
            fz = os.path.join(HERE, "r59_out", "KCURVE_f%d_b%g.npz" % (args.fold, float(gk)))
            if os.path.exists(fz):
                zz = np.load(fz, allow_pickle=True)
                Qg = zz["PA"].astype(np.float32).mean(0)
                row["err_genflow"] = metric(Qg, gt, vis)
                if row["err_genflow"] < row["err_pflow"]:
                    base, bname = Qg, "genflow"
        row["best_baseline"] = bname
        row["err_best_baseline"] = metric(base, gt, vis)
        ea = np.nanmean(joint_err(Pj, gt, vis), 1)
        eb = np.nanmean(joint_err(base, gt, vis), 1)
        m, lo, hi = boot_pair(sub, ea, eb)
        row["japi_vs_best_pct"] = (row["err_japi"] / row["err_best_baseline"] - 1) * 100
        row["japi_vs_best_boot"] = [m, lo, hi]
        row["n_subject_win"] = int(np.sum([
            np.nanmean(joint_err(Pj, gt, vis)[sub == u], 0).mean() <
            np.nanmean(joint_err(base, gt, vis)[sub == u], 0).mean() for u in np.unique(sub)]))
        row["n_subject"] = int(len(np.unique(sub)))
        pj = np.nanmean(joint_err(Pj, gt, vis), 0)
        pb = np.nanmean(joint_err(base, gt, vis), 0)
        row["per_joint"] = {JN[j]: [float(pj[j]), float(pb[j])] for j in range(NJ)}
        res["budget"]["k%d" % k] = row
        print("[%s] k=%-3d JAPI %.5f | pflow %.5f | best %s %.5f | %+.2f%% [%+.2f,%+.2f] win %d/%d"
              % (args.tag, k, row["err_japi"], row["err_pflow"], bname,
                 row["err_best_baseline"], row["japi_vs_best_pct"], lo, hi,
                 row["n_subject_win"], row["n_subject"]), flush=True)
    fo = args.out or "CMP_f%d_%s.json" % (args.fold, args.tag)
    with open(os.path.join(DEST, fo), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved", fo)


if __name__ == "__main__":
    main()

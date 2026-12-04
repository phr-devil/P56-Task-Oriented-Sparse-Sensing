# -*- coding: utf-8 -*-
"""R61 · 竞争比较：JAPI vs pflow vs gen-flow vs R60 组合，配对自助法

所有方法在同一测试帧上评估（折 0 或折 1 的同一批 frames），因此逐受试者配对比较合法，
不需要任何标签拟合。组合方法在这里只作"非可部署"参照（其权重来自测试折内部），
可部署口径见 r61_nested.py。

产物 r61_out/CMP_<fold>.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r56_lib as L  # noqa: E402
from r55_data import NJ, joint_err  # noqa: E402
from r60_stack import apply_w, fit_weights, pflow_mean  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r61_out")
JN = ["Head", "Neck", "Thorax", "Waist", "Hip", "LThigh", "LShin",
      "LFoot", "RThigh", "RShin", "RFoot", "LHand", "RHand", "?"]
BUD = ["0.05", "0.14", "0.28", "0.50"]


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
    ap.add_argument("--tag", default="jc_f0s0")
    args = ap.parse_args()
    ds = L.Data()
    tr, te = ds.folds(5, 0)[args.fold]
    gt, vis = ds.J[te], ds.V[te] > 0
    sub = ds.sid[te]
    zj = np.load(os.path.join(DEST, "JAPI_pred_%s.npz" % args.tag))
    assert np.array_equal(zj["te"], te)
    res = {"fold": args.fold, "tag": args.tag, "budget": {}}
    for b in BUD:
        Pf, te1 = pflow_mean(ds, args.fold, float(b))
        zk = np.load(os.path.join(HERE, "r59_out", "KCURVE_f%d_b%g.npz" % (args.fold, float(b))),
                     allow_pickle=True) if os.path.exists(
            os.path.join(HERE, "r59_out", "KCURVE_f%d_b%g.npz" % (args.fold, float(b)))) else None
        Qg = zk["PA"].astype(np.float32).mean(0) if zk is not None else None
        Pj = zj["p" + b.replace(".", "")]
        row = {"err_japi": metric(Pj, gt, vis)}
        if Qg is not None:
            row["err_pflow"] = metric(Pf, gt, vis)
            row["err_genflow"] = metric(Qg, gt, vis)
            best = np.minimum(metric(Pf, gt, vis), metric(Qg, gt, vis))
            base = Pf if metric(Pf, gt, vis) <= metric(Qg, gt, vis) else Qg
            row["best_baseline"] = "pflow" if base is Pf else "genflow"
            row["err_best_baseline"] = best
            ea = np.nanmean(joint_err(Pj, gt, vis), 1)
            eb = np.nanmean(joint_err(base, gt, vis), 1)
            m, lo, hi = boot_pair(sub, ea, eb)
            row["japi_vs_best_pct"] = (row["err_japi"] / best - 1) * 100
            row["japi_vs_best_boot"] = [m, lo, hi]
            row["n_subject_win"] = int(np.sum([
                np.nanmean(joint_err(Pj, gt, vis)[sub == u], 0).mean() <
                np.nanmean(joint_err(base, gt, vis)[sub == u], 0).mean()
                for u in np.unique(sub)]))
            row["n_subject"] = int(len(np.unique(sub)))
            # 组合（非可部署参照）：JAPI + 另一专家，测试折留一受试者拟权重
            esum, cnt = 0.0, 0
            for u in np.unique(sub):
                ho = sub == u
                if ho.sum() < 20 or (~ho).sum() < 200:
                    continue
                W, _ = fit_weights(Pj, base, gt, ~ho, "l3", vis)
                pr = apply_w(Pj, base, W, "l3")
                esum += metric(pr[ho], gt[ho], vis[ho]) * ho.sum()
                cnt += ho.sum()
            row["stack_japi_plus_best"] = {"err": esum / cnt,
                                           "gain_vs_japi_pct": (esum / cnt / row["err_japi"] - 1) * 100}
            # 逐关节对比（JAPI 与最优基线）
            pj = np.nanmean(joint_err(Pj, gt, vis), 0)
            pb = np.nanmean(joint_err(base, gt, vis), 0)
            row["per_joint"] = {JN[j]: [float(pj[j]), float(pb[j])] for j in range(NJ)}
        res["budget"][b] = row
        print("[%s] b=%s JAPI %.5f | pflow %s genflow %s | vs best %+.2f%% [%+.2f,%+.2f] win %s/%s"
              % (args.tag, b, row["err_japi"],
                 "%.5f" % row["err_pflow"] if "err_pflow" in row else "-",
                 "%.5f" % row["err_genflow"] if "err_genflow" in row else "-",
                 row.get("japi_vs_best_pct", float("nan")),
                 row.get("japi_vs_best_boot", [0, 0, 0])[1], row.get("japi_vs_best_boot", [0, 0, 0])[2],
                 row.get("n_subject_win", "-"), row.get("n_subject", "-")), flush=True)
    with open(os.path.join(DEST, "CMP_f%d_%s.json" % (args.fold, args.tag)), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved CMP_f%d_%s.json" % (args.fold, args.tag))


if __name__ == "__main__":
    main()

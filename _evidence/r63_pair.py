# -*- coding: utf-8 -*-
"""R63 | 受试者级配对比较：任意两组预测（pred_*.npz）的逐预算差额 + 自助 CI

用法：
  python r63_pair.py --a "pred_m_f%ds0.npz" --b "pred_go_f%d.npz" --folds 0,1,2,3,4 --out PAIR_go.json
逐受试者配对（同一受试者同时出现在两路预测中），自助 2000 次重抽受试者，
报告比率差的 95% CI 与胜出受试者数。避免把帧当独立样本。
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r56_lib as L  # noqa: E402
import r63_japi3 as J3  # noqa: E402
from r55_data import joint_err  # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KS = [1, 2, 4, 10, 20, 36, 72]


def pk(z, k):
    for key in ("pk%d" % k, "p%d" % k, "k%d" % k):
        if key in z.files:
            return z[key].astype(np.float64)
    return None


def per_subject(ds, files, k):
    """返回 {(fold, subj): (mean_err, per_joint_err)}"""
    out = {}
    for f, path in files.items():
        z = np.load(path)
        te = z["te"]
        P = pk(z, k)
        gt, vis = ds.J[te], ds.V[te]
        e = joint_err(P, gt, vis)                     # (n,14)
        em = np.nanmean(e, 1)
        sub = np.asarray(ds.sid)[te]
        for s in np.unique(sub):
            m = sub == s
            out[(f, int(s))] = (float(em[m].mean()), np.nanmean(e[m], 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="pred_m_f%ds0.npz")
    ap.add_argument("--b", default="pred_go_f%d.npz")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out", default="PAIR.json")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    ds = L.Data()
    folds = [int(x) for x in a.folds.split(",")]
    fa = {f: os.path.join(DEST, a.a % f) for f in folds}
    fb = {f: os.path.join(DEST, a.b % f) for f in folds}
    fa = {f: p for f, p in fa.items() if os.path.exists(p)}
    fb = {f: p for f, p in fb.items() if os.path.exists(p)}
    common = sorted(set(fa) & set(fb))
    fa = {f: fa[f] for f in common}
    fb = {f: fb[f] for f in common}
    res = {"a": a.a, "b": a.b, "folds": common, "budget": {}}
    rng = np.random.RandomState(0)
    for k in KS:
        A = per_subject(ds, fa, k)
        B = per_subject(ds, fb, k)
        keys = sorted(set(A) & set(B))
        if not keys:
            continue
        ea = np.array([A[x][0] for x in keys])
        eb = np.array([B[x][0] for x in keys])
        # 折内受试者数不同，故按 (fold,subj) 单元配对；自助重抽单元
        rat = []
        for _ in range(a.boot):
            ii = rng.randint(0, len(keys), len(keys))
            rat.append(eb[ii].mean() / ea[ii].mean() - 1)
        rat = np.array(rat) * 100
        pj = np.array([B[x][1] - A[x][1] for x in keys])
        res["budget"]["k%d" % k] = {
            "err_a": float(ea.mean()), "err_b": float(eb.mean()),
            "rel_pct": float((eb.mean() / ea.mean() - 1) * 100),
            "ci95": [float(np.percentile(rat, 2.5)), float(np.percentile(rat, 97.5))],
            "n_wins": int((eb < ea).sum()), "n_units": int(len(keys)),
            "per_joint_delta_pct": {J3.JN[j]: float(np.mean(pj[:, j]) / np.mean(
                [A[x][1][j] for x in keys]) * 100) for j in range(J3.NJ)}}
        r = res["budget"]["k%d" % k]
        print("k=%-3d A %.5f  B %.5f  %+.2f%% [%+.2f,%+.2f]  %d/%d 单元胜"
              % (k, r["err_a"], r["err_b"], r["rel_pct"], r["ci95"][0], r["ci95"][1],
                 r["n_wins"], r["n_units"]), flush=True)
    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()

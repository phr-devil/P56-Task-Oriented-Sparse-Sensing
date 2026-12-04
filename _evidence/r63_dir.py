# -*- coding: utf-8 -*-
"""R63-B | 骨段方向场监督的效果：不只是关节误差，还要看"方向"本身是否变准

T4（R62）已证远端误差主体在**骨段方向**（e_bone > e_j 且与 e_parent 近正交）。
若方向场监督真的起作用，应看到两件事同时发生：
  (1) 腕/踝/小腿的**单位骨向量夹角误差**下降（这是被监督的量）；
  (2) 关节平均欧氏误差下降（这是最终指标），且下降幅度应主要出现在远端。

本脚本对任意两组预测（主配置 vs 加方向监督）做逐预算、逐关节、逐骨段的配对比较。
纯 numpy，只读 pred npz。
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
DIRJ = J3.DIRJ


def pk(z, k):
    for key in ("pk%d" % k, "p%d" % k, "k%d" % k):
        if key in z.files:
            return z[key].astype(np.float64)
    return None


def bone_angle(P, gt, vis, j):
    """单位骨向量夹角（度），对 DIRJ 的 j 与 PARENT[j]。"""
    p = J3.PARENT[j]
    m = (vis[:, j] > 0) & (vis[:, p] > 0)
    if m.sum() == 0:
        return np.nan
    vp = P[m, j] - P[m, p]
    vt = gt[m, j] - gt[m, p]
    c = np.sum(vp * vt, -1) / (np.linalg.norm(vp, axis=-1) * np.linalg.norm(vt, axis=-1) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))).mean())


def summarize(ds, files, k):
    """files: {fold: path} -> 该预算的逐关节误差与逐骨段夹角。"""
    E, A, n = np.zeros(J3.NJ), np.zeros(len(DIRJ)), 0
    rows = {}
    for f, path in files.items():
        z = np.load(path)
        te = z["te"]
        P = pk(z, k)
        gt, vis = ds.J[te], ds.V[te]
        e = np.nanmean(joint_err(P, gt, vis), 0)
        E += e
        for i, j in enumerate(DIRJ):
            A[i] += bone_angle(P, gt, vis, j)
        n += 1
        rows[f] = {"err": float(np.mean(np.nanmean(joint_err(P, gt, vis), 1))),
                   "ang": [bone_angle(P, gt, vis, j) for j in DIRJ]}
    return E / max(n, 1), A / max(n, 1), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="pred_m_f%ds0.npz")
    ap.add_argument("--b", default="pred_dir_f%d.npz")
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--out", default="DIRFIELD.json")
    a = ap.parse_args()
    ds = L.Data()
    folds = [int(x) for x in a.folds.split(",")]
    fa = {f: os.path.join(DEST, a.a % f) for f in folds}
    fb = {f: os.path.join(DEST, a.b % f) for f in folds}
    fa = {f: p for f, p in fa.items() if os.path.exists(p)}
    fb = {f: p for f, p in fb.items() if os.path.exists(p)}
    common = sorted(set(fa) & set(fb))
    if not common:
        print("no common folds", sorted(fa), sorted(fb))
        return
    fa = {f: fa[f] for f in common}
    fb = {f: fb[f] for f in common}
    res = {"a": a.a, "b": a.b, "folds": common, "dir_joints": [J3.JN[j] for j in DIRJ],
           "parent": [J3.JN[J3.PARENT[j]] for j in DIRJ], "budget": {}}
    for k in KS:
        Ea, Aa, ra = summarize(ds, fa, k)
        Eb, Ab, rb = summarize(ds, fb, k)
        row = {"err_a": float(Ea.mean()), "err_b": float(Eb.mean()),
               "delta_pct": float((Eb.mean() / Ea.mean() - 1) * 100),
               "angle_a": float(np.nanmean(Aa)), "angle_b": float(np.nanmean(Ab)),
               "angle_delta_deg": float(np.nanmean(Ab) - np.nanmean(Aa)),
               "per_joint_delta_pct": {J3.JN[j]: float((Eb[j] / Ea[j] - 1) * 100)
                                       for j in range(J3.NJ)},
               "per_bone_angle_a": {J3.JN[j]: float(x) for j, x in zip(DIRJ, Aa)},
               "per_bone_angle_b": {J3.JN[j]: float(x) for j, x in zip(DIRJ, Ab)}}
        res["budget"]["k%d" % k] = row
        print("k=%-3d 误差 %.5f -> %.5f (%+.2f%%) | 骨段夹角 %.2f° -> %.2f° (%+.2f°)"
              % (k, row["err_a"], row["err_b"], row["delta_pct"],
                 row["angle_a"], row["angle_b"], row["angle_delta_deg"]), flush=True)
        print("      远端逐关节: " + " ".join(
            "%s%+.1f%%" % (J3.JN[j], row["per_joint_delta_pct"][J3.JN[j]]) for j in DIRJ), flush=True)
    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()

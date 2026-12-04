# -*- coding: utf-8 -*-
"""R58 | BedPress SMPL 参数 → 真实三维关节与网格

输入: _DATA_STAGING/R55/bedpress_cfg.npz (P(325,26,64), aa(325,24,3), tr, betas, sid, matt, trial)
输出: _DATA_STAGING/R58/bedpress_j3d.npz  J(325,24,3), V(325,6890,3) [float32], + 几何诊断
      r56_out/BED3D_GEO.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r58_smpl as S  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "_DATA_STAGING", "R55", "bedpress_cfg.npz")
OUTD = os.path.join(ROOT, "_DATA_STAGING", "R58")
OUTR = os.path.join(ROOT, "_evidence", "r56_out")


def main():
    os.makedirs(OUTD, exist_ok=True)
    z = np.load(CFG, allow_pickle=True)
    aa, tr, be = z["aa"], z["tr"], z["betas"]
    P, sid, matt, trial = z["P"], z["sid"], z["matt"], z["trial"]
    ok = np.isfinite(aa).all((1, 2)) & np.isfinite(tr).all(1) & np.isfinite(be).all(1)
    print("configs %d, finite %d" % (len(aa), ok.sum()))

    M = S.get("m")
    J = np.zeros((len(aa), 24, 3), np.float32)
    V = np.zeros((len(aa), 6890, 3), np.float32)
    for i in np.where(ok)[0]:
        v, j = M.lbs(aa[i], be[i], tr[i])
        J[i] = j
        V[i] = v

    good = ok & np.isfinite(J).all((1, 2)) & np.isfinite(V).all((1, 2))
    print("finite after LBS:", int(good.sum()), "/", len(aa))

    # 几何诊断：躯干/肢体的主轴范围，判断卧姿朝向
    g = np.where(good)[0]
    ext = V[g].max(1) - V[g].min(1)              # (n,3) 每配置三轴跨度
    print("axis span median (x,y,z):", np.round(np.median(ext, 0), 3))
    print("axis span p95  (x,y,z):", np.round(np.percentile(ext, 95, 0), 3))
    # 关节高度分布（找出垂直轴）
    jh = J[g][:, :, :]
    print("joint std per axis:", np.round(jh.reshape(-1, 3).std(0), 3))
    print("pelvis median:", np.round(np.median(J[g][:, 0], 0), 3))
    print("head  median:", np.round(np.median(J[g][:, 15], 0), 3))

    # 压力场支撑域
    Pm = P[g]
    nz = Pm > (Pm.max((1, 2), keepdims=True) * 0.05)
    rows = nz.any(2).sum(1)
    cols = nz.any(1).sum(1)
    print("pressure support: rows %.1f cols %.1f  (map %dx%d)" % (
        rows.mean(), cols.mean(), P.shape[1], P.shape[2]))
    # 质量加权质心
    tot = Pm.sum((1, 2))
    uu = (Pm.sum(1) * np.arange(P.shape[2])).sum(1) / tot
    vv = (Pm.sum(2) * np.arange(P.shape[1])).sum(1) / tot
    print("pressure centroid u(col) %.2f +- %.2f, v(row) %.2f +- %.2f" % (
        uu.mean(), uu.std(), vv.mean(), vv.std()))
    print("total mass CV %.3f" % (tot.std() / tot.mean()))

    np.savez_compressed(os.path.join(OUTD, "bedpress_j3d.npz"),
                        J=J[g], V=V[g], sid=sid[g], matt=matt[g], trial=trial[g],
                        P=P[g], aa=aa[g], tr=tr[g], betas=be[g])
    meta = {"n_in": int(len(aa)), "n_ok": int(len(g)), "n_drop": int((~good).sum()),
            "span_med": [round(float(x), 3) for x in np.median(ext, 0)],
            "span_p95": [round(float(x), 3) for x in np.percentile(ext, 95, 0)],
            "pelvis_med": [round(float(x), 3) for x in np.median(J[g][:, 0], 0)],
            "head_med": [round(float(x), 3) for x in np.median(J[g][:, 15], 0)],
            "press_support_rows": round(float(rows.mean()), 2),
            "press_support_cols": round(float(cols.mean()), 2),
            "press_centroid": [round(float(uu.mean()), 2), round(float(vv.mean()), 2)],
            "press_mass_cv": round(float(tot.std() / tot.mean()), 4)}
    with open(os.path.join(OUTR, "BED3D_GEO.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()

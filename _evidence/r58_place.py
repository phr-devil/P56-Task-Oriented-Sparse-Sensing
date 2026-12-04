# -*- coding: utf-8 -*-
"""R58 | 任务驱动的传感器布局：哪些区域真正携带姿态信息

问题：读出预算固定时，该按"压力能量最大"选点，还是按"任务信息最大"选点？
做法（与模型无关的尺）：
  1) 单区信息量：只用某区（均值压力×读入指示 + 指示）线性解码 14 关节，取 R^2
  2) 与实际能量排序比较（Spearman），看两者是否一致
  3) 用 top-k 区组合的掩码对齐特征算组合 R^2，与 center / 能量 top-k 对比

输出 r56_out/PLACE.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
from r56_rank import Ridge, feats, r2  # noqa: E402

OUTD = L.OUTD
NR, NC = 12, 6
ALPHAS = [0.3, 1, 3, 10, 30, 100, 300]


def one_region_feats(P, rid):
    r, c = rid // NC, rid % NC
    blk = P[:, r * 16:(r + 1) * 16, c * 14:(c + 1) * 14].reshape(len(P), -1)
    return np.concatenate([blk.mean(1, keepdims=True), blk.std(1, keepdims=True),
                           np.ones((len(P), 1))], 1).astype(np.float32)


def main():
    ds = L.Data()
    tr, te = ds.folds(5, 0)[0]
    J = ds.J
    P = ds.P
    # 只用可见关节全的样本
    okv = (ds.V > 0).all(1)
    tr = tr[okv[tr]]
    te = te[okv[te]]
    Ytr, Yte = J[tr].reshape(len(tr), -1), J[te].reshape(len(te), -1)
    rng = np.random.RandomState(0)
    sub = rng.choice(len(tr), min(1200, len(tr)), replace=False)
    Ys = Ytr[sub]

    # 选择必须只用训练折：把 tr 再切 fit/val，val 上衡量信息量
    nfit = int(0.7 * len(tr))
    fit_i, val_i = np.arange(nfit), np.arange(nfit, len(tr))
    Pfit, Yfit = P[tr][fit_i], J[tr][fit_i].reshape(len(fit_i), -1)
    Pval, Yval = P[tr][val_i], J[tr][val_i].reshape(len(val_i), -1)
    singles = np.zeros(NR * NC)
    for rid in range(NR * NC):
        Xs = one_region_feats(Pfit, rid)
        Xv = one_region_feats(Pval, rid)
        best = -9e9
        for a in ALPHAS:
            m = Ridge(a).fit(Xs, Yfit)
            v = r2(m.predict(Xv), Yval)
            best = max(best, v)
        singles[rid] = best
    # 能量排序
    E = SP.region_energy(P[tr]).mean(0).reshape(NR, NC).ravel()
    from scipy.stats import spearmanr
    rho = spearmanr(singles, E).correlation
    print("single-region R2 range %.3f..%.3f, rho(R2, energy) %.3f" % (
        singles.min(), singles.max(), rho), flush=True)

    # 组合：top-k by R2 vs top-k by energy vs center
    res = {}
    for b in (0.05, 0.14, 0.28, 0.50):
        k = L.kof(b)
        sets = {}
        sets["info"] = np.argsort(-singles)[:k]
        sets["energy"] = np.argsort(-E)[:k]
        sets["center"] = SP.sel_center(k, E)
        same = bool(set(sets["energy"].tolist()) == set(sets["center"].tolist()))
        row = {}
        for nm, sel in sets.items():
            sel2 = np.tile(sel[None], (len(te), 1))
            Xt = feats(P[te], np.repeat(sel2, 1, 0))
            m = Ridge(30.0).fit(feats(P[tr], np.tile(sel[None], (len(tr), 1))), Ytr)
            row[nm] = round(r2(m.predict(Xt), Yte), 4)
            row[nm + "_regions"] = [int(x) for x in sel]
        row["energy_eq_center"] = same
        res["%.2f" % b] = row
        print(" b=%.2f  " % b + "  ".join("%s %.3f" % (nm, row[nm])
                                          for nm in ("info", "energy", "center")), flush=True)
    out = {"single_r2": [round(float(x), 4) for x in singles],
           "energy": [round(float(x), 4) for x in E],
           "spearman_r2_energy": round(float(rho), 4),
           "top_regions_info": [[int(i), round(float(singles[i]), 4)]
                                for i in np.argsort(-singles)[:10]],
           "top_regions_energy": [[int(i), round(float(E[i]), 4)] for i in np.argsort(-E)[:10]],
           "combo": res,
           "note": "region id = row*6+col, row 0..11 沿 192 行, col 0..5 沿 84 列"}
    with open(os.path.join(OUTD, "PLACE.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved PLACE.json")


if __name__ == "__main__":
    main()

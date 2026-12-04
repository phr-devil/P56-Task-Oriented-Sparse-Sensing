# -*- coding: utf-8 -*-
"""R65-D · 相关误差融合：平方误差最优 λ 与被评测的欧氏指标是否一致（留出受试者）

问题：λ=(A−C)/(A+B−2C) 最小化**平方**误差；论文指标是**欧氏距离均值**。
R63 §2.2 预测两者在有偏/不等质量时不重合。这里用真实预测做留出检验。

协议：
  · 两路预测来自**同批次交错**的两个配置（默认 il_m 与 il_dg），同一测试受试者集合。
  · 按受试者把测试集切成两半：A 半估权重（λ 与欧氏最优 w_E），B 半评估。互换后取平均。
  · 逐关节点估计，禁止用关节均值（HANDOFF §3.2）。

输出要点：
  · λ 与 w_E 的差（Δ）随两路质量差 |Δerr| 的变化 —— 检验"越不等质量，λ 越偏"。
  · 融合相对"较好的单路"的净增益（留出），以及"何时不该融合"的判据。

产物：r62_out/FUSE65.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r56_lib as L      # noqa: E402
from r55_data import NJ  # noqa: E402

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out")
JN = ["Head", "Neck", "Thorax", "Waist", "Hip", "LThigh", "LShin",
      "LFoot", "RThigh", "RShin", "RFoot", "LHand", "RHand", "?"]
KS = [1, 2, 4, 10, 20, 36, 72]


def weights(ed, ei):
    """ed/ei: (n,2) 误差。返回平方最优 λ 与欧氏最优 w（w 加在第一路上）。"""
    a = float((ed ** 2).sum(-1).mean())
    b = float((ei ** 2).sum(-1).mean())
    c = float((ed * ei).sum(-1).mean())
    den = a + b - 2 * c
    lam = (a - c) / den if abs(den) > 1e-12 else 0.5
    # 欧氏指标下的一维搜索（不需要可微）
    best, bw = 1e18, 0.5
    for w in np.linspace(0.0, 1.0, 101):
        v = np.linalg.norm(w * ed + (1 - w) * ei, axis=-1).mean()
        if v < best:
            best, bw = float(v), float(w)
    return lam, bw, a, b, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="il_m")
    ap.add_argument("--b", default="il_dg")
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--out", default="FUSE65.json")
    args = ap.parse_args()

    ds = L.Data()
    out = {"pair": [args.a, args.b], "budget": {}}
    for k in KS:
        rows = []
        for f in [int(x) for x in args.folds.split(",")]:
            za = np.load(os.path.join(DEST, "pred_%s_f%d.npz" % (args.a, f)))
            zb = np.load(os.path.join(DEST, "pred_%s_f%d.npz" % (args.b, f)))
            A_ = za["pk%d" % k].astype(np.float64)
            B_ = zb["pk%d" % k].astype(np.float64)
            gt, vis = ds.J[za["te"]], ds.V[za["te"]] > 0
            sid = ds.sid[za["te"]]
            subs = np.unique(sid)
            rs = np.random.RandomState(7)
            perm = rs.permutation(len(subs))
            for half in (0, 1):
                g1 = set(subs[perm[half::2]].tolist())
                m1 = np.array([s in g1 for s in sid])
                for est, ev in ((m1, ~m1), (~m1, m1)):
                    if ev.sum() < 50:
                        continue
                    for j in range(NJ):
                        me, mv = est & vis[:, j], ev & vis[:, j]
                        if me.sum() < 50 or mv.sum() < 50:
                            continue
                        ed = A_[me, j] - gt[me, j]
                        ei = B_[me, j] - gt[me, j]
                        lam, wE, aa, bb, cc = weights(ed, ei)
                        ed2 = A_[mv, j] - gt[mv, j]
                        ei2 = B_[mv, j] - gt[mv, j]
                        e = lambda w: float(np.linalg.norm(w * ed2 + (1 - w) * ei2, axis=-1).mean())
                        ea, eb = e(1.0), e(0.0)
                        lc = float(min(1.0, max(0.0, lam)))
                        rows.append({"fold": f, "joint": JN[j], "lam": lam, "wE": wE,
                                     "err_a": ea, "err_b": eb,
                                     "err_lam": e(lc), "err_wE": e(wE),
                                     "a": aa, "b": bb, "c": cc})
        if not rows:
            continue
        lam = np.array([r["lam"] for r in rows])
        wE = np.array([r["wE"] for r in rows])
        ea = np.array([r["err_a"] for r in rows])
        eb = np.array([r["err_b"] for r in rows])
        el = np.array([r["err_lam"] for r in rows])
        ew = np.array([r["err_wE"] for r in rows])
        best = np.minimum(ea, eb)
        gap = (np.maximum(ea, eb) - best) / best
        d = out["budget"]["k%d" % k] = {
            "n_cells": int(len(rows)),
            "lam_mean": float(lam.mean()), "wE_mean": float(wE.mean()),
            "lam_minus_wE_mean": float((lam - wE).mean()),
            "corr_lam_minus_wE_vs_qualitygap": float(np.corrcoef(lam - wE, gap)[0, 1])
            if gap.std() > 1e-9 else float("nan"),
            "err_best_single": float(best.mean()),
            "net_gain_lam_pct": float((el.mean() / best.mean() - 1) * 100),
            "net_gain_wE_pct": float((ew.mean() / best.mean() - 1) * 100),
            "frac_cells_lam_helps": float((el < best).mean()),
            "frac_cells_wE_helps": float((ew < best).mean()),
            "note": "留出受试者：权重在一半受试者上估、在另一半上评，逐关节",
        }
        print("k=%-3d λ 均 %.3f vs 欧氏最优 %.3f (差 %+.3f, corr(差,质量差)=%.2f) | "
              "净增益 λ %+.2f%% / wE %+.2f%% | 有效单元 λ %d%% / wE %d%%"
              % (k, lam.mean(), wE.mean(), (lam - wE).mean(),
                 d["corr_lam_minus_wE_vs_qualitygap"],
                 d["net_gain_lam_pct"], d["net_gain_wE_pct"],
                 int(100 * d["frac_cells_lam_helps"]), int(100 * d["frac_cells_wE_helps"])),
              flush=True)

    with open(os.path.join(DEST, args.out), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()

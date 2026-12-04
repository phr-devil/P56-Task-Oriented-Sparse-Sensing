# -*- coding: utf-8 -*-
"""R60 · 校准的跨受试者泛化检验

CALIB2 的 −4.5%~−2.3% 是在**同折内按帧二分**得到的：拟合半折与评估半折来自同一批受试者。
若逐关节偏差主要反映个体体型/姿态习惯，这个数字在换人后会消失，就不能算算法改进。

本脚本改为**测试折内部留一受试者**（leave-subject-out）：在其余受试者上拟合 (a,c)，
在该受试者上评估，加权汇总。同时报告「按帧二分」与「跨受试者」两种协议下的增益，
两者的差就是「个体特异性偏差」的大小。

产物：r60_out/CALIB3.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r56_lib as L  # noqa: E402
from r55_data import R, C, NJ, joint_err  # noqa: E402

DIAG = float(np.hypot(R, C))
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r60_out")
BUDGETS = [0.05, 0.14, 0.28, 0.50]


def metric(pred, gt, vis):
    return float(np.mean(np.nanmean(joint_err(pred, gt, vis), axis=1)))


def prior_of(ds, tr_idx):
    J, V = ds.J, ds.V
    seen, uniq = set(), []
    for i in tr_idx:
        k = (int(ds.sid[i]), int(ds.frm[i]))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(i)
    uniq = np.array(uniq)
    p = np.zeros((NJ, 2), np.float32)
    for j in range(NJ):
        ok = V[uniq, j] > 0
        p[j] = J[uniq][ok, j].mean(0) if ok.any() else J[uniq][:, j].mean(0)
    return p


def fit_affine(m, gt, vis, prior, sel):
    a = np.ones((NJ, 2), np.float32)
    c = np.zeros((NJ, 2), np.float32)
    for j in range(NJ):
        for ax in range(2):
            v = vis[sel, j]
            if v.sum() < 40:
                continue
            x = m[sel, j, ax] - prior[j, ax]
            y = gt[sel, j, ax] - prior[j, ax]
            x, y = x[v], y[v]
            if len(x) < 20 or x.std() < 1e-6:
                continue
            A = np.stack([x, np.ones_like(x)], 1)
            sol, *_ = np.linalg.lstsq(A, y, rcond=None)
            a[j, ax], c[j, ax] = sol
    return a, c


def apply_affine(m, prior, a, c):
    return prior[None] + a[None] * (m - prior[None]) + c[None]


def main():
    ds = L.Data()
    J, V = ds.J, ds.V
    tr_idx, te_idx = ds.folds(5, 0)[0]
    prior = prior_of(ds, tr_idx)
    res = {"budget": {}}
    for b in BUDGETS:
        z = np.load(os.path.join(HERE, "r59_out", "KCURVE_f0_b%g.npz" % b), allow_pickle=True)
        PA = z["PA"].astype(np.float32)
        te = z["te"]
        gt, vis = J[te], (V[te] > 0)
        m = PA.mean(0)
        n = len(te)
        sid = ds.sid[te]
        base = metric(m, gt, vis)
        us = np.unique(sid)

        # --- 跨受试者：留一受试者 ---
        err_sum, cnt, per_sub = 0.0, 0, {}
        for u in us:
            ho = sid == u
            if ho.sum() < 20 or (~ho).sum() < 200:
                continue
            a, c = fit_affine(m, gt, vis, prior, ~ho)
            pr = apply_affine(m, prior, a, c)
            e_af = metric(pr[ho], gt[ho], vis[ho])
            e_id = metric(m[ho], gt[ho], vis[ho])
            err_sum += e_af * ho.sum()
            cnt += ho.sum()
            per_sub[str(int(u))] = {"n": int(ho.sum()), "id": e_id, "af": e_af,
                                    "gain_pct": (e_af / e_id - 1) * 100}
        e_loso = err_sum / max(cnt, 1)

        # --- 按帧二分（对照） ---
        e_half = []
        for flip in (0, 1):
            hf = (np.arange(n) % 2 == flip)
            a, c = fit_affine(m, gt, vis, prior, hf)
            pr = apply_affine(m, prior, a, c)
            e_half.append(metric(pr[~hf], gt[~hf], vis[~hf]))

        res["budget"]["%.2f" % b] = {
            "err_identity": base, "n": int(n), "n_subject": int(len(us)),
            "err_loso_calib": float(e_loso),
            "gain_loso_pct": float((e_loso / base - 1) * 100),
            "err_halfsplit_calib": float(np.mean(e_half)),
            "gain_halfsplit_pct": float((np.mean(e_half) / base - 1) * 100),
            "per_subject": per_sub,
        }
        print("b=%.2f  identity %.5f | 留一受试者 %.5f (%+.2f%%) | 帧二分 %.5f (%+.2f%%)"
              % (b, base, e_loso, (e_loso / base - 1) * 100,
                 np.mean(e_half), (np.mean(e_half) / base - 1) * 100), flush=True)
        g = [v["gain_pct"] for v in per_sub.values()]
        if g:
            print("      逐受试者增益: min %+.2f%% max %+.2f%%  %d 人中 %d 人受益"
                  % (min(g), max(g), len(g), sum(1 for x in g if x < 0)))

    os.makedirs(DEST, exist_ok=True)
    json.dump(res, open(os.path.join(DEST, "CALIB3.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved r60_out/CALIB3.json")


if __name__ == "__main__":
    main()

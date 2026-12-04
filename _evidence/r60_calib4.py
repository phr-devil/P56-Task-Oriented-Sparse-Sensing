# -*- coding: utf-8 -*-
"""R60 · 校准的可复现性：换折 + 换架构

CALIB3 只在折 0、只在 gen-flow（场补全）上验证过。本脚本在 **pflow（姿态流，不同架构）**
上重做同一套校准，并且**折 0 与折 1 各一遍**，检验：
  R1 增益是否换折仍成立；
  R2 增益是否换架构仍成立（若只在一种架构上成立，说明是那个模型的缺陷，不是通用后处理）。

pflow 是小 MLP，CPU 采样可承受；因此本实验完全不需要 GPU。

产物：r60_out/CALIB4.json
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r56_lib as L  # noqa: E402
from r55_data import R, C, NJ, joint_err  # noqa: E402
from r56_poseflow import PoseFlow, inputs, pose_norm, prep  # noqa: E402

DIAG = float(np.hypot(R, C))
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r60_out")
BUDGETS = [0.05, 0.14, 0.28, 0.50]


def metric(pred, gt, vis):
    return float(np.mean(np.nanmean(joint_err(pred, gt, vis), axis=1)))


def prior_from(ds, tr):
    J, V = ds.J, ds.V
    seen, uniq = set(), []
    for i in tr:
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
            x, y2 = x[v], y[v]
            if len(x) < 20 or x.std() < 1e-6:
                continue
            A = np.stack([x, np.ones_like(x)], 1)
            sol, *_ = np.linalg.lstsq(A, y2, rcond=None)
            a[j, ax], c[j, ax] = sol
    return a, c


def pflow_samples(ds, fold, b, K=16, bs=512):
    """CPU 采样 pflow K 个姿态，返回 (K, n, 14, 2) 像素。"""
    J, V, xn = ds.J, ds.V, ds.xn
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te, _ = prep(fold, 1.0, "full")
    mean_j = np.stack([J[tr][(V[tr] > 0)[:, j], j].mean(0) if (V[tr] > 0)[:, j].any()
                       else J[tr][:, j].mean(0) for j in range(NJ)])
    Jimp = J.copy()
    for j in range(NJ):
        bad = ~(V > 0)[:, j]
        Jimp[bad, j] = mean_j[j]
    pn = pose_norm(Jimp).astype(np.float32)
    net = PoseFlow()
    net.load_state_dict(torch.load(os.path.join(HERE, "r56_out",
                                                "pflow_f%d_s0.pt" % fold), map_location="cpu"))
    net.eval()
    _, _, keep = prep(fold, b, "center")
    inp = inputs(xn[te], keep, x0)
    outs = []
    with torch.no_grad():
        for i in range(0, len(te), bs):
            c = net.ctx(torch.from_numpy(inp[i:i + bs]))
            s = net.sample(c, K).numpy()                    # (K,B,28)
            px = s[..., 0::2] * (C / 2) + C / 2
            py = s[..., 1::2] * (R / 2) + R / 2
            outs.append(np.stack([px, py], -1))
    return np.concatenate(outs, 1).astype(np.float32), te


def main():
    ds = L.Data()
    J, V = ds.J, ds.V
    res = {"protocol": "LOSO-subject within test fold; affine per joint per axis"}
    for fold in (0, 1):
        tr, te_idx = ds.folds(5, fold)[0]
        prior = prior_from(ds, tr)
        res["fold%d" % fold] = {}
        for b in BUDGETS:
            t0 = time.time()
            PA, te = pflow_samples(ds, fold, b)
            gt, vis = J[te], (V[te] > 0)
            m = PA.mean(0)
            n = len(te)
            sid = ds.sid[te]
            base = metric(m, gt, vis)
            err_sum, cnt, gains = 0.0, 0, []
            for u in np.unique(sid):
                ho = sid == u
                if ho.sum() < 20 or (~ho).sum() < 200:
                    continue
                a, c = fit_affine(m, gt, vis, prior, ~ho)
                pr = prior[None] + a[None] * (m - prior[None]) + c[None]
                e_af = metric(pr[ho], gt[ho], vis[ho])
                e_id = metric(m[ho], gt[ho], vis[ho])
                err_sum += e_af * ho.sum()
                cnt += ho.sum()
                gains.append((e_af / e_id - 1) * 100)
            e_loso = err_sum / max(cnt, 1)
            res["fold%d" % fold]["%.2f" % b] = {
                "n": int(n), "err_identity": base, "err_loso_calib": float(e_loso),
                "gain_pct": float((e_loso / base - 1) * 100),
                "n_subject": len(gains),
                "n_benefit": int(sum(1 for g in gains if g < 0)),
                "sec": round(time.time() - t0, 1),
            }
            print("fold%d b=%.2f  identity %.5f -> calib %.5f  %+.2f%%  (%d/%d 受益) %.0fs"
                  % (fold, b, base, e_loso, (e_loso / base - 1) * 100,
                     sum(1 for g in gains if g < 0), len(gains), time.time() - t0),
                  flush=True)

    os.makedirs(DEST, exist_ok=True)
    json.dump(res, open(os.path.join(DEST, "CALIB4.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved r60_out/CALIB4.json")


if __name__ == "__main__":
    main()

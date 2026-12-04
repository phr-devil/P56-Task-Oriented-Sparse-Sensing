# -*- coding: utf-8 -*-
"""R58 | 用已保存的 MoF 权重做评测（避免重训）

测什么：混合权重的集中度（max π）、成分间距离（像素）、成分有效数（1/Σπ²），
以及各预算下的 NLL 与后验均值误差。这些量直接回答"后验是否多峰"。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
from r55_data import R, C, NJ, joint_err  # noqa: E402
from r56_poseflow import pose_norm, prep  # noqa: E402
from r58_mof import MoF, to_px  # noqa: E402
from r56_poseflow import inputs  # noqa: E402

OUTD = L.OUTD
D = 2 * NJ


def main(a):
    ds = L.Data()
    xn, J, V = ds.xn, ds.J, ds.V
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te, _ = prep(a.fold, 1.0, "full")
    keep_ok = (V > 0)
    Jtr = J[tr].copy()
    mean_j = np.stack([Jtr[keep_ok[tr][:, j], j].mean(0) if keep_ok[tr][:, j].any()
                       else Jtr[:, j].mean(0) for j in range(NJ)])
    Jimp = J.copy()
    for j in range(NJ):
        bad = ~keep_ok[:, j]
        Jimp[bad, j] = mean_j[j]
    pn = pose_norm(Jimp).astype(np.float32)

    net = MoF(M=a.M, nlayers=a.layers).cuda()
    net.load_state_dict(torch.load(os.path.join(OUTD, "mof_M%d_f%d_s%d.pt" % (a.M, a.fold, a.seed)),
                                   map_location="cpu"))
    net.eval()
    out = {"fold": a.fold, "M": a.M, "note": "eval-only from saved weights", "budget": {}}
    allv = (V[te] > 0).all(1)
    for b in L.BUDGETS:
        key = "%.2f" % b
        _, _, keep = prep(a.fold, b, "full" if b >= 1.0 else "center")
        inp = inputs(xn[te], keep, x0)
        nlls, means, pis, cdist, ncomp = [], [], [], [], []
        for i in range(0, len(te), 128):
            sl = slice(i, i + 128)
            xb = torch.from_numpy(inp[sl]).cuda()
            yb = torch.from_numpy(pn[te[sl]]).cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                c = net.ctx(xb)
                n = net.nll(yb, c.float())
                s = net.sample_components(c.float(), a.K)          # (M,K,n,D)
                lp = net.logpi(c.float()).exp()                    # (n,M)
            nlls.append(n.float().cpu().numpy())
            px = to_px(torch.from_numpy(s.float().cpu().numpy())).numpy()   # (M,K,n,14,2)
            w = lp.cpu().numpy().T[:, None, :, None, None]                  # (M,1,n,1,1)
            means.append((px * w).sum(0).mean(0))
            cm = px.mean(1)                                                 # (M,n,14,2)
            dd = np.linalg.norm(cm[:, None] - cm[None], axis=-1).mean(-1)   # (M,M,n)
            iu = np.triu_indices(a.M, 1)
            cdist.append(dd[iu].mean(0))
            lp_np = lp.cpu().numpy()
            pis.append(lp_np.max(1))
            ncomp.append(1.0 / np.maximum((lp_np ** 2).sum(1), 1e-9))
        nll = np.concatenate(nlls)
        P = np.concatenate(means)
        e = joint_err(P, J[te], V[te])
        out["budget"][key] = {
            "nll_all": round(float(nll.mean()), 4),
            "nll_fullvis": round(float(nll[allv].mean()), 4),
            "normerr": round(float(np.nanmean(e)), 5),
            "cell": round(float(np.nanmean(e) * np.hypot(R, C)), 2),
            "max_pi_mean": round(float(np.concatenate(pis).mean()), 3),
            "comp_dist_px_mean": round(float(np.concatenate(cdist).mean()), 3),
            "n_eff_components": round(float(np.concatenate(ncomp).mean()), 3)}
        print(" b=%s nll %.3f err %.5f maxpi %.3f cdist %.2f neff %.2f" % (
            key, out["budget"][key]["nll_all"], out["budget"][key]["normerr"],
            out["budget"][key]["max_pi_mean"], out["budget"][key]["comp_dist_px_mean"],
            out["budget"][key]["n_eff_components"]), flush=True)
    with open(os.path.join(OUTD, "MOF_f%d.json" % a.fold), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved MOF_f%d.json" % a.fold)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--M", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())

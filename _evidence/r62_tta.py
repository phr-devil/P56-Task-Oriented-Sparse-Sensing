# -*- coding: utf-8 -*-
"""R62-B | 固定预算下的布局集成（test-time layout ensembling）

动机（直接来自 T3 的 1/k 律）：err^2 ≈ A + g/k，方差项主导。
在**同一预算 k** 下对多种读出布局各推理一次再平均，若各布局的估计噪声部分独立，
则方差项按 1/L 下降，误差应下降而**不增加任何传感器成本**。

与"增加预算"不同：读出区域数固定为 k，部署成本不变。
对照：center（单次，历史默认）、single-random（单次随机）、放缩后平均。

诚实边界：布局之间共享大量重叠信息，独立性有限，增益应远小于 sqrt(L)；
若实测无增益，说明误差主体是与布局无关的偏差（与 T1 的 b^2 项一致）。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
import r63_japi3 as J3  # noqa: E402
from r55_data import NJ, joint_err  # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KS = [1, 2, 4, 10, 20, 36]


def run_layout(net, ds, te, bud, policy, seed, prior, meanE, dev):
    rng = np.random.RandomState(seed)
    out = []
    with torch.no_grad():
        for i in range(0, len(te), 256):
            idx = te[i:i + 256]
            x, rr, gt, vis = J3.make_batch(ds, idx, bud, policy, rng, meanE)
            p, _, _, _ = net(x.to(dev), torch.full((len(idx),), bud, device=dev),
                             rr.to(dev), prior)
            out.append(p.cpu().numpy())
    return np.concatenate(out).astype(np.float64) * J3.DIAG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="m_f0s0")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--Ls", default="2,4,8,16")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--ablate", default="ionly")
    ap.add_argument("--rgrid", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    prior_np = J3.build_prior(ds, tr)
    dev = torch.device("cpu")
    prior = torch.from_numpy(prior_np)
    net = J3.JAPI(w=32, ablate=a.ablate, rgrid=a.rgrid)
    net.load_state_dict(torch.load(os.path.join(DEST, "JAPI3_%s.pt" % a.tag), map_location="cpu"))
    net.to(dev)
    net.eval()
    gt, vis = ds.J[te], ds.V[te]

    Ls = [int(x) for x in a.Ls.split(",") if x]
    res = {"tag": a.tag, "fold": a.fold, "budget": {}}
    for k in KS:
        bud = k / 72.0
        e_center = float(np.mean(np.nanmean(
            joint_err(run_layout(net, ds, te, bud, "center", 0, prior, meanE, dev), gt, vis), 1)))
        Pmax = [run_layout(net, ds, te, bud, "random", a.seed + i, prior, meanE, dev)
                for i in range(max(Ls))]
        row = {"err_center": e_center, "frac": k / 72.0, "ens": {}}
        e1 = float(np.mean(np.nanmean(joint_err(Pmax[0], gt, vis), 1)))
        row["err_single_random"] = e1
        for nL in Ls:
            P = np.mean(Pmax[:nL], 0)
            e = float(np.mean(np.nanmean(joint_err(P, gt, vis), 1)))
            # 与 center 配对：逐帧误差的自助 CI（帧级）
            ea = np.nanmean(joint_err(P, gt, vis), 1)
            eb = np.nanmean(joint_err(Pmax[0], gt, vis), 1)
            d = ea - eb
            bs = np.array([d[np.random.RandomState(s).randint(0, len(d), len(d))].mean()
                           for s in range(300)])
            row["ens"]["L%d" % nL] = {"err": e, "vs_single_pct": (e / e1 - 1) * 100,
                                      "vs_center_pct": (e / e_center - 1) * 100,
                                      "ci_vs_single": [float(np.percentile(bs, 2.5)),
                                                       float(np.percentile(bs, 97.5))]}
        res["budget"]["k%d" % k] = row
        s = "  ".join("L%d %.5f(%+.2f%%)" % (nL, row["ens"]["L%d" % nL]["err"],
                                            row["ens"]["L%d" % nL]["vs_single_pct"]) for nL in Ls)
        print("k=%-3d center %.5f | single %.5f | %s" % (k, e_center, e1, s), flush=True)

    with open(os.path.join(DEST, "TTA_%s.json" % a.tag), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved TTA_%s.json" % a.tag)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""R62-E | 布局对照的配对显著性：greedy（模型在环增益排序）vs center（=能量排序）

`r55_sparse.sel_center(k, meanE)` 的实现就是 `argsort(-meanE)[:k]`，因此历史默认的
"center 布局"**本身就是训练集平均能量排序**；`r62_layout.py` 里 `energy` 一栏与 `center`
逐位相同不是 bug，而是这个事实的暴露。本脚本据此只保留一个对照，并对
greedy vs center 做**逐受试者配对自助**，避免把噪声当成布局收益。

输出：LAYOUT2_<tag>.json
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
from r55_data import joint_err  # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KS = [3, 4, 6, 10, 20]


def frame_err(net, ds, idx, layout, k, prior, meanE, dev, bs=256):
    net.eval()
    E = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            sub = idx[i:i + bs]
            x, rr, gt, vis = J3.make_batch(ds, sub, k / 72.0, "center",
                                           np.random.RandomState(0), meanE, layout=layout)
            p, _, _, _ = net(x.to(dev), torch.full((len(sub),), k / 72.0, device=dev),
                             rr.to(dev), prior)
            e = joint_err(p.cpu().numpy() * J3.DIAG, ds.J[sub], ds.V[sub])
            E.append(np.nanmean(e, 1))
    return np.concatenate(E)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="m_f0s0")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--ablate", default="ionly")
    ap.add_argument("--rgrid", type=int, default=3)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    prior_np = J3.build_prior(ds, tr)
    prior = torch.from_numpy(prior_np)
    dev = torch.device("cpu")
    net = J3.JAPI(w=32, ablate=a.ablate, rgrid=a.rgrid)
    net.load_state_dict(torch.load(os.path.join(DEST, "JAPI3_%s.pt" % a.tag), map_location="cpu"))
    net.to(dev)

    lay = json.load(open(os.path.join(DEST, "LAYOUT_%s.json" % a.tag), encoding="utf-8"))
    greedy = [int(x) for x in lay["greedy_order"]]
    cen = list(SP.sel_center(72, meanE))
    sub = np.asarray(ds.sid)[te]
    usub = np.unique(sub)
    rng = np.random.RandomState(0)
    res = {"tag": a.tag, "fold": a.fold, "n_subject": len(usub),
           "greedy_order": greedy[:24], "center_order": [int(x) for x in cen[:24]],
           "note": "center == argsort(-meanE)，即历史默认布局就是能量排序", "budget": {}}
    for k in KS:
        ec = frame_err(net, ds, te, cen, k, prior, meanE, dev)
        eg = frame_err(net, ds, te, greedy, k, prior, meanE, dev)
        pc, pg = [], []
        for s in usub:
            m = sub == s
            pc.append(ec[m].mean())
            pg.append(eg[m].mean())
        pc, pg = np.array(pc), np.array(pg)
        rat = []
        for _ in range(a.boot):
            ii = rng.randint(0, len(usub), len(usub))
            rat.append(pg[ii].mean() / pc[ii].mean() - 1.0)
        rat = np.array(rat) * 100
        res["budget"]["k%d" % k] = {
            "center": float(ec.mean()), "greedy": float(eg.mean()),
            "rel_pct": float((eg.mean() / ec.mean() - 1) * 100),
            "ci95": [float(np.percentile(rat, 2.5)), float(np.percentile(rat, 97.5))],
            "win_subject": int((pg < pc).sum()), "n_subject": int(len(usub)),
            "per_subject_center": pc.tolist(), "per_subject_greedy": pg.tolist()}
        r = res["budget"]["k%d" % k]
        print("  k=%-3d center %.5f  greedy %.5f  %+.2f%% [%+.2f,%+.2f]  %d/%d"
              % (k, r["center"], r["greedy"], r["rel_pct"], r["ci95"][0], r["ci95"][1],
                 r["win_subject"], r["n_subject"]), flush=True)

    with open(os.path.join(DEST, "LAYOUT2_%s.json" % a.tag), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved LAYOUT2_%s.json" % a.tag)


if __name__ == "__main__":
    main()

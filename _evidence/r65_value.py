# -*- coding: utf-8 -*-
"""R65-C-3 · 价值估计的可迁移性：训练受试者上测得的边际价值，能否预测留出受试者上的价值？

这是"任务感知选点"能否成立的前提问题。若两者秩相关≈0，则任何用训练集误差下降做判据的
贪心（R63 的 task/taskred）都只是噪声追逐，其收益必然依赖候选池的偶然约束。

同时给出逐关节价值结构：某区域对哪些关节有值、区域之间是否互补（同一关节的价值是否集中）。

产物：r62_out/VALUE65_f{fold}.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP            # noqa: E402
import r56_lib as L                # noqa: E402
import r63_japi3 as J3             # noqa: E402
import r65_layout as LY            # noqa: E402
from r55_data import NJ            # noqa: E402

DEST = LY.DEST
NRG = LY.NRG
JN = LY.JN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--base", default="rep_m")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--sel-frames", type=int, default=400, dest="sel_frames")
    ap.add_argument("--eval-frames", type=int, default=900, dest="eval_frames")
    ap.add_argument("--sets", default="0,2,4", help="上下文集合大小 |S|（用能量序前缀）")
    ap.add_argument("--per-joint-top", type=int, default=3, dest="pjt")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(0)
    np.random.seed(0)

    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    prior = torch.from_numpy(J3.build_prior(ds, tr))
    net = J3.JAPI(w=32, ablate="ionly", rgrid=3)
    net.refine = False
    net.load_state_dict(torch.load(os.path.join(DEST, "JAPI3_%s_f%d.pt" % (a.base, a.fold)),
                                   map_location="cpu"), strict=False)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)

    ps = LY.Probe(net, ds, LY.spread(tr, a.sel_frames), prior, meanE,
                  os.path.join(DEST, "CACHE65_v%d.npz" % a.fold), tag="sel")
    pe = LY.Probe(net, ds, LY.spread(te, a.eval_frames), prior, meanE,
                  os.path.join(DEST, "CACHE65_v%d.npz" % a.fold), tag="ev")
    order_E = [int(x) for x in np.argsort(-meanE)]

    res = {"fold": a.fold, "base": a.base, "n_sel": a.sel_frames, "n_eval": a.eval_frames,
           "sets": {}}
    for S_size in [int(x) for x in a.sets.split(",")]:
        S = order_E[:S_size]
        bt, be = ps.stats(S), pe.stats(S)
        gt, ge, per_joint = [], [], {}
        for r in range(NRG):
            if r in S:
                continue
            st, se = ps.stats(S + [r]), pe.stats(S + [r])
            gt.append(bt["mean"] - st["mean"])
            ge.append(be["mean"] - se["mean"])
            per_joint[int(r)] = (bt["ej"] - st["ej"]).tolist()
        gt, ge = np.array(gt), np.array(ge)
        rho, p = spearmanr(gt, ge)
        pear = float(np.corrcoef(gt, ge)[0, 1])
        top_t, top_e = set(np.argsort(-gt)[:5]), set(np.argsort(-ge)[:5])
        cand = [r for r in range(NRG) if r not in S]
        res["sets"]["S%d" % S_size] = {
            "n_cands": len(gt), "spearman": float(rho), "p_value": float(p),
            "pearson": pear, "top5_overlap": len(top_t & top_e),
            "best_train_region": int(cand[int(np.argmax(gt))]),
            "best_eval_region": int(cand[int(np.argmax(ge))]),
            "train_gain_px": gt.round(4).tolist(),
            "eval_gain_px": ge.round(4).tolist(),
            "cands": [int(x) for x in cand],
            "per_joint_gain_px": {str(r): np.array(v).round(4).tolist()
                                  for r, v in per_joint.items()}}
        print("  |S|=%-2d  Spearman %+.3f (p=%.1e)  top5 重叠 %d/5  最好: train→%d eval→%d"
              % (S_size, rho, p, len(top_t & top_e),
                 cand[int(np.argmax(gt))], cand[int(np.argmax(ge))]), flush=True)
        ps.flush()
        pe.flush()

    # 逐关节价值结构：哪些区域对该关节最值钱，以及集中度（互补性的反面）
    bt = ps.stats([])
    pj = np.zeros((NRG, NJ))
    for r in range(NRG):
        pj[r] = bt["ej"] - ps.stats([r])["ej"]
    ps.flush()
    conc = {}
    for j in range(NJ):
        v = np.sort(pj[:, j])[::-1]
        top = v[:a.pjt]
        conc[JN[j]] = {"top_regions": [int(x) for x in np.argsort(-pj[:, j])[:a.pjt]],
                       "top_share": float(top.sum() / (v.sum() + 1e-12)),
                       "n_regions_helping": int((pj[:, j] > 0).sum())}
    res["per_joint_structure"] = {
        "matrix_px": pj.round(4).tolist(),
        "concentration": conc,
        "mean_top3_share": float(np.mean([v["top_share"] for v in conc.values()])),
        "mean_n_helping": float(np.mean([v["n_regions_helping"] for v in conc.values()]))}
    print("  逐关节 top3 价值集中度 均值 %.3f；有效区域数 均值 %.1f"
          % (res["per_joint_structure"]["mean_top3_share"],
             res["per_joint_structure"]["mean_n_helping"]), flush=True)

    out = a.out or ("VALUE65_f%d.json" % a.fold)
    with open(os.path.join(DEST, out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved %s" % out, flush=True)


if __name__ == "__main__":
    main()

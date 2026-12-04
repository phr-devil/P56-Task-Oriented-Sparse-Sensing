# -*- coding: utf-8 -*-
"""R64 | 推理期方向场投影算子（零重训）

思路：方向头若只读**冻结**特征（`--dirfreeze`），主干预测与不装方向头时逐位相同，
方向头就是一个"纯探针"——它不改变预测，但提供了一个**与位置预测独立的骨段方向估计**。
于是可以在推理期做一次**受可观测性门控的几何投影**：

    p_child ← p_parent + ‖p_child − p_parent‖ · û_probe     仅当 cov_child < τ

这就是"何时该用结构先验"的可部署形式：cov 低（该关节几乎没被观测）→ 方向先验补位；
cov 高（信息已足）→ 完全不动。

本脚本扫描 τ ∈ [0,1]，检验一个可判伪的预言：
**最优 τ 应接近 R63 受控回归给出的符号翻转点 cov\*≈0.238**。

用法：
  python r64_proj.py --tag dg_p_f0 --fold 0 --out PROJ_f0.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r56_lib as L  # noqa: E402
import r63_japi3 as J3  # noqa: E402
from r55_data import joint_err  # noqa: E402

DEST = os.path.join(HERE, "r62_out")
DIAG = J3.DIAG
DIRJ = J3.DIRJ
PARENT = J3.PARENT
BUDGETS = J3.BUDGETS
JN = J3.JN
KS = [1, 2, 4, 10, 20, 36, 72]
TAUS = [0.0, 0.1, 0.15, 0.2, 0.238, 0.3, 0.4, 0.5, 0.7, 1.0]


def project(P, cov, dirs, tau):
    """P:(n,NJ,2) ×DIAG 单位；cov:(n,NJ)；dirs:(n,6,2) 单位向量 → 投影后 P 与生效掩码"""
    P = P.copy()
    hit = np.zeros((P.shape[0], len(DIRJ)), bool)
    for jj, j in enumerate(DIRJ):
        p = PARENT[j]
        if p < 0:
            continue
        m = cov[:, j] < tau
        if not m.any():
            continue
        d = P[:, j] - P[:, p]
        L = np.linalg.norm(d, axis=-1, keepdims=True)      # 保留预测骨长
        u = dirs[:, jj]                                    # 探针给出的单位方向
        cand = P[:, p] + L * u
        P[:, j] = np.where(m[:, None], cand, P[:, j])
        hit[:, jj] = m
    return P, hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="dg_p_f0")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--ref-tag", default="m_f0s0", help="对照（应为同一主干、无投影）")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-frames", type=int, default=0, dest="max_frames")
    a = ap.parse_args()

    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    if a.max_frames:
        te = te[:a.max_frames]
    meanE = J3.SP.region_energy(ds.P[tr]).mean(0)
    prior_np = J3.build_prior(ds, tr)
    dev = torch.device("cpu")
    prior = torch.from_numpy(prior_np).to(dev)

    net = J3.JAPI(w=32, ablate="ionly", rgrid=3, dfreeze=True)
    net.refine = True
    sd = torch.load(os.path.join(DEST, "JAPI3_%s.pt" % a.tag), map_location=dev)
    net.load_state_dict(sd)
    net.eval()

    gt = ds.J[te]
    vis = ds.V[te]
    rng = np.random.RandomState(0)
    bs = 256
    out = {"tag": a.tag, "fold": a.fold, "ref_tag": a.ref_tag,
           "taus": TAUS, "budget": {}}

    for bud in BUDGETS:
        Ps, Cs, Ds = [], [], []
        with torch.no_grad():
            for i in range(0, len(te), bs):
                idx = te[i:i + bs]
                x, rr, g_, v_ = J3.make_batch(ds, idx, bud, "center", rng, meanE)
                p, ls, wg, _ = net(x.to(dev), torch.full((len(idx),), bud, device=dev),
                                   rr.to(dev), prior)
                Ps.append(p.cpu().numpy())
                Cs.append(net._cov.cpu().numpy())
                Ds.append(net._dir.cpu().numpy())
        P = np.concatenate(Ps).astype(np.float64) * DIAG
        C = np.concatenate(Cs).astype(np.float64)
        Dv = np.concatenate(Ds).astype(np.float64)
        kk = max(1, int(round(bud * J3.SP.NRG)))

        e0 = float(np.mean(np.nanmean(joint_err(P, gt, vis), axis=1)))
        rows = {}
        for tau in TAUS:
            Pp, hit = project(P, C, Dv, tau)
            e = float(np.mean(np.nanmean(joint_err(Pp, gt, vis), axis=1)))
            pj = np.nanmean(joint_err(Pp, gt, vis), axis=0) / \
                np.maximum(np.nanmean(joint_err(P, gt, vis), axis=0), 1e-9) - 1
            rows["%.3f" % tau] = {
                "err": e, "rel_pct": (e / e0 - 1) * 100,
                "frac_proj": float(hit.mean()),
                "per_joint_pct": {JN[j]: float(pj[j] * 100) for j in range(J3.NJ)}}
        best = min(rows.items(), key=lambda kv: kv[1]["err"])
        out["budget"]["k%d" % kk] = {
            "err_unproj": e0, "best_tau": float(best[0]), "best_err": best[1]["err"],
            "best_rel_pct": best[1]["rel_pct"],
            "cov_mean_dirj": float(C[:, DIRJ].mean()),
            "cov_frac_below_star": float((C[:, DIRJ] < 0.238).mean()),
            "by_tau": rows}
        print("k=%-3d  unproj %.5f  best tau=%.3f (%.5f, %+.2f%%)  frac<.238 %.3f"
              % (kk, e0, float(best[0]), best[1]["err"], best[1]["rel_pct"],
                 out["budget"]["k%d" % kk]["cov_frac_below_star"]), flush=True)

    fn = a.out or ("PROJ_%s.json" % a.tag)
    with open(os.path.join(DEST, fn), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("saved", fn)


if __name__ == "__main__":
    main()

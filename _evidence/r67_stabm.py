# -*- coding: utf-8 -*-
r"""R67-C2 · 边际估计的帧预算稳定性（比"序列重合率"更直接、且便宜 12 倍）

为什么换指标：贪心序列是"边际估计"的下游，且被路径依赖放大（一步不同则后续全不同）。
R66 的 CTRL 已经发现 600 vs 1440 帧的序列只有 2/5 重合，但那是**下游**指标。
本轮直接测上游：**固定上下文 S，72 个候选的边际排序随帧预算怎么变**。

输出
  · 预算对之间的 Spearman ρ、top-5 重合、max|Δmarginal|（px）
  · 结论量：要把 top-5 稳定在 4/5 以上需要多少帧

产物：r62_out/STABM67_f{F}.json
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import stats as st

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP                 # noqa: E402
import r56_lib as L                     # noqa: E402
import r63_japi3 as J3                  # noqa: E402
import r65_layout as LY                 # noqa: E402
from r66_oof2 import inner_groups       # noqa: E402
from r67_sel import Probe3, load_net    # noqa: E402

DEST = LY.DEST
NRG = LY.NRG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--budgets", default="150,300,600,1200,2400")
    ap.add_argument("--contexts", default="none,s2")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    ds = L.Data()
    budgets = [int(x) for x in a.budgets.split(",")]
    res = {"budgets": budgets, "per_fold": {}}
    for F in [int(x) for x in a.folds.split(",")]:
        tr, te = ds.folds(5, 0)[F]
        meanE = SP.region_energy(ds.P[tr]).mean(0)
        prior = torch.from_numpy(J3.build_prior(ds, tr))
        net = load_net(F, "strict", j=0)
        ite = inner_groups(ds, F)[0][1]
        order_E = [int(x) for x in np.argsort(-SP.region_energy(ds.P[tr]).mean(0))]
        ctxs = {}
        for cname in [x for x in a.contexts.split(",") if x]:
            ctxs[cname] = [] if cname == "none" else order_E[:2]
        fold = {"n_frames_avail": int(len(ite)), "marg": {}}
        for nf in budgets:
            idx = LY.spread(ite, min(nf, len(ite)))
            pr = Probe3(ds, net, idx, prior, meanE,
                        os.path.join(DEST, "C67m_%d_%d.npz" % (F, len(idx))))
            for cname, S in ctxs.items():
                base = pr.stats(S)
                v = np.full(NRG, np.nan)
                for r in range(NRG):
                    if r in S:
                        continue
                    st_ = pr.stats(S + [r])
                    d = base["per_subj"] - st_["per_subj"]
                    d = d[~np.isnan(d)]
                    v[r] = float(d.mean())
                fold["marg"]["%s@%d" % (cname, len(idx))] = v.tolist()
            pr.flush()
            print("  [f%d] %d frames done (calls %d)" % (F, len(idx), pr.calls), flush=True)
        # 预算对比较
        cmp = {}
        for cname in ctxs:
            keys = [k for k in fold["marg"] if k.startswith(cname + "@")]
            keys = sorted(keys, key=lambda x: int(x.split("@")[1]))
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    A = np.array(fold["marg"][keys[i]], float)
                    B = np.array(fold["marg"][keys[j]], float)
                    m = ~(np.isnan(A) | np.isnan(B))
                    if m.sum() < 8:
                        continue
                    rho = float(st.spearmanr(A[m], B[m]).correlation)
                    ta = list(np.argsort(-np.where(np.isnan(A), -1e9, A))[:5])
                    tb = list(np.argsort(-np.where(np.isnan(B), -1e9, B))[:5])
                    cmp["%s|%s" % (keys[i], keys[j])] = {
                        "rho": rho, "top5_overlap": len(set(ta) & set(tb)),
                        "max_abs_dmarg": float(np.nanmax(np.abs(A - B)))}
                    print("  %-24s ρ=%+.3f top5=%d/5 max|Δ|=%.2f px"
                          % ("%s vs %s" % (keys[i], keys[j]), rho,
                             len(set(ta) & set(tb)), float(np.nanmax(np.abs(A - B)))), flush=True)
        fold["cmp"] = cmp
        res["per_fold"]["f%d" % F] = fold

    json.dump(res, open(os.path.join(DEST, "STABM67.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved STABM67.json")


if __name__ == "__main__":
    main()

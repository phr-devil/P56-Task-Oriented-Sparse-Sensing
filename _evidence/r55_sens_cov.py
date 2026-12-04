# -*- coding: utf-8 -*-
"""R55 | 功能敏感度是否随遮盖档改变（跨域可迁移性）

对同一模型，分别在 uncover/cover1/cover2 的训练帧上做区域遮挡敏感度，
比较三张图的秩相关与 top-k 重合，并做跨档选点（用 A 档敏感度选点，在 B 档评测）。
"""
import argparse
import json
import os

import numpy as np

import r55_sparse as SP
from r55_data import R, C, SLP, joint_err
from r55_eval_sparse import eval_mask, load_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "_evidence", "r55_out")


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main(a):
    ds = SLP()
    tr, te = ds.folds(5, a.foldseed)[a.fold]
    x = ((ds.x - ds.mu) / ds.sd).astype(np.float32)
    x0 = float((0.0 - ds.mu) / ds.sd)
    model = load_model(a.model, os.path.join(OUTD, "model_%s_f%d_s%d.pt" % (a.model, a.fold, a.seed)))
    sens = {}
    for c in (0, 1, 2):
        idx = tr[ds.cov[tr] == c]
        sens[c] = SP.occlusion_sensitivity(model, x, idx, nsub=a.nsub)
    out = {"model": a.model, "fold": a.fold,
           "spearman": {"01": spearman(sens[0], sens[1]), "02": spearman(sens[0], sens[2]),
                        "12": spearman(sens[1], sens[2])},
           "sens": {str(c): [round(float(v), 4) for v in sens[c]] for c in (0, 1, 2)}}
    for B in a.budgets:
        k = SP.budget_k(B)
        out.setdefault("cross", {})["%.3f" % B] = {}
        for src in (0, 1, 2):
            sel = np.tile(np.argsort(-sens[src])[:k], (len(te), 1))
            keep = SP.mask_from_regions(sel)
            p = eval_mask(model, x, x0, keep, te)
            e = joint_err(p, ds.J[te], ds.V[te])
            row = {"overall": round(float(np.nanmean(e)), 5)}
            for c in (0, 1, 2):
                row["cov%d" % c] = round(float(np.nanmean(e[ds.cov[te] == c])), 5)
            out["cross"]["%.3f" % B]["src%d" % src] = row
            print("B=%.3f src=cov%d  %s" % (B, src, row), flush=True)
    tag = "senscov_%s_f%d_s%d" % (a.model, a.fold, a.seed)
    with open(os.path.join(OUTD, tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("spearman", out["spearman"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="cnx")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--foldseed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--nsub", type=int, default=300)
    p.add_argument("--budgets", nargs="+", type=float, default=[5 / 72, 10 / 72, 20 / 72])
    main(p.parse_args())

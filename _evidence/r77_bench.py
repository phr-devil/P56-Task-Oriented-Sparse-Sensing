# -*- coding: utf-8 -*-
"""R77 · 统一实验框架冒烟（只验证"同测量信息、同划分、同协议下可公平比较"）。

不做科学结论：样本小（400 训练 / 200 测试）、单折、单布局，只证明
`measurement × decoder` 矩阵能跑通，且 JAPI 在 `region_mean` 下确实只看到
区域常数场（信息量与岭一致）。

用法
----
>>> python r77_bench.py            # 冒烟
>>> python r77_bench.py --full     # 打印完整 R77-B 矩阵（不执行）
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r77_measure as M          # noqa: E402
import r77_models as MD          # noqa: E402
import r77_stats as ST           # noqa: E402


def frame_err_px(pred_norm, gt_px, vis):
    """pred 是归一化坐标（除以 DIAG），gt 是像素坐标。"""
    d = np.linalg.norm(pred_norm * MD.DIAG - gt_px, axis=-1)
    d = np.where(vis > 0, d, np.nan)
    return np.nanmean(d, axis=1)


def run_case(ds, kind, dec, tr_idx, te_idx, layout, prior_t, n_train=400,
             seed=0):
    rng = np.random.RandomState(seed)
    tr = tr_idx if len(tr_idx) <= n_train else np.sort(
        rng.choice(tr_idx, size=n_train, replace=False))
    t0 = time.time()
    Xtr, mtr = M.measure(ds.xn[tr], layout, kind, fill=0.0)
    Xte, mte = M.measure(ds.xn[te_idx], layout, kind, fill=0.0)
    Ytr = (ds.J[tr] / MD.DIAG).astype(np.float64)
    Yte = (ds.J[te_idx] / MD.DIAG).astype(np.float64)
    Vtr = (ds.V[tr] > 0).astype(np.float64)
    Vte = (ds.V[te_idx] > 0).astype(np.float64)

    if dec.needs_field:
        x0 = float((0.0 - ds.mu) / ds.sd)
        dec.prior = prior_t
        Ftr = MD.field_input(Xtr, mtr, x0=x0)
        Fte = MD.field_input(Xte, mte, x0=x0)
        dec.fit(Ftr, Ytr, Vtr)
        pred = dec.predict(Fte)
    else:
        dec.fit(Xtr, Ytr, Vtr)
        pred = dec.predict(Xte)

    e = frame_err_px(pred, ds.J[te_idx], ds.V[te_idx])
    subj = ST.subject_mean(e, ds.sid[te_idx])
    return {"kind": kind, "decoder": dec.name, "layout": layout,
            "n_train": int(len(tr)), "n_test": int(len(te_idx)),
            "nominal_err_px_foldmean": float(np.mean(list(subj.values()))),
            "n_subjects": len(subj), "info": dec.info(),
            "cost": {k: v for k, v in mtr.items() if not k.startswith("_")},
            "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--frames", type=int, default=200)
    a = ap.parse_args()
    if a.full:
        print(json.dumps(MD.smoke_matrix(), ensure_ascii=False, indent=1))
        return

    import r55_sparse as SP
    import r63_japi3 as J3
    import r56_lib as L

    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    rng = np.random.RandomState(4242)
    te_idx = np.sort(rng.choice(te, size=min(a.frames, len(te)), replace=False))
    meanE = SP.region_energy(ds.P[tr])
    prior_t = torch.from_numpy(J3.build_prior(ds, tr))
    layout = [38, 40, 9, 21]
    ck = os.path.join(HERE, "r62_out", "JAPI3_rep_m_f0.pt")

    cases = [
        ("region_mean", "ridge"),
        ("region_mean", "mlp"),
        ("region_mean", "japi_legacy"),
        ("full", "japi_legacy"),
    ]
    rows = []
    for kind, dname in cases:
        if dname.startswith("japi"):
            obj = MD.JAPIDecoder(topo=dname.split("_", 1)[1], ckpt=ck, prior=prior_t)
        else:
            obj = MD.make_decoder(dname)
        r = run_case(ds, kind, obj, tr, te_idx, layout, prior_t)
        r["cost"].pop("nominal_positions_px_colrow", None)
        rows.append(r)
        print("%-12s %-12s n_scalars=%3d  err=%.2f px  (%.1fs)"
              % (kind, r["decoder"], r["cost"]["n_scalars"],
                 r["nominal_err_px_foldmean"], r["seconds"]))

    out = {"version": "r77-bench-smoke", "fold": a.fold, "layout": layout,
           "n_test": int(len(te_idx)), "rows": rows,
           "warning": ("冒烟：单折、400 训练帧、小样本；**不得**作为性能结论。"
                       "full+ridge 是故意的不公平组合（896 维线性），用于展示口径差。"),
           "matrix": MD.smoke_matrix()}
    p = os.path.join(HERE, "r62_out", "R77BENCH.json")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()

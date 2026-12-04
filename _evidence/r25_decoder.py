"""R25B：解码器比较（固定采样策略 = 静态 9 区布局，只换解码器）。

候选
----
mean       未读区取按区无条件均值（R24 的 static 口径）
b2         未读区取按区回归截距
zero       未读区直接置 0（极端稀疏）
n1         标量 γ 校准（对准恒等式里的 E）
dual       质量空间基础 + 份额空间逐区权重
mridge     掩码感知 Ridge（已观测区质量 → 未读区质量，内层选 λ）
mridge_log 同上但 log 空间（轻量非线性）
mridge_zip 同上 + 份额空间零膨胀阈值
sridge     直接份额解码（覆盖率 α + 未读成分 q）

所有拟合只用训练折；`M4a` 由 `r24_lib.score` 给出（口径不变）。
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import r25_lib as Q
import r24_lib as R

ORDER = ["mean", "b2", "zero", "n1", "dual", "mridge", "mridge_log", "mridge_zip", "sridge"]


def mk(name, prior_m, prior_b2, sd, a2, b2):
    if name == "mean":
        return Q.MeanPrior(prior_m, sd, a2, b2)
    if name == "b2":
        return Q.InterceptPrior(prior_b2, sd, a2, b2)
    if name == "zero":
        return Q.ZeroPrior(prior_m, sd, a2, b2)
    if name == "n1":
        return Q.N1Scale(prior_m, sd, a2, b2)
    if name == "dual":
        return Q.DualWeights(prior_m, sd, a2, b2)
    if name == "mridge":
        return Q.MaskRidge(prior_m, sd, a2, b2)
    if name == "mridge_log":
        return Q.MaskRidge(prior_m, sd, a2, b2, log=True)
    if name == "mridge_zip":
        return Q.MaskRidge(prior_m, sd, a2, b2)
    if name == "sridge":
        return Q.ShareRidge(prior_m, sd, a2, b2)
    raise KeyError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1", choices=["d1", "ego", "stag"])
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--policy", default="static", choices=["static", "ucb"])
    ap.add_argument("--n_train", type=int, default=200)
    args = ap.parse_args()
    t0 = time.time()
    ds = {"d1": R.ds_d1, "ego": R.ds_ego, "stag": R.ds_stag}[args.db]()
    tag = ds.name if ds.name != "EgoTactile" else "EGO"
    fold_keys = sorted(ds.folds)
    if args.folds:
        fold_keys = fold_keys[: args.folds]
    nreg = ds.nreg
    per = {k: [] for k in ORDER}
    extra = {k: [] for k in ORDER}
    get = Q.getrec(ds)

    for fi, g in enumerate(fold_keys):
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        _h, sd = R.region_sd(tot)
        sub2, a2, b2 = R.bank(tot, ds, ks=(2,))[2]
        prior_m = np.array([tot["Sy"][r] / max(tot["N"], 1.0) for r in range(nreg)])
        regs = Q.static_regions(b2)
        recs = get(g)
        # 训练样本（每个 fold 只算一次，所有解码器共用）
        Y, C = Q.train_frames(ds, g, sub2, n_per_rec=2, seed=1000 + fi, max_frames=args.n_train)
        if Y.size == 0:
            continue
        za = a2[:, None] * C + b2[:, None]
        za = np.maximum(za, 0.0)
        masks = Q.random_masks(nreg, Y.shape[1], m=Q.M_REG, seed=7 + fi)
        fdesc = np.arange(Y.shape[1]) % max(len(fold_keys) - 1, 2)
        for name in ORDER:
            dec = mk(name, prior_m, b2, sd, a2, b2)
            if dec.needs_fit:
                kw = dict(masks=masks, za=za, folds=fdesc)
                dec.fit(Y, C, **kw)
            pol = (Q.StaticPolicy(regs, sub2) if args.policy == "static"
                   else Q.UCBPolicy(sub2, b2, sd, m=Q.M_REG, beta=0.5))
            o = Q.run_cfg(recs, pol, dec, nreg, a2, b2)
            per[name].append(float(o["M4a"]))
            extra[name].append({"ZFR": float(o.get("ZFR", np.nan)),
                                "nodes": float(o["mean_nodes_per_frame"])})
        if (fi + 1) % 5 == 0 or fi == len(fold_keys) - 1:
            best = min(ORDER, key=lambda k: np.nanmean(per[k]) if per[k] else 9)
            print(f"  [{tag}] {fi+1}/{len(fold_keys)} best={best} "
                  f"{np.nanmean(per[best]):.4f} (t={time.time()-t0:.0f}s)", flush=True)

    base = np.array(per["mean"], float)
    res = {}
    for name in ORDER:
        v = np.array(per[name], float)
        ok = np.isfinite(v) & np.isfinite(base)
        d = v[ok] - base[ok]
        n = int(ok.sum())
        se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        res[name] = {"M4a": float(np.nanmean(v)), "delta_vs_mean": float(d.mean()) if n else float("nan"),
                     "t": float(d.mean() / se) if se and se == se and se > 0 else float("nan"),
                     "win_folds": int((d < 0).sum()), "n_folds": n,
                     "sd_across_folds": float(np.nanstd(v))}
    out = {"db": tag, "policy": args.policy, "nreg": nreg, "n_folds": len(per["mean"]),
           "order": ORDER, "results": res, "runtime_s": round(time.time() - t0, 1),
           "note": "M4a 越低越好；delta_vs_mean = 该解码器 - mean 基线（负 = 更好）"}
    fn = f"R25B_DEC_{tag}_{args.policy}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[{tag}/{args.policy}] " + " ".join(f"{k}={res[k]['M4a']:.4f}" for k in ORDER), flush=True)
    print(f"[{tag}/{args.policy}] " + " ".join(f"{k}:{res[k]['delta_vs_mean']:+.4f}" for k in ORDER), flush=True)


if __name__ == "__main__":
    main()

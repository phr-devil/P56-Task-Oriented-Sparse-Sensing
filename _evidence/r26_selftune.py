# -*- coding: utf-8 -*-
"""R26 自校正：不用试跑，直接从训练侧统计学推出最优深度 s*。

模型（carry 解码下的逐区期望误差）
----------------------------------
读一次区 r 的 s 个 sensel，得到质量估计 m = a_r(s)·Σx + b_r(s)，
之后最多 P-1 帧沿用该值（P = ceil(nreg / (18//s))）。于是
    E[(ŷ - y)²] ≈ σ²_r(s) + D²_r(P-1)
σ²_r(s) = 训练侧「仿射估计 vs 密集真值」的残差方差（测量噪声，随 s 下降）
D²_r(L) = 训练侧「y_{t+L} - y_t」的方差（时序漂移，随 L 上升）
两者都只用训练折（与 g 折完全不相交）的密集真值，**不需要测试侧任何标签**。

预测式：s* = argmin_s  Σ_r [ σ̂²_r(s) + D̂²_r(P(s)-1) ] / Σ_r mean(y_r²)
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

import r26_lib as X
import r24_lib as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--ss", default="1,2,3,4,6,9")
    ap.add_argument("--max_lag", type=int, default=24)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max_recs", type=int, default=6)
    ap.add_argument("--max_frames", type=int, default=400)
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)
    if args.folds:
        keys = keys[: args.folds]
    nreg = ds.nreg
    get = R.get(ds)
    ss = [int(x) for x in args.ss.split(",")]

    pred, detail = [], []
    for g in keys:
        ctx = X.fold_ctx(ds, g)
        tot = ctx["tot"]
        tr = [k for k in sorted(ds.folds) if k != g][: args.max_recs]
        recs = [r for k in tr for r in get(k)[:2]]

        # 逐区 y² 与漂移方差
        y2 = np.zeros(nreg)
        nf = 0
        drift = {L: np.zeros(nreg) for L in range(1, args.max_lag + 1)}
        dn = {L: 0 for L in range(1, args.max_lag + 1)}
        for _j, Rt, _X in recs:
            y = np.asarray(Rt, float)[:, : args.max_frames]
            if y.shape[1] < 2:
                continue
            y2 += (y ** 2).sum(axis=1)
            nf += y.shape[1]
            for L in drift:
                if y.shape[1] > L:
                    d = (y[:, L:] - y[:, :-L]) ** 2
                    drift[L] += d.sum(axis=1)
                    dn[L] += d.shape[1]
        y2 /= max(nf, 1)
        D2 = {L: drift[L] / max(dn[L], 1) for L in drift}
        D2[0] = np.zeros(nreg)

        # 逐 s 的测量残差方差
        sig = {}
        for s in ss:
            sub_s, a_s, b_s = R.bank(tot, ds, ks=(s,))[s]
            acc = np.zeros(nreg)
            cnt = 0
            for _j, Rt, XX in recs:
                y = np.asarray(Rt, float)[:, :: args.stride][:, : args.max_frames]
                XXs = np.asarray(XX, float)[:, :: args.stride][:, : args.max_frames]
                if y.shape[1] == 0:
                    continue
                m = np.zeros_like(y)
                for r in range(nreg):
                    idx = np.asarray(sub_s[r], int)
                    if idx.size == 0:
                        m[r] = y[r]
                        continue
                    m[r] = np.maximum(a_s[r] * XXs[idx, :].sum(axis=0) + b_s[r], 0.0)
                acc += ((m - y) ** 2).sum(axis=1)
                cnt += y.shape[1]
            sig[s] = acc / max(cnt, 1)

        # 预测
        curve = {}
        for s in ss:
            n_cov = max(1, min(nreg, 18 // s))
            P = int(math.ceil(nreg / n_cov))
            L = min(max(P - 1, 0), args.max_lag)
            e = float(np.mean((sig[s] + D2[L]) / np.maximum(y2, 1e-12)))
            curves = e
            curve[s] = {"n_cov": n_cov, "P": P, "lag": L, "err": curves,
                        "sigma2_rel": float(np.mean(sig[s] / np.maximum(y2, 1e-12))),
                        "drift2_rel": float(np.mean(D2[L] / np.maximum(y2, 1e-12)))}
        s_best = min(curve, key=lambda s: curve[s]["err"])
        pred.append(s_best)
        detail.append({"fold": str(g), "s_best": int(s_best), "curve": curve})
        print(f"  {tag} fold {g}: s*={s_best} " +
              " ".join(f"s{s}:{curve[s]['err']:.4f}" for s in ss), flush=True)

    res = {"db": tag, "n_folds": len(keys), "nreg": nreg, "ss": ss,
           "s_star_per_fold": [int(x) for x in pred],
           "s_star_mode": int(np.bincount(np.asarray(pred) == 0).size and
                              np.bincount([ss.index(x) for x in pred]).argmax()) if pred else None,
           "detail": detail, "runtime_s": round(time.time() - t0, 1)}
    res["s_star_mode"] = int(ss[int(np.bincount([ss.index(x) for x in pred]).argmax())])
    fn = f"R26J_SELFTUNE_{tag}.json"
    json.dump(res, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[{tag}] s* per fold={res['s_star_per_fold']} mode={res['s_star_mode']} "
          f"{res['runtime_s']}s -> {fn}", flush=True)


if __name__ == "__main__":
    main()

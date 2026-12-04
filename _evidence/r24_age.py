"""R24H：未观测单元的误差是否随「观测年龄」增长？—— R25 方向的**前提检验**。

动机（来自 R24G）：三库中未读单元贡献了 13%–64% 的误差质量；换解码先验引起的 M4a 变化
是换策略的 1.4–6.9 倍。若未读误差随 age 单调增长，则"age 条件的解码先验"是一个
有前提支撑的方向；若无关，则该方向应当被否掉。

只做测量，不引入新策略：
  对每折的每个 (区, 帧) 若该帧未读，记 age = 距该区上次被读的帧数（从未读过记 -1 →
  用 W 截断），记 L = |cs_h − cs_t|。按 age 分桶统计 mean(L)，并给 Spearman 相关。

口径说明：`age` 在首个读点之前无定义，全部归入桶 "pre"（pre-first-read），单独报告。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import r19_a0 as A0
import r24_lib as R
from r24_confound import DynD, StaticD

HERE = Path(__file__).resolve().parent
BUCKETS = [(0, 0), (1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, 10 ** 9)]


def spearman(a, b):
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = {"d1": (R.ds_d1, "D1"), "ego": (R.ds_ego, "EGO"),
               "stag": (R.ds_stag, "STAG")}[args.db]
    ds, tag = ds(), tag
    getrec, nreg = R.get(ds), ds.nreg
    # 每库用该库表现更好的解码先验（D1/EGO→b2，STAG→mean），只跑 4 个角
    use_mean = (tag == "STAG")
    corners = ("sbs", "sb", "rnd", "ucb")
    acc = {k: {"ages": [], "L": [], "pre_L": []} for k in corners}

    for fi, g in enumerate(sorted(ds.folds)):
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        _h, sd = R.region_sd(tot)
        banks = R.bank(tot, ds, ks=(1, 2, 3))
        sub2, _a2, b2 = banks[2]
        prior_pol = b2.copy()
        pdec = tot["Sy"] / max(tot["N"], 1.0) if use_mean else prior_pol
        recs = getrec(g)
        sub_b = {int(r): sub2[int(r)] for r in np.argsort(-prior_pol)[:9]}
        sub_bs = {int(r): sub2[int(r)] for r in np.argsort(-(prior_pol + 0.5 * sd))[:9]}
        Ab, Bb = R.fit_affine(tot, sub_b, ds.locmap, nreg)
        As, Bs = R.fit_affine(tot, sub_bs, ds.locmap, nreg)
        plans = {
            "sbs": StaticD(sub_bs, As, Bs, pdec, nreg),
            "sb": StaticD(sub_b, Ab, Bb, pdec, nreg),
            "rnd": DynD(banks, nreg, 9, sd, prior_pol, pdec, mode="rand",
                        rng=np.random.default_rng(101)),
            "ucb": DynD(banks, nreg, 9, sd, prior_pol, pdec, mode="ucb", beta=0.5),
        }
        for k, pl in plans.items():
            for j, Rt, X in recs:
                W = Rt.shape[1]
                st = pl.init(W)
                Rh = np.empty((Rt.shape[0], W))
                cov = np.zeros((Rt.shape[0], W), dtype=bool)
                for t in range(W):
                    nodes = pl.select(st, t)
                    flat = (np.concatenate([np.asarray(v, dtype=int) for _r, v in nodes])
                            if nodes else np.zeros(0, dtype=int))
                    obs = X[flat, t].astype(np.float64) if flat.size else np.zeros(0)
                    pl.update(st, t, nodes, obs)
                    Rh[:, t] = pl.decode(st, t)
                    for r, _arr in nodes:
                        cov[r, t] = True
                cs_t, cs_h, ok = A0._cs(np.asarray(Rt, float), Rh)
                if cs_t.shape[1] == 0:
                    continue
                L = np.abs(cs_h - cs_t)
                cv = cov[:, ok]
                T = cs_t.shape[1]
                tt = np.arange(T)
                idx = np.where(cv, tt[None, :], -1)
                last = np.maximum.accumulate(idx, axis=1)
                unread = ~cv
                pre = unread & (last < 0)
                post = unread & (last >= 0)
                if pre.any():
                    acc[k]["pre_L"].extend(L[pre].tolist())
                if post.any():
                    acc[k]["ages"].extend((tt[None, :] - last)[post].tolist())
                    acc[k]["L"].extend(L[post].tolist())
        if fi % 5 == 0 or fi == len(ds.folds) - 1:
            print(f"  [{tag}] {fi+1}/{len(ds.folds)} {time.time()-t0:.0f}s", flush=True)

    out = {"db": ds.name, "prior": "mean" if use_mean else "b2", "cells": {}}
    for k in corners:
        a = np.asarray(acc[k]["ages"], float); L = np.asarray(acc[k]["L"], float)
        row = {"n_unread_cells": int(a.size),
               "mean_L_unread": float(L.mean()) if L.size else float("nan"),
               "mean_L_pre_first_read": float(np.mean(acc[k]["pre_L"])) if acc[k]["pre_L"] else float("nan"),
               "spearman_age_L": spearman(a, L) if a.size > 2 else float("nan"),
               "buckets": []}
        for lo, hi in BUCKETS:
            m = (a >= lo) & (a <= hi)
            row["buckets"].append({"age": f"{lo}-{hi if hi < 10**9 else 'inf'}",
                                   "n": int(m.sum()),
                                   "mean_L": float(L[m].mean()) if m.any() else float("nan")})
        out["cells"][k] = row
    out["runtime_s"] = round(time.time() - t0, 1)
    (HERE / f"R24H_{tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    print(f"\n[{tag}] prior={out['prior']}  未读单元误差 vs 观测年龄")
    print(f"  {'cell':5s} {'n':>7s} {'meanL':>8s} {'pre':>8s} {'rho':>7s}   " +
          " ".join(f"{b['age']:>6s}" for b in out["cells"]["ucb"]["buckets"]))
    for k in corners:
        r = out["cells"][k]
        print(f"  {k:5s} {r['n_unread_cells']:7d} {r['mean_L_unread']:8.5f} "
              f"{r['mean_L_pre_first_read']:8.5f} {r['spearman_age_L']:+7.3f}   " +
              " ".join(f"{b['mean_L']:6.4f}" for b in r["buckets"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""R24G：把 2×2 的误差按「读到 / 未读」切开，定位 R24F 的**先验约定效应**落在哪一格。

R24F 结论：交互项在 D1/STAG 上对先验约定稳健，在 EGO 上**符号翻转**
（unified_mean +0.0047 ns vs unified_b2 −0.0923 t=−11.68）。本脚本回答：
  翻转是"机制失效"，还是"解码器在特定选点集上的先验错配"？

做法（不引入任何新策略，只做分解）：
  对同一折、同一配置，保留 `(cov, Rt, Rh)`，用 `_cs` 归一化后取 `L=|cs_h−cs_t|`，
  分别统计 `mae_read`（被读单元的均值）与 `mae_unread`（未读单元的均值），
  另记 `unread_share_of_L = Σ|L|_unread / Σ|L|`（未读单元占误差质量的比例）
  与 `prior_gap = mean_{未读区}(pdec_r − 该区真实平均份额)`（先验错配量）。

判定口径：
  - 若翻转只表现为 `mae_unread` 的大幅变化，而 `mae_read` 几乎不动 ⇒ **解码器/先验依赖**；
  - 若 `mae_read` 也同步反向 ⇒ **机制失效**（信息结构本身变了）。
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


def run_split(recs, plan, nreg):
    """单折运行，返回读/未读分解。"""
    Rt_by, Rh_by, cov_by = {}, {}, {}
    for j, Rt, X in recs:
        W = Rt.shape[1]
        st = plan.init(W)
        Rh = np.empty((Rt.shape[0], W), dtype=np.float64)
        cov = np.zeros((Rt.shape[0], W), dtype=bool)
        for t in range(W):
            nodes = plan.select(st, t)
            flat = (np.concatenate([np.asarray(v, dtype=int) for _r, v in nodes])
                    if nodes else np.zeros(0, dtype=int))
            if flat.size > R.K:
                raise RuntimeError(f"budget {flat.size} > {R.K}")
            obs = X[flat, t].astype(np.float64) if flat.size else np.zeros(0)
            plan.update(st, t, nodes, obs)
            Rh[:, t] = plan.decode(st, t)
            for r, _arr in nodes:
                cov[r, t] = True
        Rt_by[j], Rh_by[j], cov_by[j] = np.asarray(Rt, float), Rh, cov
    return Rt_by, Rh_by, cov_by


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = {"d1": (R.ds_d1, "D1"), "ego": (R.ds_ego, "EGO"),
               "stag": (R.ds_stag, "STAG")}[args.db]
    ds, tag = ds(), tag
    getrec, nreg = R.get(ds), ds.nreg
    corners = ("sbs", "sb", "rnd", "ucb")
    cfgs = ("unified_mean", "unified_b2")
    acc = {c: {k: [] for k in corners} for c in cfgs}

    for fi, g in enumerate(sorted(ds.folds)):
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        _h, sd = R.region_sd(tot)
        banks = R.bank(tot, ds, ks=(1, 2, 3))
        sub2, _a2, b2 = banks[2]
        prior_pol = b2.copy()
        prior_mean = tot["Sy"] / max(tot["N"], 1.0)
        recs = getrec(g)
        sub_b = {int(r): sub2[int(r)] for r in np.argsort(-prior_pol)[:9]}
        sub_bs = {int(r): sub2[int(r)] for r in np.argsort(-(prior_pol + 0.5 * sd))[:9]}
        Ab, Bb = R.fit_affine(tot, sub_b, ds.locmap, nreg)
        As, Bs = R.fit_affine(tot, sub_bs, ds.locmap, nreg)

        for cfg, pdec in (("unified_mean", prior_mean), ("unified_b2", prior_pol)):
            plans = {
                "sbs": StaticD(sub_bs, As, Bs, pdec, nreg),
                "sb": StaticD(sub_b, Ab, Bb, pdec, nreg),
                "rnd": DynD(banks, nreg, 9, sd, prior_pol, pdec, mode="rand",
                            rng=np.random.default_rng(101)),
                "ucb": DynD(banks, nreg, 9, sd, prior_pol, pdec, mode="ucb", beta=0.5),
            }
            for k, pl in plans.items():
                Rt_by, Rh_by, cov_by = run_split(recs, pl, nreg)
                m4a = float(A0.m4a_of(Rt_by, Rh_by)["M4a"])
                Ls, mr, mu, ur, gapnum, gapden = [], [], [], [], 0.0, 0
                for j in Rt_by:
                    cs_t, cs_h, ok = A0._cs(Rt_by[j], Rh_by[j])
                    if cs_t.shape[1] == 0:
                        continue
                    L = np.abs(cs_h - cs_t)
                    cv = cov_by[j][:, ok]
                    Ls.append(L)
                    if cv.any():
                        mr.append(float(L[cv].mean()))
                    if (~cv).any():
                        mu.append(float(L[~cv].mean()))
                        ur.append(float(L[~cv].sum() / max(L.sum(), 1e-12)))
                        # 先验错配：未读区先验 vs 该区真实平均份额
                        unread_r = ~cv.all(axis=1)
                        if unread_r.any():
                            sh = cs_t[unread_r].mean(axis=1)
                            gapnum += float((pdec[np.where(unread_r)[0]] - sh).sum())
                            gapden += int(unread_r.sum())
                acc[cfg][k].append({
                    "M4a": m4a,
                    "mae_read": float(np.mean(mr)) if mr else float("nan"),
                    "mae_unread": float(np.mean(mu)) if mu else float("nan"),
                    "unread_share_of_L": float(np.mean(ur)) if ur else float("nan"),
                    "prior_gap": gapnum / max(gapden, 1),
                })
        if fi % 5 == 0 or fi == len(ds.folds) - 1:
            print(f"  [{tag}] {fi+1}/{len(ds.folds)} {time.time()-t0:.0f}s", flush=True)

    out = {"db": ds.name, "n_folds": len(ds.folds), "nreg": nreg, "cells": {}}
    for c in cfgs:
        out["cells"][c] = {}
        for k in corners:
            rows = acc[c][k]
            out["cells"][c][k] = {f: float(np.nanmean([r[f] for r in rows]))
                                  for f in ("M4a", "mae_read", "mae_unread",
                                            "unread_share_of_L", "prior_gap")}
    out["runtime_s"] = round(time.time() - t0, 1)
    (HERE / f"R24G_{tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    print(f"\n[{tag}]  单元格      M4a    mae_read  mae_unread  unread%L  prior_gap")
    for c in cfgs:
        for k in corners:
            d = out["cells"][c][k]
            print(f"  {c[8:]:5s} {k:4s} {d['M4a']:7.4f}  {d['mae_read']:8.5f}  "
                  f"{d['mae_unread']:9.5f}  {d['unread_share_of_L']:6.3f}  {d['prior_gap']:+.5f}")
    # 关键对比：同一格在两个先验下的 mae_read 变化 vs mae_unread 变化
    print(f"\n[{tag}] 先验切换（b2→mean）引起的误差变化：")
    for k in corners:
        a, b = out["cells"]["unified_b2"][k], out["cells"]["unified_mean"][k]
        print(f"  {k:4s} dM4a={b['M4a']-a['M4a']:+.4f}  "
              f"d(mae_read)={b['mae_read']-a['mae_read']:+.5f}  "
              f"d(mae_unread)={b['mae_unread']-a['mae_unread']:+.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""R27 理论侧测量：风险表的可迁移性。

三个量
------
1. κ_r = A_r(1,0) / (A_r(1,1)-A_r(1,0))   —— 单帧噪声与每帧漂移之比（区域级）
   异质分配有收益的前提：κ_r 跨区差异大 **且** 容量约束 s_r≤|R_r| 对部分区生效。
2. 跨折秩稳定性：同一 (s,P) 下，两个折各自估出的风险向量之间的 Spearman ρ。
   若 ρ 低 ⇒ 风险排序是**记录特异**的，训练侧估计无法迁移 ⇒ 异质分配不可部署。
3. 排名保真度：把 (s,P) 网格的**预测总风险**与**实测 M4a** 比 Spearman。
   若低 ⇒ 目标函数（不是估计）错，规则选 s 必然偏。
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

import r26_lib as X
import r24_lib as R
import r25_lib as Q
import r27_tcsa as T


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok])) + 1.0
    rb = np.argsort(np.argsort(b[ok])) + 1.0
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum() / math.sqrt((ra ** 2).sum() * (rb ** 2).sum()))


def main(n_folds=4, alpha=0.25):
    t0 = time.time()
    T.S_ALL = (1, 2, 3, 4, 6, 9, 12)
    out = {}
    for db in ("d1", "ego", "stag"):
        ds, tag = X.load(db)
        keys = sorted(ds.folds)[:n_folds]
        sizes = [len(x) for x in ds.region_pos]
        get = R.get(ds)
        risk_vecs, preds, actuals, kappas = [], [], [], []
        for g in keys:
            ctx = X.fold_ctx(ds, g)
            tot = ctx["tot"]
            banks = R.bank(tot, ds, ks=(1, 2, 3, 4, 6, 9, 12))
            tr = [k for k in sorted(ds.folds) if k != g][:2]
            trrecs = [r for k in tr for r in get(k)]
            Ms = T.build_risk(trrecs, banks, ds.nreg, alpha=alpha)
            A1 = Ms[("cvar", 1)]
            kap = A1[0] / np.maximum(A1[1] - A1[0], 1e-9)
            kappas.append(kap)
            risk_vecs.append(Ms[("cvar", 6)][6])       # (s=6, P=6) 风险向量
            # 排名保真度：B=18 下的等深度族
            sub2, a2, b2 = banks[2]
            prior = ctx["prior_m"]
            recs = get(g)
            k = 0
            for s in (1, 2, 3, 6, 9):
                if 18 % s:
                    continue
                n_cov = max(1, min(ds.nreg, 18 // s))
                Pu = int(math.ceil(ds.nreg / n_cov))
                sub, aa, bb = banks[s]
                ph = X.phases_balanced(ds.nreg, Pu, [int(r) for r in np.argsort(-b2)])
                pol = X.PhasePolicy([list(map(int, sub[r])) for r in range(ds.nreg)], ph)
                o = X.run_seq(recs, pol, X.CarryDec(prior), ds.nreg, aa, bb)
                rk = [T.risk_of(Ms, "cvar", min(s, z), Pu, 1)[r] for r, z in enumerate(sizes)]
                preds.append(float(np.nansum(rk)))
                actuals.append(float(o["M4a"]))
                k += 1
        # 跨折秩稳定性
        rhos = []
        for i in range(len(risk_vecs)):
            for j in range(i + 1, len(risk_vecs)):
                rhos.append(spearman(risk_vecs[i], risk_vecs[j]))
        K = np.array(kappas)
        out[tag] = {
            "n_folds": len(keys),
            "kappa_median": float(np.nanmedian(K)),
            "kappa_iqr_over_median": float((np.nanpercentile(K, 75) - np.nanpercentile(K, 25))
                                           / max(abs(np.nanmedian(K)), 1e-12)),
            "kappa_range": [float(np.nanmin(K)), float(np.nanmax(K))],
            "rho_crossfold_mean": float(np.nanmean(rhos)) if rhos else float("nan"),
            "rho_crossfold_min": float(np.nanmin(rhos)) if rhos else float("nan"),
            "rank_fidelity": spearman(preds, actuals),
            "rank_fidelity_within": float(np.mean([
                spearman(preds[i * k:(i + 1) * k], actuals[i * k:(i + 1) * k])
                for i in range(len(keys))])) if k > 2 else float("nan"),
            "k_per_fold": int(k),
            "n_points": len(preds),
            "pred_vs_actual": [{"pred": p, "M4a": a} for p, a in zip(preds, actuals)],
            "capacity_binding_frac": float(np.mean([1.0 if z < 12 else 0.0 for z in sizes])),
            "sizes": sizes,
        }
        p = out[tag]
        print(f"  {tag}: κ 中位 {p['kappa_median']:.1f} IQR/中位 {p['kappa_iqr_over_median']:.2f} "
              f"| 跨折秩 ρ {p['rho_crossfold_mean']:+.2f} | 保真度 折内 {p['rank_fidelity_within']:+.2f} "
              f"| 容量约束区占比 {p['capacity_binding_frac']:.2f}", flush=True)
    json.dump({"note": "风险表可迁移性诊断；ρ<0.5 ⇒ 排序记录特异，异质分配不可部署",
               "results": out, "runtime_s": round(time.time() - t0, 1)},
              open("R27T_THEORY.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[theory] {round(time.time()-t0,1)}s -> R27T_THEORY.json", flush=True)


if __name__ == "__main__":
    main()

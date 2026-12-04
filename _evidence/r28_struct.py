# -*- coding: utf-8 -*-
"""R28 误差结构诊断：恒等式核验 + 共同模抵消 + 间隙色散。

对每个 (P, 分配方式, 解码器) 配置采样帧，计算：
  ident_resid : max|D - (ŷ-y)| / mean|ŷ-y|   恒等式残差（应为 ~1e-16）
  share_l1    : mean_r |ŷ_r - y_r|            份额误差
  val_l1      : mean_r |e_r|/M                数值误差（未投影）
  G           : 1 - share_l1/val_l1           归一化抵消增益
  rho_bar     : e 的跨区平均相关系数（共同模强度）
  top_eig     : e 协方差第一主成分的方差占比
  lag_l1[L]   : 滞后 L 的区的 mean |D|（间隙色散律的原始量）
  slope       : 逐帧把 |D| 对 lag 回归的斜率（再对帧平均）
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import r26_lib as X
import r24_lib as R
import r28_lib as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--budget", type=int, default=18)
    ap.add_argument("--ps", default="1,2,3,6")
    ap.add_argument("--modes", default="block,rr")
    ap.add_argument("--decs", default="carry,srd")
    ap.add_argument("--stride", type=int, default=5)
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)[: args.folds]
    B = args.budget
    nreg = ds.nreg
    get = R.get(ds)
    Ps = [int(x) for x in args.ps.split(",")]
    out = {"db": tag, "budget": B, "folds": [str(k) for k in keys], "configs": {}}
    acc = {}

    for g in keys:
        ctx = X.fold_ctx(ds, g)
        tot, b2 = ctx["tot"], ctx["b2"]
        banks = R.bank(tot, ds, ks=tuple(range(1, B + 1)))
        order = [int(r) for r in np.argsort(-b2)]
        rank = {r: i for i, r in enumerate(order)}
        recs = get(g)
        for P in Ps:
            for mode in args.modes.split(","):
                for dname in args.decs.split(","):
                    pol, depth = E.make_sched(ds, banks, order, P, B, mode, rank,
                                              seed=11, weight=b2)
                    ph_of = {r: i for i, ph in enumerate(pol.phases) for r in ph}
                    ab = E.ab_of(banks, depth, nreg)
                    dec = E.DECS[dname](ctx["prior_m"])
                    o = E.run(recs, pol, dec, nreg, ab, collect=True, cstride=args.stride)
                    pre = {}
                    for t, y, rh, mask in o["diag"]:
                        M = float(y.sum()); mh = float(rh.sum())
                        if M <= 0 or mh <= 0:
                            continue
                        e = rh - y
                        Es = float(e.sum())
                        sh_t = y / M; sh_h = rh / mh
                        D = (e - sh_t * Es) / (M + Es)
                        dif = sh_h - sh_t
                        den = max(float(np.abs(dif).mean()), 1e-12)
                        pre.setdefault("res", []).append(float(np.abs(D - dif).max()) / den)
                        pre.setdefault("D", []).append(float(np.abs(D).mean()))
                        pre.setdefault("S", []).append(float(np.abs(dif).mean()))
                        pre.setdefault("V", []).append(float((np.abs(e) / M).mean()))
                        pre.setdefault("Em", []).append(e / M)
                        lag = np.array([(t - ph_of[r]) % P if r in ph_of else 0
                                        for r in range(nreg)], float)
                        pre.setdefault("lag", []).append(lag)
                        pre.setdefault("absD", []).append(np.abs(D))
                    if not pre.get("D"):
                        continue
                    Em = np.asarray(pre["Em"])
                    C = np.nan_to_num(np.corrcoef(Em.T)) if Em.shape[0] > 3 else np.eye(nreg)
                    off = C[~np.eye(nreg, dtype=bool)]
                    ev = np.linalg.eigvalsh(np.cov(Em.T) + 1e-12 * np.eye(nreg))
                    L = np.asarray(pre["lag"]); A = np.asarray(pre["absD"])
                    lag_l1 = {}
                    for lv in sorted(set(L.ravel().astype(int))):
                        m = L == lv
                        if m.sum() >= 5:
                            lag_l1[int(lv)] = float(A[m].mean())
                    sl = []
                    for i in range(len(L)):
                        lv = L[i]
                        if len(set(lv)) < 2:
                            continue
                        lc = lv - lv.mean()
                        den2 = float((lc * lc).sum())
                        if den2 > 1e-9:
                            sl.append(float((lc * (A[i] - A[i].mean())).sum() / den2))
                    key = f"P{P}|{mode}|{dname}"
                    a = acc.setdefault(key, {"D": [], "S": [], "V": [], "res": [],
                                             "rho": [], "top": [], "M4a": [], "sensel": [],
                                             "lag": {}, "slope": [], "nfr": 0})
                    a["D"].append(np.mean(pre["D"])); a["S"].append(np.mean(pre["S"]))
                    a["V"].append(np.mean(pre["V"])); a["res"].append(np.max(pre["res"]))
                    a["rho"].append(float(np.nanmean(off)))
                    a["top"].append(float(ev[-1] / max(ev.sum(), 1e-12)))
                    a["M4a"].append(o["M4a"]); a["sensel"].append(o["sensel"])
                    a["slope"].append(float(np.mean(sl)) if sl else float("nan"))
                    for lv, v in lag_l1.items():
                        a["lag"].setdefault(lv, []).append(v)
                    a["nfr"] += len(pre["D"])

    for key, a in acc.items():
        D = float(np.mean(a["D"])); V = float(np.mean(a["V"]))
        out["configs"][key] = {
            "M4a": float(np.mean(a["M4a"])), "sensel": float(np.mean(a["sensel"])),
            "share_l1": float(np.mean(a["S"])), "val_l1": V,
            "G": float(1.0 - D / max(V, 1e-12)),
            "ident_resid": float(np.max(a["res"])),
            "rho_bar": float(np.mean(a["rho"])), "top_eig": float(np.mean(a["top"])),
            "lag_l1": {k: float(np.mean(v)) for k, v in sorted(a["lag"].items())},
            "lag_slope": float(np.nanmean(a["slope"])) if a["slope"] else float("nan"),
            "n_diag_frames": int(a["nfr"]),
        }
    out["runtime_s"] = round(time.time() - t0, 1)
    fn = f"R28S_STRUCT_{tag}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k, v in out["configs"].items():
        print(f"  {k:16s} M4a={v['M4a']:.4f} sens={v['sensel']:.1f} G={v['G']:.3f} "
              f"rho={v['rho_bar']:+.2f} top={v['top_eig']:.2f} slope={v['lag_slope']:+.4f} "
              f"res={v['ident_resid']:.1e}", flush=True)
    print(f"[{tag}] {out['runtime_s']}s -> {fn}", flush=True)


if __name__ == "__main__":
    main()

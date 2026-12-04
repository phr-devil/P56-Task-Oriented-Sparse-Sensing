# -*- coding: utf-8 -*-
"""R29-B：VoI（功能信息价值）分配器 与 R28 ECTS-J / 基线 的同预算对照。

用法示例
    python r29_voi.py --db d1 --budget 18 --order ols_cv --dec kf --folds 3
输出：`R29V_{TAG}_{order}_{dec}_b{B}.json`（逐折 + 汇总 + 配对统计）
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import r26_lib as X
import r24_lib as R
import r29_lib as V

HERE = Path(__file__).resolve().parent


def load_base():
    p = HERE / "R28_BASE_PERFOLD.json"
    if not p.exists():
        return None
    return json.load(open(p, encoding="utf-8"))


def paired(vals, base):
    """vals/base: {fold: value} → 相对改善、胜场、t 统计。"""
    ks = [k for k in vals if k in base]
    if not ks:
        return {}
    a = np.array([vals[k] for k in ks], float)
    b = np.array([base[k] for k in ks], float)
    d = a - b
    rel = float(d.mean() / b.mean())
    win = int((d < 0).sum())
    t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if len(d) > 1 and d.std(ddof=1) > 0 else float("nan")
    return {"n": len(ks), "mean": float(a.mean()), "base_mean": float(b.mean()),
            "rel": rel, "win": f"{win}/{len(ks)}", "t": round(t, 2),
            "median_rel": float(np.median(d / b))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--budget", type=int, default=18)
    ap.add_argument("--order", default="ols_cv")
    ap.add_argument("--dec", default="kf")
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--kmax", type=int, default=18)
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)
    if args.folds:
        keys = keys[: args.folds]
    get = R.get(ds)
    B = args.budget
    kmax = min(args.kmax, B if B > 0 else args.kmax)
    kmax = max(kmax, 1)

    perfold, prep_s = {}, 0.0
    for g in keys:
        t1 = time.time()
        pr = V.prep_fold(ds, g, kmax=kmax, order_kind=args.order)
        prep_s += time.time() - t1
        voi = V.VOI(mu0=pr["prior_m"], C=pr["C"], q=pr["q"], V=pr["V"],
                    A=pr["A"], B=pr["B"], banks=pr["banks"], order=pr["order"],
                    sizes=pr["sizes"], budget=B, kappa=args.kappa, eta=args.eta,
                    dec=args.dec, prior_m=pr["prior_m"],
                    S2=pr["S2"], VM=pr["VM"], ybar=pr["ybar"])
        o = V.run_voi(get(g), voi, ds.nreg, collect=args.collect)
        o.pop("per_region", None)
        if args.collect:
            o.pop("diag", None)
        perfold[str(g)] = o
        print(f"[{tag}] fold {g} M4a={o['M4a']:.4f} sensel={o['sensel']:.2f} "
              f"({time.time()-t1:.1f}s)", flush=True)

    vals = {k: v["M4a"] for k, v in perfold.items()}
    base_all = load_base()
    summ = {"db": tag, "budget": B, "order": args.order, "dec": args.dec,
            "kappa": args.kappa, "kmax": kmax}
    if base_all and tag in base_all:
        b = base_all[tag]
        bm = {str(k): min(v1, v2) for k, v1, v2 in
              zip(b["folds"], b["half2_mean"], b["half2_ucb"])}
        summ["vs_base"] = paired(vals, bm)
        perfold = {k: dict(v, base=bm.get(k)) for k, v in perfold.items()}
    sens = [v["sensel"] for v in perfold.values()]
    summ["sensel"] = float(np.mean(sens))
    summ["perfold"] = perfold
    summ["prep_s"] = round(prep_s, 1)
    summ["wall_s"] = round(time.time() - t0, 1)

    name = f"R29V_{tag}_{args.order}_{args.dec}_b{B}{args.tag}.json"
    (HERE / name).write_text(json.dumps(summ, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "perfold"},
                     ensure_ascii=False, indent=1))
    print("saved", name)


if __name__ == "__main__":
    main()

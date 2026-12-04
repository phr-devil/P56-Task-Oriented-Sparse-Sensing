"""R24C2：把三个原型的 β 调到与基线同等（β*），修正 R24C 的不公平比较。

R24C 的偏差：基线 `ucb` 用 β*（D1 0.5 / EGO 1.0 / STAG 1.0），而 `aie`/`acap`/`kucb`
固定在 β=0.5。在 β*=1.0 的两库上，原型实际上是在**未调优**状态下被比较的。
本脚本让原型也用 β*，并同时给出 ucb@0.5 作参照，做**同 β 配对**比较。

只跑 5 个策略，不做新原型，不改任何数据或协议。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import r24_lib as R
from r24_alg import AIE, KalmanUCB, run_full

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = {"d1": (R.ds_d1, "D1"), "ego": (R.ds_ego, "EGO"),
               "stag": (R.ds_stag, "STAG")}[args.db]
    ds, tag = ds(), tag
    getrec, nreg = R.get(ds), ds.nreg
    bstar = float(json.loads((HERE / f"R24A_{tag}.json").read_text(encoding="utf-8"))
                  ["beta_star_in_grid"])
    names = ["ucb_bs", "ucb_h", "aie_bs", "acap_bs", "kucb_bs"]
    per = {k: [] for k in names}

    for fi, g in enumerate(sorted(ds.folds)):
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        _h, sd = R.region_sd(tot)
        banks = R.bank(tot, ds, ks=(1, 2, 3))
        _sub2, _a2, b2 = banks[2]
        prior = b2.copy()
        recs = getrec(g)
        plans = {
            "ucb_bs": R.Dyn(banks, nreg, 9, sd, prior, mode="ucb", beta=bstar),
            "ucb_h": R.Dyn(banks, nreg, 9, sd, prior, mode="ucb", beta=0.5),
            "aie_bs": AIE(banks, nreg, 9, sd, prior, beta=bstar),
            "acap_bs": R.Dyn(banks, nreg, 9, sd, prior, mode="ucb", beta=bstar, age_cap=True),
            "kucb_bs": KalmanUCB(banks, nreg, 9, sd, prior, beta=bstar),
        }
        for k, pl in plans.items():
            per[k].append(float(run_full(recs, pl, nreg, tag=f"{tag}:{k}")["M4a"]))
        if fi % 5 == 0 or fi == len(ds.folds) - 1:
            print(f"  [{tag}] {fi+1}/{len(ds.folds)} " +
                  " ".join(f"{k}={per[k][-1]:.4f}" for k in names) +
                  f" {time.time()-t0:.0f}s", flush=True)

    base = np.asarray(per["ucb_bs"], float)
    out = {"db": ds.name, "n_folds": len(base), "beta_star": bstar,
           "beta_0.5_reference": "ucb_h", "M4a": {k: float(np.nanmean(per[k])) for k in names},
           "vs_ucb_at_same_beta": {}}
    for k in names:
        if k == "ucb_bs":
            continue
        d = np.asarray(per[k], float) - base
        t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if d.std() > 0 else float("nan")
        out["vs_ucb_at_same_beta"][k] = {"delta": float(d.mean()), "t": t,
                                         "win": int((d < 0).sum()), "n": int(len(d))}
    out["per_fold"] = {k: [float(x) for x in per[k]] for k in names}
    out["runtime_s"] = round(time.time() - t0, 1)
    (HERE / f"R24C2_{tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    print(f"\n[{tag}] β*={bstar}  同 β 配对（负=优于基线）")
    for k in names:
        print(f"  {k:8s} M4a={out['M4a'][k]:.4f}" +
              ("" if k == "ucb_bs" else
               f"  Δ={out['vs_ucb_at_same_beta'][k]['delta']:+.4f} "
               f"t={out['vs_ucb_at_same_beta'][k]['t']:+.2f} "
               f"win={out['vs_ucb_at_same_beta'][k]['win']}/{len(base)}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

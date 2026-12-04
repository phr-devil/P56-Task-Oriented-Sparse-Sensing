"""R24F：2×2 的**先验约定混淆**检验。

问题：R23/R24A 的四个角并非只差"有无证据 / 有无探索"——
  `Static`（两格无探索）的未读区解码先验取 `fit_affine` 的 b，未读区没有斜率项 ⇒ b_r = 无条件均值；
  `Dyn`（两格有探索）的未读区解码先验取 `b2`（2 节点回归的截距）⇒ b_r 明显更低。
两者是**不同的先验向量**，而先验直接决定未读区误差（M4a 里有一半的区是未读的）。

本脚本把"解码先验"统一，重跑 2×2：
  `unified_mean`：四格全部用无条件均值先验；
  `unified_b2`  ：四格全部用 b2 截距先验。
策略先验（UCB 的 index 基座）始终为 b2，与 R22/R23 一致，不受影响。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import r24_lib as R

HERE = Path(__file__).resolve().parent


class StaticD(R.Plan):
    def __init__(self, sub, a, b, prior, nreg):
        self.sub, self.a, self.b, self.prior, self.nreg = sub, a, b, prior, nreg

    def init(self, W):
        return {"Rh": np.repeat(self.prior[:, None], W, axis=1)}

    def select(self, st, t):
        return [(r, self.sub[r]) for r in self.sub if len(self.sub[r])]

    def update(self, st, t, nodes, obs):
        pos = 0
        for r, arr in nodes:
            k = len(arr)
            s = obs[pos:pos + k].sum(); pos += k
            st["Rh"][r, t] = max(self.a[r] * s + self.b[r], 0.0)

    def decode(self, st, t):
        return st["Rh"][:, t]


class DynD(R.Dyn):
    """解码先验与策略先验分离。"""

    def __init__(self, banks, nreg, m, sd, prior_policy, prior_decode, mode="ucb", beta=0.5, rng=None):
        super().__init__(banks, nreg, m, sd, prior_policy, mode=mode, beta=beta, rng=rng)
        self.pd = np.asarray(prior_decode, float)

    def init(self, W):
        st = super().init(W)
        st["Rh"] = np.repeat(self.pd[:, None], W, axis=1)
        st["mu"] = self.pd.copy()
        return st

    def update(self, st, t, nodes, obs):
        super().update(st, t, nodes, obs)
        return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    args = ap.parse_args()
    t0 = time.time()
    if args.db == "d1":
        ds, tag = R.ds_d1(), "D1"
    elif args.db == "ego":
        ds, tag = R.ds_ego(), "EGO"
    else:
        ds, tag = R.ds_stag(), "STAG"
    getrec = R.get(ds)
    nreg = ds.nreg
    corners = ["sbs", "sb", "rnd", "ucb"]
    res = {"unified_mean": {k: [] for k in corners}, "unified_b2": {k: [] for k in corners}}

    for fi, g in enumerate(sorted(ds.folds)):
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        _h, sd = R.region_sd(tot)
        banks = R.bank(tot, ds, ks=(1, 2, 3))
        sub2, a2, b2 = banks[2]
        prior_pol = b2.copy()
        prior_mean = tot["Sy"] / max(tot["N"], 1.0)      # 无条件均值（未读区无斜率信息时的最优常数）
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
                res[cfg][k].append(float(R.run(recs, pl, tag=f"{tag}:{cfg}:{k}")["M4a"]))
        if fi % 5 == 0 or fi == len(ds.folds) - 1:
            print(f"  [{tag}] {fi+1}/{len(ds.folds)} " +
                  " ".join(f"{c}:{k}={res[c][k][-1]:.4f}" for c in res for k in ("ucb",)) +
                  f" {time.time()-t0:.0f}s", flush=True)

    out = {"db": ds.name, "n_folds": len(res["unified_mean"]["sbs"]), "nreg": nreg,
           "budget": R.K, "configs": {}}
    for cfg in res:
        M = {k: np.asarray(res[cfg][k], float) for k in corners}
        d = (M["ucb"] - M["sb"]) - (M["rnd"] - M["sbs"])
        t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if d.std() > 0 else float("nan")
        out["configs"][cfg] = {
            "M4a": {k: float(np.nanmean(M[k])) for k in corners},
            "effect_evidence_at_exp0": float(np.nanmean(M["sb"] - M["sbs"])),
            "effect_evidence_at_exp1": float(np.nanmean(M["ucb"] - M["rnd"])),
            "effect_exploration_at_evi0": float(np.nanmean(M["rnd"] - M["sbs"])),
            "effect_exploration_at_evi1": float(np.nanmean(M["ucb"] - M["sb"])),
            "interaction": float(d.mean()), "interaction_t": t,
            "win": int((d < 0).sum()),
        }
        out["per_fold_" + cfg] = {k: [float(x) for x in res[cfg][k]] for k in corners}
    out["runtime_s"] = round(time.time() - t0, 1)
    (HERE / f"R24F_{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float),
                                           encoding="utf-8")
    for cfg in res:
        c = out["configs"][cfg]
        print(f"[{tag}] {cfg:13s} " + " ".join(f"{k}={c['M4a'][k]:.4f}" for k in corners) +
              f"  I={c['interaction']:+.4f} t={c['interaction_t']:+.2f} win={c['win']}/{out['n_folds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

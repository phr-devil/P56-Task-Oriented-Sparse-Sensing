"""R24E：把"未读区先验"和"静态集合选择"对准**尾部指标**（而非均值）。

动因（来自 R24 的机制结果）：
  M4a 是逐区 CVaR90 的等权均值 —— 只由该区**最差 10% 帧**决定。
  但 R22–R24 的未读区先验用的是**无条件均值** b_r，在尾部帧上系统性偏低，
  于是"未读"这一半预算的误差贡献被结构性地放大（D1 上 G=0.125 而 ε=0.043）。
  两个对准尾部的修正是可部署的（只用训练侧统计量）：

  `qprior`    未读区先验 = 训练侧**份额 q90**（按训练集平均总质量换算回质量单位）。
  `tailset`   静态集合不再按均值质量 b_r 排序，而按"该区在自身尾部帧上的平均份额"排序。

交叉 4 组 + 两个参照。全部超参来自训练侧；不使用测试受试者。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import r24_lib as R

HERE = Path(__file__).resolve().parent


def share_tail_stats(ds):
    """逐分组（= 折单位）逐区：份额 q90、尾部平均份额、平均总质量。仅用该组自己的帧。"""
    out = {}
    getrec = R.get(ds)
    for g, idxs in ds.folds.items():
        q90 = np.zeros(ds.nreg); tailm = np.zeros(ds.nreg); Mt_sum = 0.0; N = 0
        for _j, Rt0, _X in getrec(g):
            Rt = np.asarray(Rt0, dtype=np.float64)
            Mt = Rt.sum(axis=0); ok = Mt > 0
            if ok.sum() < 20:
                continue
            s = np.zeros_like(Rt); s[:, ok] = Rt[:, ok] / Mt[ok]
            Mt_sum += float(Mt[ok].sum()); N += int(ok.sum())
            for r in range(ds.nreg):
                sr = s[r]
                if np.nanmax(sr) <= 0:
                    continue
                q90[r] += float(np.quantile(sr, 0.90))
                T = sr >= np.quantile(sr, 0.90)
                tailm[r] += float(sr[T].mean())
        cnt = max(len(idxs), 1)
        out[g] = {"q90": q90 / cnt, "tailm": tailm / cnt, "Mbar": Mt_sum / max(N, 1)}
    return out


class StaticP(R.Plan):
    """静态集合 + 可替换的未读区先验。"""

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


class DynP(R.Dyn):
    """UCB + 可替换的未读区先验。"""

    def __init__(self, banks, nreg, m, sd, prior, beta=0.5):
        super().__init__(banks, nreg, m, sd, prior, mode="ucb", beta=beta)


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
    A = json.loads((HERE / f"R24A_{tag}.json").read_text(encoding="utf-8"))
    bstar = float(A["beta_star_in_grid"])
    TS = share_tail_stats(ds)
    print(f"[{tag}] tail stats ready {time.time()-t0:.0f}s", flush=True)

    names = ["static_b", "static_tailset", "static_qprior", "static_tail_qprior",
             "ucb_base", "ucb_qprior"]
    per = {k: [] for k in names}

    for fi, g in enumerate(sorted(ds.folds)):
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        _h, sd = R.region_sd(tot)
        banks = R.bank(tot, ds, ks=(1, 2, 3))
        sub2, _a2, b2 = banks[2]
        prior0 = b2.copy()
        recs = getrec(g)
        # 训练侧尾部统计（剔除本折）
        tr = [x for x in TS if x != g]
        q90 = np.mean([TS[x]["q90"] for x in tr], axis=0)
        tailm = np.mean([TS[x]["tailm"] for x in tr], axis=0)
        Mbar = float(np.mean([TS[x]["Mbar"] for x in tr]))
        prior_q = np.maximum(q90 * Mbar, 0.0)

        sel_b = np.argsort(-prior0)[:9]
        sel_tail = np.argsort(-tailm)[:9]
        for nm, sel, pr in (("static_b", sel_b, prior0), ("static_tailset", sel_tail, prior0),
                            ("static_qprior", sel_b, prior_q), ("static_tail_qprior", sel_tail, prior_q)):
            sub = {int(r): sub2[int(r)] for r in sel}
            a_, b_ = R.fit_affine(tot, sub, ds.locmap, nreg)
            per[nm].append(float(R.run(recs, StaticP(sub, a_, b_, pr, nreg), tag=nm)["M4a"]))
        per["ucb_base"].append(float(R.run(
            recs, R.Dyn(banks, nreg, 9, sd, prior0, mode="ucb", beta=bstar), tag="ub")["M4a"]))
        per["ucb_qprior"].append(float(R.run(
            recs, DynP(banks, nreg, 9, np.maximum(sd, 1e-6), prior_q, beta=bstar), tag="ubq")["M4a"]))
        if fi % 5 == 0 or fi == len(ds.folds) - 1:
            print(f"  [{tag}] {fi+1}/{len(ds.folds)} " +
                  " ".join(f"{k}={per[k][-1]:.4f}" for k in names) + f" {time.time()-t0:.0f}s",
                  flush=True)

    out = {"db": ds.name, "n_folds": len(per["static_b"]), "nreg": nreg,
           "beta_used_for_ucb": bstar, "budget": R.K,
           "M4a": {k: float(np.nanmean(per[k])) for k in names},
           "se": {k: float(np.nanstd(per[k], ddof=1) / np.sqrt(len(per[k]))) for k in names},
           "vs_static_b": {}, "vs_ucb_base": {}}
    base = np.asarray(per["static_b"], float)
    ucb = np.asarray(per["ucb_base"], float)
    for k in names:
        if k == "static_b":
            continue
        d = np.asarray(per[k], float) - base
        out["vs_static_b"][k] = {
            "delta": float(d.mean()),
            "t": float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if d.std() > 0 else float("nan"),
            "win": int((d < 0).sum())}
        du = np.asarray(per[k], float) - ucb
        out["vs_ucb_base"][k] = {
            "delta": float(du.mean()),
            "t": float(du.mean() / (du.std(ddof=1) / np.sqrt(len(du)))) if du.std() > 0 else float("nan"),
            "win": int((du < 0).sum())}
    out["per_fold"] = {k: [float(x) for x in per[k]] for k in names}
    out["runtime_s"] = round(time.time() - t0, 1)
    (HERE / f"R24E_{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float),
                                           encoding="utf-8")
    print(f"[{tag}] " + " ".join(f"{k}={out['M4a'][k]:.4f}" for k in names))
    for k in names:
        if k in out["vs_ucb_base"]:
            v = out["vs_ucb_base"][k]
            print(f"  vs ucb_base {k:20s} d={v['delta']:+.4f} t={v['t']:+.2f} win={v['win']}/{len(base)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

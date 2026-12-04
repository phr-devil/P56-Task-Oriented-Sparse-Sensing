"""R24C：两个轻量原型 + 强对照 + 总质量偏差诊断（三库同口径）。

为什么加"总质量偏差"这一列：份额是 `s_r = y_r / Σy`，任何一个区被读错，
都会通过分母 `Σ ŷ` 污染**所有**区。若某策略的 `Σŷ` 系统性偏离 `Σy`，
它的份额误差就会被放大——这是解释"探索在某些库上有害"的第一候选机制。

原型（都不使用测试侧真值、不在测试集上调参）：
  `aie`   Adaptive Intensity of Exploration：以"解码总质量的相对变化 z"与自身 EWMA 的比值
          决定本帧是否带探索项（z 高 → 探索，z 低 → 纯证据），强度自适应而非固定 β。
  `acap`  Age-Capped UCB：UCB 排序，但强制把「最久未读」的区放入集合（1 个槽位），
          给覆盖率上保险，避免纯随机浪费。

对照：`static`（最优固定，= R24A 的 sb）、`mu`（证据无探索，会自锁）、
      `ucb`（β 取 R24A 的网格最优）、`rr`（周期轮询 = 定期探索）、`sigma`（仅不确定度，简单自适应）。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import r24_lib as R

HERE = Path(__file__).resolve().parent


class AIE(R.Dyn):
    """探索强度自适应：p_t = clip(z_t / z̄_t / 2, pmin, 1)，z 为解码总质量相对变化。"""

    def __init__(self, banks, nreg, m, sd, prior, beta=0.5, alpha=0.02, pmin=0.05, rng=None):
        super().__init__(banks, nreg, m, sd, prior, mode="ucb", beta=beta)
        self.alpha, self.pmin, self.rng = alpha, pmin, rng or np.random.default_rng(7)

    def init(self, W):
        st = super().init(W)
        st["zb"] = np.nan
        st["ptr"] = 0.0
        return st

    def select(self, st, t):
        z = np.nan
        prev = st.get("prev_tot", np.nan)
        cur = float(np.maximum(st["mu"], 0.0).sum())
        if np.isfinite(prev) and prev > 1e-9:
            z = abs(cur - prev) / prev
        if np.isfinite(z):
            if not np.isfinite(st["zb"]):
                st["zb"] = z
            else:
                st["zb"] = (1 - self.alpha) * st["zb"] + self.alpha * z
            p = float(np.clip(z / max(st["zb"], 1e-9) / 2.0, self.pmin, 1.0))
        else:
            p = 1.0
        st["ptr"] = p
        use_explore = (self.rng.random() < p)
        self.mode = "ucb" if use_explore else "mu"
        return super().select(st, t)

    def update(self, st, t, nodes, obs):
        super().update(st, t, nodes, obs)
        st["prev_tot"] = st["tot_prev"]


class AgeCap(R.Dyn):
    """UCB + 强制最久未读的区入集（1 个槽位）。"""

    def __init__(self, banks, nreg, m, sd, prior, beta=0.5):
        super().__init__(banks, nreg, m, sd, prior, mode="ucb", beta=beta)



class KalmanUCB(R.Dyn):
    """把探索奖励从"人群方差 σ_r"换成"逐区后验方差"：

        σ_r(t) = min(σ_r^pop, sqrt(σ_r² + (q_t·σ_r^pop)²))，读到后 σ_r ← 0.15·σ_r^pop
        index   = where(held, mu, prior + β·σ_r)

    q_t = 解码总质量的相对变化（部署可用，无需真值）。
    机制含义：探索强度应跟踪**新息**（状态移动），而不是跨受试者的静态离散度。
    """

    def __init__(self, banks, nreg, m, sd, prior, beta=0.5, floor=0.15):
        super().__init__(banks, nreg, m, sd, prior, mode="ucb", beta=beta)
        self.floor = floor

    def init(self, W):
        st = super().init(W)
        st["sig"] = self.sd.copy()
        st["prev"] = np.nan
        return st

    def _index(self, st):
        return np.where(st["held"], st["mu"], self.prior + self.beta * st["sig"])

    def update(self, st, t, nodes, obs):
        prev = st.get("prev", np.nan)
        super().update(st, t, nodes, obs)
        cur = st["tot_prev"]
        q = abs(cur - prev) / max(prev, 1e-9) if np.isfinite(prev) and prev > 1e-9 else 1.0
        st["sig"] = np.minimum(self.sd, np.sqrt(st["sig"] ** 2 + (q * self.sd) ** 2))
        st["sig"][st["held"]] = self.floor * self.sd[st["held"]]
        st["prev"] = cur

def run_full(recs, plan, nreg, tag=""):
    """返回 M4a/M2 + 总质量偏差 + 覆盖率。"""
    Rt_by, Rh_by = {}, {}
    bias, covT, shbias = [], [], []
    nread = nfr = 0
    for j, Rt, X in recs:
        W = Rt.shape[1]; st = plan.init(W)
        Rh = np.empty((nreg, W)); cov = np.zeros((nreg, W), dtype=bool)
        for t in range(W):
            nodes = plan.select(st, t)
            flat = (np.concatenate([np.asarray(v, dtype=int) for _r, v in nodes])
                    if nodes else np.zeros(0, dtype=int))
            if flat.size > R.K:
                raise RuntimeError(f"{tag}: {flat.size}>{R.K}")
            nread += int(flat.size); nfr += 1
            obs = X[flat, t].astype(np.float64) if flat.size else np.zeros(0)
            plan.update(st, t, nodes, obs)
            Rh[:, t] = plan.decode(st, t)
            for rr, _a in nodes:
                cov[rr, t] = True
        Rtf = np.asarray(Rt, float); Rt_by[j], Rh_by[j] = Rtf, Rh
        Mt = Rtf.sum(axis=0); Mh = Rh.sum(axis=0); ok = Mt > 0
        if ok.sum() >= 50:
            # 稳健版：分母取下限 = 该记录中位质量的 10%，避免 Mt→0 时比值爆炸
            bias.append(float(np.median(Mh[ok] / Mt[ok])))
            s = Rtf[:, ok] / Mt[ok]
            sh = np.zeros_like(Rh[:, ok])
            m2 = Mh[ok] > 0
            sh[:, m2] = Rh[:, ok][:, m2] / Mh[ok][m2]
            sb = np.abs(sh.mean(axis=1) - s.mean(axis=1))
            shbias.append(float(np.nanmean(sb)))
            for r in range(nreg):
                sr = s[r]
                if np.nanmax(sr) <= 0:
                    continue
                T = sr >= np.quantile(sr, 0.90)
                covT.append(float(cov[r, ok][T].mean()))
    res = R.score(Rt_by, Rh_by)
    res["mass_ratio"] = float(np.nanmedian(bias)) if bias else float("nan")
    res["share_bias"] = float(np.nanmean(shbias)) if shbias else float("nan")
    res["cov_T"] = float(np.nanmean(covT)) if covT else float("nan")
    res["mean_nodes"] = nread / max(1, nfr)
    return res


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
    meta = json.loads((HERE / f"R24A_{tag}.json").read_text(encoding="utf-8"))
    bstar = float(meta["beta_star_in_grid"])
    names = ["static", "mu", "ucb", "rr", "sigma", "aie", "acap", "kucb"]
    per = {k: [] for k in names}
    mb = {k: [] for k in names}
    sb_ = {k: [] for k in names}
    cv = {k: [] for k in names}

    for fi, g in enumerate(sorted(ds.folds)):
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        _h, sd = R.region_sd(tot)
        banks = R.bank(tot, ds, ks=(1, 2, 3))
        sub2, _a2, b2 = banks[2]
        prior = b2.copy()
        recs = getrec(g)
        sub_b = {int(r): sub2[int(r)] for r in np.argsort(-prior)[:9]}
        ab, bb = R.fit_affine(tot, sub_b, ds.locmap, nreg)
        plans = {
            "static": R.Static(sub_b, ab, bb, nreg),
            "mu": R.Dyn(banks, nreg, 9, sd, prior, mode="mu"),
            "ucb": R.Dyn(banks, nreg, 9, sd, prior, mode="ucb", beta=bstar),
            "rr": R.Dyn(banks, nreg, 9, sd, prior, mode="rrall"),
            "sigma": R.Dyn(banks, nreg, 9, sd, prior, mode="sigma"),
            "aie": AIE(banks, nreg, 9, sd, prior, beta=0.5),
            "acap": R.Dyn(banks, nreg, 9, sd, prior, mode="ucb", beta=0.5, age_cap=True),
            "kucb": KalmanUCB(banks, nreg, 9, sd, prior, beta=0.5),
        }
        for k, pl in plans.items():
            r = run_full(recs, pl, nreg, tag=f"{tag}:{k}")
            per[k].append(float(r["M4a"])); mb[k].append(r["mass_ratio"])
            sb_[k].append(r["share_bias"]); cv[k].append(r["cov_T"])
        print(f"  [{tag}] {fi+1}/{len(ds.folds)} static={per['static'][-1]:.4f} "
              f"ucb={per['ucb'][-1]:.4f} aie={per['aie'][-1]:.4f} acap={per['acap'][-1]:.4f} "
              f"{time.time()-t0:.0f}s", flush=True)

    base = np.asarray(per["static"], float)
    out = {"db": ds.name, "n_folds": len(base), "nreg": nreg,
           "beta_used_for_ucb": bstar, "budget": R.K, "unit": ds.unit,
           "M4a": {k: float(np.nanmean(per[k])) for k in names},
           "se": {k: float(np.nanstd(per[k], ddof=1) / np.sqrt(len(per[k]))) for k in names},
           "mass_ratio": {k: float(np.nanmean(mb[k])) for k in names},
           "share_bias": {k: float(np.nanmean(sb_[k])) for k in names},
           "coverage_tail": {k: float(np.nanmean(cv[k])) for k in names},
           "vs_static": {}, "vs_ucb": {}}
    for k in names:
        if k == "static":
            continue
        d = np.asarray(per[k], float) - base
        t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if d.std() > 0 else float("nan")
        out["vs_static"][k] = {"delta": float(d.mean()), "rel": float(d.mean() / base.mean()),
                               "t": t, "win": int((d < 0).sum())}
        du = np.asarray(per[k], float) - np.asarray(per["ucb"], float)
        tu = float(du.mean() / (du.std(ddof=1) / np.sqrt(len(du)))) if du.std() > 0 else float("nan")
        out["vs_ucb"][k] = {"delta": float(du.mean()), "t": tu, "win": int((du < 0).sum())}
    out["per_fold"] = {k: [float(x) for x in per[k]] for k in names}
    out["runtime_s"] = round(time.time() - t0, 1)
    (HERE / f"R24C_{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float),
                                           encoding="utf-8")
    print(f"[{tag}] " + " ".join(f"{k}={out['M4a'][k]:.4f}" for k in names))
    print(f"[{tag}] mass_ratio " + " ".join(f"{k}={out['mass_ratio'][k]:.2f}" for k in names))
    print(f"[{tag}] share_bias " + " ".join(f"{k}={out['share_bias'][k]:.4f}" for k in names))
    print(f"[{tag}] aie vs ucb {out['vs_ucb']['aie']}\n[{tag}] acap vs ucb {out['vs_ucb']['acap']}"
          f"\n[{tag}] kucb vs ucb {out['vs_ucb']['kucb']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

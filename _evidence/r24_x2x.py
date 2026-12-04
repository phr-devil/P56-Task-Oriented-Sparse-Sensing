"""R24A：三库的 2×2（证据 × 探索）+ β 扫描 + 覆盖率/年龄/缺失分解。

用法：`python r24_x2x.py --db d1|ego|stag [--folds N]`
输出：`R24A_{D1,EGO,STAG}.json`
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import r24_lib as R

HERE = Path(__file__).resolve().parent
BETAS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]


def age_from_cov(cov):
    """cov (R,W) bool → age (R,W)：距上次读到的帧数（从未读到 = t+1）。"""
    Rn, W = cov.shape
    out = np.empty((Rn, W), dtype=np.float32)
    tt = np.arange(W)
    for r in range(Rn):
        last = np.maximum.accumulate(np.where(cov[r], tt, -1))
        out[r] = tt - last
    return out


def decompose(cov, Rt, Rh):
    """把误差拆成"尾部覆盖率 × 条件误差"两块。尾部按**真实状态**定义，与预测无关。"""
    Rn, W = Rt.shape
    tot = Rt.sum(axis=0)
    ok = tot > 0
    if ok.sum() < 50:
        return None
    s = np.zeros_like(Rt)
    s[:, ok] = Rt[:, ok] / tot[ok]
    Mh = Rh.sum(axis=0)
    sh = np.zeros_like(Rh)
    m = Mh > 0
    sh[:, m] = Rh[:, m] / Mh[m]
    l = np.abs(sh - s)
    age = age_from_cov(cov)
    ds_ = np.abs(np.diff(s, axis=1, prepend=s[:, :1]))

    acc = {k: [] for k in ("cov_T", "cov_D", "cov_all", "err_T_read", "err_T_unread",
                           "waste", "age_at_T", "age_mean", "err_T")}
    for r in range(Rn):
        sr = s[r]
        if np.nanmax(sr) <= 0:
            continue
        cT = cov[r]
        T = sr >= np.quantile(sr, 0.90)
        D = ds_[r] >= np.quantile(ds_[r], 0.90)
        acc["cov_T"].append(float(cT[T].mean()))
        acc["cov_D"].append(float(cT[D].mean()))
        acc["cov_all"].append(float(cT.mean()))
        rd, un = T & cT, T & ~cT
        acc["err_T_read"].append(float(l[r][rd].mean()) if rd.any() else np.nan)
        acc["err_T_unread"].append(float(l[r][un].mean()) if un.any() else np.nan)
        acc["err_T"].append(float(l[r][T].mean()))
        z = sr <= 0
        acc["waste"].append(float(cT[z].mean()) if z.any() else 0.0)
        acc["age_at_T"].append(float(age[r][T].mean()))
        acc["age_mean"].append(float(age[r].mean()))

    def mn(v):
        a = np.asarray(v, dtype=float)
        return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")

    return {k: mn(v) for k, v in acc.items()}


def run_diag(recs, plan, nreg, budget=R.K, tag=""):
    """严格顺序因果 + 硬读预算，同时保留 (cov, Rt, Rh) 与逐记录分解。"""
    Rt_by, Rh_by, parts = {}, {}, []
    maxread = nread = nfr = 0
    for j, Rt, X in recs:
        W = Rt.shape[1]
        st = plan.init(W)
        Rh = np.empty((nreg, W), dtype=np.float64)
        cov = np.zeros((nreg, W), dtype=bool)
        for t in range(W):
            nodes = plan.select(st, t)
            flat = (np.concatenate([np.asarray(v, dtype=int) for _r, v in nodes])
                    if nodes else np.zeros(0, dtype=int))
            if flat.size > budget:
                raise RuntimeError(f"{tag}: frame {t} 读到 {flat.size} > 预算 {budget}")
            maxread = max(maxread, int(flat.size)); nread += int(flat.size)
            obs = X[flat, t].astype(np.float64) if flat.size else np.zeros(0)
            plan.update(st, t, nodes, obs)
            Rh[:, t] = plan.decode(st, t)
            for rr, _a in nodes:
                cov[rr, t] = True
        Rtf = np.asarray(Rt, dtype=np.float64)
        Rt_by[j], Rh_by[j] = Rtf, Rh
        nfr += W
        d = decompose(cov, Rtf, Rh)
        if d:
            parts.append(d)
    res = R.score(Rt_by, Rh_by)
    res["max_nodes_per_frame"] = maxread
    res["mean_nodes_per_frame"] = nread / max(1, nfr)
    if parts:
        res["decomp"] = {k: float(np.nanmean([p[k] for p in parts])) for k in parts[0]}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--folds", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()

    if args.db == "d1":
        ds, tag = R.ds_d1(), "D1"
    elif args.db == "ego":
        ds, tag = R.ds_ego(), "EGO"
    else:
        ds, tag = R.ds_stag(), "STAG"
    getrec = R.get(ds)
    fold_keys = sorted(ds.folds)
    if args.folds:
        fold_keys = fold_keys[: args.folds]
    nreg = ds.nreg
    print(f"[{tag}] nreg={nreg} nch={ds.nch} folds={len(fold_keys)} prep={time.time()-t0:.0f}s",
          flush=True)

    corners = ["sbs", "sb", "rnd", "ucb"]          # (0,0) (1,0) (0,1) (1,1)
    per = {k: [] for k in corners}
    per.update({f"beta{b:g}": [] for b in BETAS})
    dec = {k: [] for k in corners}
    fstat = []

    for fi, g in enumerate(fold_keys):
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        _h, sd = R.region_sd(tot)
        banks = R.bank(tot, ds, ks=(1, 2, 3))
        sub2, _a2, b2 = banks[2]
        prior = b2.copy()
        recs = getrec(g)
        fstat.append(R.fold_stats([r[1] for r in recs]))

        runs = {
            "ucb": R.Dyn(banks, nreg, 9, sd, prior, mode="ucb", beta=0.5),
            "rnd": R.Dyn(banks, nreg, 9, sd, prior, mode="rand", rng=np.random.default_rng(101)),
        }
        sub_b = {int(r): sub2[int(r)] for r in np.argsort(-prior)[:9]}
        ab, bb = R.fit_affine(tot, sub_b, ds.locmap, nreg)
        runs["sb"] = R.Static(sub_b, ab, bb, nreg)
        sub_bs = {int(r): sub2[int(r)] for r in np.argsort(-(prior + 0.5 * sd))[:9]}
        as_, bs_ = R.fit_affine(tot, sub_bs, ds.locmap, nreg)
        runs["sbs"] = R.Static(sub_bs, as_, bs_, nreg)

        for name in corners:
            r = run_diag(recs, runs[name], nreg, tag=f"{tag}:{name}")
            per[name].append(float(r["M4a"]))
            dec[name].append(r.get("decomp"))
        for b in BETAS:
            pl = R.Dyn(banks, nreg, 9, sd, prior, mode="ucb", beta=float(b))
            per[f"beta{b:g}"].append(float(R.run(recs, pl, tag=f"{tag}:b{b:g}")["M4a"]))
        print(f"  [{tag}] fold {fi+1}/{len(fold_keys)} ucb={per['ucb'][-1]:.4f} "
              f"sb={per['sb'][-1]:.4f} rnd={per['rnd'][-1]:.4f} sbs={per['sbs'][-1]:.4f} "
              f"{time.time()-t0:.0f}s", flush=True)

    def arr(k):
        return np.asarray(per[k], dtype=float)

    M = {k: arr(k) for k in corners}
    ucb_star = min(BETAS, key=lambda b: float(np.nanmean(arr(f"beta{b:g}"))))  # M4a 越低越好
    ev0 = float(np.nanmean(M["sb"] - M["sbs"]))
    ev1 = float(np.nanmean(M["ucb"] - M["rnd"]))
    d = (M["ucb"] - M["sb"]) - (M["rnd"] - M["sbs"])
    t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if len(d) > 1 and d.std() > 0 else float("nan")

    def dstat(k, key):
        vals = [x[key] for x in dec[k] if x]
        return float(np.nanmean(vals)) if vals else float("nan")

    out = {
        "db": ds.name, "unit": ds.unit, "nreg": nreg, "nch": ds.nch,
        "n_folds": len(fold_keys), "budget": R.K,
        "M4a": {k: float(np.nanmean(M[k])) for k in corners},
        "se": {k: float(np.nanstd(M[k], ddof=1) / np.sqrt(len(M[k]))) for k in corners},
        "beta_sweep": {f"{b:g}": float(np.nanmean(arr(f"beta{b:g}"))) for b in BETAS},
        "beta_star_in_grid": ucb_star,
        "effect_evidence_at_exp0": ev0,
        "effect_evidence_at_exp1": ev1,
        "effect_exploration_at_evi0": float(np.nanmean(M["rnd"] - M["sbs"])),
        "effect_exploration_at_evi1": float(np.nanmean(M["ucb"] - M["sb"])),
        "interaction": ev1 - ev0,
        "interaction_t": t,
        "interaction_win_folds": int((d < 0).sum()),
        "decomposition": {k: {kk: dstat(k, kk) for kk in (dec[k][0] or {})}
                          for k in corners if dec[k] and dec[k][0]},
        "fold_stats": fstat,
        "per_fold": {k: [float(x) for x in per[k]] for k in per},
        "runtime_s": round(time.time() - t0, 1),
    }
    Path(HERE / f"R24A_{tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"[{tag}] M4a " + " ".join(f"{k}={out['M4a'][k]:.4f}" for k in corners))
    print(f"[{tag}] interaction={out['interaction']:+.4f} t={t:.2f} "
          f"win={out['interaction_win_folds']}/{len(d)} beta*={ucb_star} "
          f"({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

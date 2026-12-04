"""R24B：机制挖掘。

回答四问：
 Q1 为何"证据 × 探索"非可加？—— 用"尾部覆盖率"分解 + 可测量的闭式预测检验。
 Q2 接触状态变化 / 信息年龄 / 观测缺失 是否解释该效应？
 Q3 探索强度 β 与功能尾部风险之间是否有可预测关系？
 Q4 什么条件下探索有益 / 有害 / 不必要？

全部量分两类，**严格标注**：
  `DEPLOYABLE`    = 策略在部署时能算的（只用已读节点 + 训练侧先验）；
  `DIAGNOSTIC`    = 用测试真值算的，只用于解释，绝不能进策略。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import r24_lib as R
from r24_x2x import age_from_cov

HERE = Path(__file__).resolve().parent
BETAS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]


def robust_stats(Rt_list):
    """DEPLOYABLE-同构的测试折状态量（仅用真值做诊断，见 docstring 标注）。"""
    Rt = np.hstack(Rt_list)
    Mt = Rt.sum(axis=0)
    medM = float(np.median(Mt))
    dM = np.abs(np.diff(Mt))
    vol = float(np.median(dM) / max(medM, 1e-12))
    s = Rt / np.maximum(Mt[None, :], 1e-12)
    sd = np.abs(np.diff(s, axis=1))
    share_vol = float(np.median(sd))
    ms = s.mean(axis=1); p = ms / max(ms.sum(), 1e-12)
    return {"vol_rel": vol, "share_vol": share_vol,
            "eff_regions": float(1.0 / max((p * p).sum(), 1e-12)),
            "activity_rate": float((Rt > 0).mean()),
            "zero_mass_rate": float((Mt <= 0).mean()),
            "mass_cv": float(np.std(Mt) / max(np.mean(Mt), 1e-12))}


def per_region_dec(cov, Rt, Rh):
    """逐区：尾部覆盖率、尾部条件误差、零质量浪费、平均年龄。"""
    Rn = Rt.shape[0]
    tot = Rt.sum(axis=0); ok = tot > 0
    if ok.sum() < 50:
        return None
    s = np.zeros_like(Rt); s[:, ok] = Rt[:, ok] / tot[ok]
    Mh = Rh.sum(axis=0); sh = np.zeros_like(Rh); m = Mh > 0
    sh[:, m] = Rh[:, m] / Mh[m]
    l = np.abs(sh - s); age = age_from_cov(cov)
    dsd = np.abs(np.diff(s, axis=1, prepend=s[:, :1]))
    out = {k: np.full(Rn, np.nan) for k in ("covT", "covD", "waste", "errT", "ageT", "sT")}
    for r in range(Rn):
        sr = s[r]
        if np.nanmax(sr) <= 0:
            continue
        c = cov[r]; T = sr >= np.quantile(sr, 0.90); D = dsd[r] >= np.quantile(dsd[r], 0.90)
        out["covT"][r] = c[T].mean(); out["covD"][r] = c[D].mean()
        out["errT"][r] = l[r][T].mean(); out["ageT"][r] = age[r][T].mean()
        out["sT"][r] = sr[T].mean()
        z = sr <= 0
        out["waste"][r] = c[z].mean() if z.any() else 0.0
    return out


def corner_run(recs, plan, nreg, tag=""):
    Rt_by, Rh_by, parts = {}, {}, []
    for j, Rt, X in recs:
        W = Rt.shape[1]; st = plan.init(W)
        Rh = np.empty((nreg, W)); cov = np.zeros((nreg, W), dtype=bool)
        for t in range(W):
            nodes = plan.select(st, t)
            flat = (np.concatenate([np.asarray(v, dtype=int) for _r, v in nodes])
                    if nodes else np.zeros(0, dtype=int))
            if flat.size > R.K:
                raise RuntimeError(f"{tag}: {flat.size} > {R.K}")
            obs = X[flat, t].astype(np.float64) if flat.size else np.zeros(0)
            plan.update(st, t, nodes, obs)
            Rh[:, t] = plan.decode(st, t)
            for rr, _a in nodes:
                cov[rr, t] = True
        Rtf = np.asarray(Rt, float); Rt_by[j], Rh_by[j] = Rtf, Rh
        d = per_region_dec(cov, Rtf, Rh)
        if d:
            parts.append(d)
    return Rt_by, Rh_by, parts


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return float("nan"), int(m.sum())
    ra = np.argsort(np.argsort(a[m])); rb = np.argsort(np.argsort(b[m]))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan"), int(m.sum())
    return float(np.corrcoef(ra, rb)[0, 1]), int(m.sum())


def ols(y, X, names):
    """最小二乘 + 每系数 t 值（不引外部依赖）。"""
    y = np.asarray(y, float); X = np.asarray(X, float)
    m = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[m], X[m]
    if len(y) < X.shape[1] + 3:
        return {}
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    s2 = float(resid @ resid) / dof
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.maximum(np.diag(cov), 0))
    except np.linalg.LinAlgError:
        se = np.full(X.shape[1], np.nan)
    t = beta / np.where(se > 0, se, np.nan)
    return {"n": int(len(y)), "r2": float(1 - (resid @ resid) / max(((y - y.mean()) ** 2).sum(), 1e-12)),
            "coef": {n: float(b) for n, b in zip(names, beta)},
            "t": {n: float(v) for n, v in zip(names, t)}}


def main() -> int:
    t0 = time.time()
    out = {}
    pooled = []
    for which in ("d1", "ego", "stag"):
        ds = R.ds_d1() if which == "d1" else (R.ds_ego() if which == "ego" else R.ds_stag())
        tag = ds.name
        getrec = R.get(ds)
        nreg = ds.nreg
        meta = json.loads((HERE / f"R24A_{ {'d1':'D1','ego':'EGO','stag':'STAG'}[which] }.json")
                          .read_text(encoding="utf-8"))
        rows = []
        print(f"[{tag}] start ({time.time()-t0:.0f}s)", flush=True)
        for fi, g in enumerate(sorted(ds.folds)):
            tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
            _h, sd = R.region_sd(tot)
            banks = R.bank(tot, ds, ks=(1, 2, 3))
            sub2, a2, b2 = banks[2]
            prior = b2.copy()
            recs = getrec(g)
            Rtl = [r[1] for r in recs]
            st_ = robust_stats(Rtl)
            sub_b = {int(r): sub2[int(r)] for r in np.argsort(-prior)[:9]}
            ab, bb = R.fit_affine(tot, sub_b, ds.locmap, nreg)
            sub_bs = {int(r): sub2[int(r)] for r in np.argsort(-(prior + 0.5 * sd))[:9]}
            as_, bs_ = R.fit_affine(tot, sub_bs, ds.locmap, nreg)
            plans = {
                "sb": R.Static(sub_b, ab, bb, nreg),
                "sbs": R.Static(sub_bs, as_, bs_, nreg),
                "rnd": R.Dyn(banks, nreg, 9, sd, prior, mode="rand", rng=np.random.default_rng(101)),
                "ucb": R.Dyn(banks, nreg, 9, sd, prior, mode="ucb", beta=0.5),
            }
            dec = {}
            for k, pl in plans.items():
                _a, _b, parts = corner_run(recs, pl, nreg, tag=f"{tag}:{k}")
                if parts:
                    dec[k] = {kk: np.nanmean([p[kk] for p in parts], axis=0)
                              for kk in parts[0]}

            # ---- 诊断：先验缺口 G_r 与解码误差 ε_r（全帧、非策略，仅解释用）
            pshare = prior / max(prior.sum(), 1e-12)
            Gnum = np.zeros(nreg); Tcnt = np.zeros(nreg)
            Enum = np.zeros(nreg); Nval = 0
            for j, Rt, X in recs:
                Rtf = np.asarray(Rt, float)
                W = Rtf.shape[1]; tot_ = Rtf.sum(axis=0); ok = tot_ > 0
                if ok.sum() < 50:
                    continue
                s = np.zeros_like(Rtf); s[:, ok] = Rtf[:, ok] / tot_[ok]
                Xd = X.astype(np.float64)
                Rh = np.empty((nreg, W))
                for r, idx in enumerate(ds.region_pos):
                    if not len(idx):
                        Rh[r] = prior[r]; continue
                    sel = sub2[r]
                    Rh[r] = np.maximum(a2[r] * Xd[sel, :].sum(axis=0) + b2[r], 0.0)
                Mh = Rh.sum(axis=0); sh = np.zeros_like(Rh); mm = Mh > 0
                sh[:, mm] = Rh[:, mm] / Mh[mm]
                Nval += int(ok.sum())
                for r in range(nreg):
                    sr = s[r]
                    if np.nanmax(sr) <= 0:
                        continue
                    T = sr >= np.quantile(sr, 0.90)
                    Gnum[r] += np.abs(pshare[r] - sr[T]).sum()
                    Tcnt[r] += float(T.sum())
                    Enum[r] += np.abs(sh[r] - sr).sum()
            G = Gnum / np.maximum(Tcnt, 1.0)
            eps = Enum / max(Nval, 1)

            icov = ((dec["ucb"]["covT"] - dec["sb"]["covT"])
                    - (dec["rnd"]["covT"] - dec["sbs"]["covT"]))
            icov_D = ((dec["ucb"]["covD"] - dec["sb"]["covD"])
                      - (dec["rnd"]["covD"] - dec["sbs"]["covD"]))
            gap = G - eps
            nvalid = int(np.isfinite(gap).sum())
            pred = float(np.nansum(gap * icov) / max(nvalid, 1))     # 与 M4a 同量纲的均值

            bs = meta["per_fold"]
            row = {
                "db": tag, "fold": int(fi), "nreg": nreg,
                "interaction": float(bs["ucb"][fi] - bs["sb"][fi] - bs["rnd"][fi] + bs["sbs"][fi]),
                "gain_exp_evi1": float(bs["sb"][fi] - bs["ucb"][fi]),
                "gain_evi_exp1": float(bs["rnd"][fi] - bs["ucb"][fi]),
                "M4a_sbs": float(bs["sbs"][fi]), "M4a_ucb": float(bs["ucb"][fi]),
                "covT_sb": float(np.nanmean(dec["sb"]["covT"])),
                "covT_ucb": float(np.nanmean(dec["ucb"]["covT"])),
                "dcovT": float(np.nanmean(dec["ucb"]["covT"]) - np.nanmean(dec["sb"]["covT"])),
                "icov_pred": pred,
                "G_mean": float(np.nanmean(G)), "eps_mean": float(np.nanmean(eps)),
                "gap_mean": float(np.nanmean(gap)),
                "beta_star": min(BETAS, key=lambda b: bs[f"beta{b:g}"][fi]),
                "beta_curve": {f"{b:g}": float(bs[f"beta{b:g}"][fi]) for b in BETAS},
                **st_,
            }
            rows.append(row)
            if fi % 5 == 0 or fi == len(ds.folds) - 1:
                print(f"  [{tag}] {fi+1}/{len(ds.folds)} I={row['interaction']:+.4f} "
                      f"dcovT={row['dcovT']:+.3f} pred={pred:+.3f} vol={row['vol_rel']:.3f} "
                      f"{time.time()-t0:.0f}s", flush=True)
        pooled += rows
        out[tag] = {
            "n_folds": len(rows),
            "per_fold": rows,
            "corr": {
                "gain_exp_evi1~dcovT": spearman([r["gain_exp_evi1"] for r in rows], [r["dcovT"] for r in rows]),
                "gain_exp_evi1~headroom": spearman([r["gain_exp_evi1"] for r in rows],
                                                   [1 - r["covT_sb"] for r in rows]),
                "gain_exp_evi1~vol": spearman([r["gain_exp_evi1"] for r in rows], [r["vol_rel"] for r in rows]),
                "gain_exp_evi1~share_vol": spearman([r["gain_exp_evi1"] for r in rows],
                                                    [r["share_vol"] for r in rows]),
                "interaction~icov_pred": spearman([r["interaction"] for r in rows],
                                                  [r["icov_pred"] for r in rows]),
                "interaction~G_minus_eps": spearman([r["interaction"] for r in rows],
                                                    [r["gap_mean"] for r in rows]),
                "beta_star~vol": spearman([r["beta_star"] for r in rows], [r["vol_rel"] for r in rows]),
                "beta_star~share_vol": spearman([r["beta_star"] for r in rows],
                                                [r["share_vol"] for r in rows]),
                "beta_star~eff": spearman([r["beta_star"] for r in rows], [r["eff_regions"] for r in rows]),
            },
        }
        print(f"[{tag}] done {time.time()-t0:.0f}s")

    # ---- 跨库合并回归（库固定效应 + 库内 z）
    dbs = ["D1", "EgoTactile", "STAG"]
    y = [r["gain_exp_evi1"] for r in pooled]
    Z = []
    names = ["const", "dcovT", "headroom", "vol", "db_ego", "db_stag"]
    for r in pooled:
        Z.append([1.0, r["dcovT"], 1 - r["covT_sb"], r["vol_rel"],
                  1.0 if r["db"] == "EgoTactile" else 0.0,
                  1.0 if r["db"] == "STAG" else 0.0])
    out["pooled_regression_gain_exp_evi1"] = ols(y, Z, names)

    y2 = [r["interaction"] for r in pooled]
    Z2 = [[1.0, r["icov_pred"], r["gap_mean"],
           1.0 if r["db"] == "EgoTactile" else 0.0,
           1.0 if r["db"] == "STAG" else 0.0] for r in pooled]
    out["pooled_regression_interaction"] = ols(y2, Z2, ["const", "icov_pred", "gap_mean", "db_ego", "db_stag"])

    out["label"] = "MECHANISM_DIAGNOSTIC_2026-11-24"
    out["notes"] = {
        "DEPLOYABLE": "β、k、m、先验 b、σ 全部来自训练侧；策略只接收已读节点",
        "DIAGNOSTIC": "G（先验缺口）、ε（解码误差）、covT、vol 使用测试真值，仅用于解释，未进入任何策略",
        "pred_definition": "icov_pred = Σ_r (G_r−ε_r)·I_cov,r / Σ_r|G_r−ε_r|：把交互项预测为"
                           "'单位覆盖收益 × 覆盖增益的交互'的加权平均",
    }
    out["runtime_s"] = round(time.time() - t0, 1)
    (HERE / "R24B_MECH.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float),
                                         encoding="utf-8")
    print(json.dumps({k: out[k]["corr"] for k in dbs}, ensure_ascii=False, indent=1))
    print(f"[done] {time.time()-t0:.0f}s -> R24B_MECH.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

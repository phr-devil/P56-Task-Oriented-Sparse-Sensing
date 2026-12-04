"""R25A：归一化误差耦合恒等式的验证、分解与传播诊断。

恒等式（每帧、每个区）
    M = sum_r y_r,  E = sum_r r_hat_r - M,  e_r = r_hat_r - y_r,  s_r = y_r/M
    s_hat_r - s_r = (e_r - s_r*E)/(M+E)
单位质量归一化（sum_r y = 1）时即用户所写 (e_r - y_r*E)/(1+E)。

本脚本只做诊断：不改变任何评价口径，最终仍用 `r24_lib.score`（= M4a）报数。
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import r25_lib as Q
import r24_lib as R


def _fit_ols(x, y):
    """一元+截距 OLS，返回 (a, b, r2)。"""
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 8 or x.std() < 1e-12:
        return 0.0, float(y.mean()) if y.size else 0.0, 0.0
    X = np.stack([x, np.ones_like(x)], 1)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    pred = X @ coef
    ss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(((y - pred) ** 2).sum()) / ss if ss > 1e-15 else 0.0
    return float(coef[0]), float(coef[1]), r2


def diag_fold(recs, pol, dec, nreg, a2, b2):
    acc = {
        "max_abs_resid": 0.0, "n_cells": 0, "n_frames": 0,
        "n_frames_zero_true": 0, "n_frames_den_nonpos": 0,
        "n_zero_true_regions": 0, "sum_abs_loss": 0.0,
        "sum_abs_term_e": 0.0, "sum_abs_term_E": 0.0,
        "sum_abs_loss_read": 0.0, "n_read": 0,
        "sum_abs_loss_unread": 0.0, "n_unread": 0,
        "sum_abs_e_over_M": 0.0,
        "n_cancel": 0, "sum_abs_sh_at_zerotrue": 0.0, "sum_abs_loss_at_zerotrue": 0.0,
    }
    P = {"n": 0.0, "sx": 0.0, "sy": 0.0, "sxx": 0.0, "sxy": 0.0, "syy": 0.0}
    reg_abs_e = np.zeros(nreg); reg_loss = np.zeros(nreg); reg_s = np.zeros(nreg); reg_n = 0
    for j, Rt, X in recs:
        W = Rt.shape[1]
        st = pol.init(nreg, W); st["rhat"] = dec.prior.copy()
        for t in range(W):
            nodes = pol.select(st, t)
            rd = {}
            for r, arr in nodes:
                arr = np.asarray(arr, int)
                rd[r] = max(a2[r] * float(X[arr, t].sum()) + b2[r], 0.0)
            mask = np.zeros(nreg, bool); mask[list(rd.keys())] = True
            rhat = dec.decode(rd, mask)
            st["rhat"] = rhat
            if hasattr(pol, "observe"):
                pol.observe(st, rd)
            y = Rt[:, t].astype(np.float64)
            M = float(y.sum())
            if M <= 0:
                acc["n_frames_zero_true"] += 1
                continue
            s = y / M
            E = float(rhat.sum()) - M
            den = M + E
            acc["n_frames"] += 1
            if den <= 1e-12:
                acc["n_frames_den_nonpos"] += 1
                sh = np.zeros(nreg)
            else:
                sh = rhat / den
            rhs = (s + (rhat - y - s * E) / den) if den > 1e-12 else np.zeros(nreg)
            acc["max_abs_resid"] = max(acc["max_abs_resid"], float(np.max(np.abs(sh - rhs))) if den > 1e-12 else 0.0)
            loss = np.abs(sh - s)
            te = (rhat - y) / den if den > 1e-12 else np.zeros(nreg)
            tE = -s * E / den if den > 1e-12 else np.zeros(nreg)
            acc["n_cells"] += nreg
            acc["sum_abs_loss"] += float(loss.sum())
            acc["sum_abs_term_e"] += float(np.abs(te).sum())
            acc["sum_abs_term_E"] += float(np.abs(tE).sum())
            acc["sum_abs_loss_read"] += float(loss[mask].sum())
            acc["sum_abs_loss_unread"] += float(loss[~mask].sum())
            acc["n_read"] += int(mask.sum()); acc["n_unread"] += int((~mask).sum())
            acc["sum_abs_e_over_M"] += float(np.abs(rhat - y).sum()) / M
            sgn = np.sign(te) * np.sign(tE) < 0
            acc["n_cancel"] += int((sgn & (loss < np.minimum(np.abs(te), np.abs(tE)))).sum())
            zt = s <= 0
            if zt.any():
                acc["n_zero_true_regions"] += int(zt.sum())
                acc["sum_abs_sh_at_zerotrue"] += float(np.abs(sh[zt]).sum())
                acc["sum_abs_loss_at_zerotrue"] += float(loss[zt].sum())
            reg_abs_e += np.abs(rhat - y); reg_loss += loss; reg_s += s; reg_n += 1
            if den > 1e-12:
                xv = -E / den
                sel = mask & (s >= 0.005)
                if sel.any():
                    yv = (sh[sel] - s[sel]) / s[sel]
                    P["n"] += float(sel.sum()); P["sx"] += float(xv) * sel.sum()
                    P["sy"] += float(yv.sum()); P["sxx"] += float(xv * xv) * sel.sum()
                    P["sxy"] += float(xv) * float(yv.sum()); P["syy"] += float((yv * yv).sum())
    slope, inter, r2 = _ols_from_sums(P)
    out = dict(acc)
    out.update({
        "propagation_slope": slope, "propagation_intercept": inter, "propagation_r2": r2,
        "n_prop_points": int(P["n"]),
        "mean_abs_loss": acc["sum_abs_loss"] / max(acc["n_cells"], 1),
        "mean_abs_term_e": acc["sum_abs_term_e"] / max(acc["n_cells"], 1),
        "mean_abs_term_E": acc["sum_abs_term_E"] / max(acc["n_cells"], 1),
        "loss_read": acc["sum_abs_loss_read"] / max(acc["n_read"], 1),
        "loss_unread": acc["sum_abs_loss_unread"] / max(acc["n_unread"], 1),
        "cancel_rate": acc["n_cancel"] / max(acc["n_cells"], 1),
        "zero_true_rate": acc["n_zero_true_regions"] / max(acc["n_cells"], 1),
        "mean_abs_sh_at_zerotrue": acc["sum_abs_sh_at_zerotrue"] / max(acc["n_zero_true_regions"], 1),
        "loss_share_zerotrue": acc["sum_abs_loss_at_zerotrue"] / max(acc["sum_abs_loss"], 1e-12),
        "per_region_abs_e": (reg_abs_e / max(reg_n, 1)).tolist(),
        "per_region_loss": (reg_loss / max(reg_n, 1)).tolist(),
        "per_region_share": (reg_s / max(reg_n, 1)).tolist(),
    })
    return out


def _ols_from_sums(P):
    n = P["n"]
    if n < 8:
        return 0.0, 0.0, 0.0
    sxx = P["sxx"] - P["sx"] ** 2 / n
    syy = P["syy"] - P["sy"] ** 2 / n
    sxy = P["sxy"] - P["sx"] * P["sy"] / n
    if sxx <= 1e-15 or syy <= 1e-15:
        return 0.0, 0.0, 0.0
    slope = sxy / sxx
    return float(slope), float(P["sy"] / n - slope * P["sx"] / n), float(sxy * sxy / (sxx * syy))


def e_predictability(ds, g, a2, b2, sub2, regs, fold_keys):
    """静态布局下：由观测到的质量能否预测总质量相对误差 E/M（训练侧拟合、测试侧评估）。"""
    def feats(C):
        Z = np.zeros(C.shape[1])
        for r in regs:
            Z += np.clip(a2[r] * C[r] + b2[r], 0, None)
        return Z

    keys = [k for k in fold_keys if k != g]
    Xtr, Ytr = [], []
    for k in keys:
        Yk, Ck = Q.train_frames(ds, k, sub2, n_per_rec=3, seed=13, max_frames=250)
        if Yk.size == 0:
            continue
        Z = feats(Ck); M = Yk.sum(0)
        okm = M > 0
        Xtr.append(np.log(np.maximum(Z[okm], 1e-9))); Ytr.append(np.log(M[okm]))
    if not Xtr:
        return {}
    x = np.concatenate(Xtr); y = np.concatenate(Ytr)
    a, bb, r2_tr = _fit_ols(x, y)
    get = Q.getrec(ds)
    Xte, Yte = [], []
    for j, Rt, X in get(g):
        C = np.array([X[np.asarray(sub2[r], int), :].sum(0) if len(sub2[r]) else np.zeros(Rt.shape[1])
                      for r in range(ds.nreg)])
        Z = feats(C); M = Rt.sum(0)
        okm = M > 0
        Xte.append(np.log(np.maximum(Z[okm], 1e-9))); Yte.append(np.log(M[okm]))
    x = np.concatenate(Xte); y = np.concatenate(Yte)
    pred = a * x + bb
    ss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(((y - pred) ** 2).sum()) / ss if ss > 1e-15 else 0.0
    # E/M 的分布
    em = np.exp(y - pred) - 1.0
    return {"log_mass_slope": a, "log_mass_intercept": bb, "r2_train": r2_tr, "r2_test": r2,
            "median_abs_E_over_M": float(np.median(np.abs(em))),
            "q90_abs_E_over_M": float(np.quantile(np.abs(em), 0.9))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1", choices=["d1", "ego", "stag"])
    ap.add_argument("--folds", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    if args.db == "d1":
        ds, tag = R.ds_d1(), "D1"
    elif args.db == "ego":
        ds, tag = R.ds_ego(), "EGO"
    else:
        ds, tag = R.ds_stag(), "STAG"
    fold_keys = sorted(ds.folds)
    if args.folds:
        fold_keys = fold_keys[: args.folds]
    nreg = ds.nreg

    per_pol = {}
    rep = []
    for polname in ("static_mean", "ucb_mean"):
        rows = []
        for g in fold_keys:
            tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
            _h, sd = R.region_sd(tot)
            sub2, a2, b2 = R.bank(tot, ds, ks=(2,))[2]
            prior_m = np.array([tot["Sy"][r] / max(tot["N"], 1.0) for r in range(nreg)])
            regs = Q.static_regions(b2)
            dec = Q.MeanPrior(prior_m, sd, a2, b2)
            pol = (Q.StaticPolicy(regs, sub2) if polname == "static_mean"
                   else Q.UCBPolicy(sub2, b2, sd, m=Q.M_REG, beta=0.5))
            recs = Q.getrec(ds)(g)
            d = diag_fold(recs, pol, dec, nreg, a2, b2)
            d["M4a"] = float(R.run(recs, _plan_from(pol, dec, nreg, a2, b2),
                                   tag=f"{tag}:{polname}")["M4a"])
            rows.append(d)
        per_pol[polname] = agg(rows)
        per_pol[polname]["n_folds"] = len(rows)

    # E 可预测性（静态布局）
    epred = []
    for g in fold_keys[: min(len(fold_keys), 12)]:
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        sub2, a2, b2 = R.bank(tot, ds, ks=(2,))[2]
        regs = Q.static_regions(b2)
        epred.append(e_predictability(ds, g, a2, b2, sub2, regs, fold_keys))
    out = {"db": tag, "nreg": nreg, "n_folds": len(fold_keys),
           "identity": per_pol, "e_predictability": agg(epred),
           "runtime_s": round(time.time() - t0, 1)}
    fn = f"R25A_IDENTITY_{tag}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k, v in per_pol.items():
        print(f"[{tag}] {k:12s} maxresid={v['max_abs_resid']:.2e} "
              f"loss={v['mean_abs_loss']:.4f} |t_e|={v['mean_abs_term_e']:.4f} "
              f"|t_E|={v['mean_abs_term_E']:.4f} read={v['loss_read']:.4f} "
              f"unread={v['loss_unread']:.4f} cancel={v['cancel_rate']:.2f} "
              f"propR2={v['propagation_r2']:.3f} slope={v['propagation_slope']:+.3f} "
              f"den<=0={v['n_frames_den_nonpos']:.0f} zt={v['zero_true_rate']:.3f} "
              f"loss@zt={v['loss_share_zerotrue']:.2f} M4a={v['M4a']:.4f}", flush=True)
    print(f"[{tag}] E pred R2={out['e_predictability'].get('r2_test'):.3f} "
          f"med|E/M|={out['e_predictability'].get('median_abs_E_over_M'):.3f} "
          f"t={out['runtime_s']}s", flush=True)


def _plan_from(pol, dec, nreg, a2, b2):
    """把 (policy, decoder) 折成一个 run() 可用的 Plan（只为复用 R24 的评价器）。"""
    class _P(R.Plan):
        def init(self, W):
            st = pol.init(nreg, W); st["rhat"] = dec.prior.copy()
            return st

        def select(self, st, t):
            return pol.select(st, t)

        def update(self, st, t, nodes, obs):
            rd = {}
            pos = 0
            for r, arr in nodes:
                kk = len(arr)
                s = float(obs[pos:pos + kk].sum()); pos += kk
                rd[r] = max(a2[r] * s + b2[r], 0.0)
            mask = np.zeros(nreg, bool); mask[list(rd.keys())] = True
            rhat = dec.decode(rd, mask)
            st["rhat"] = rhat
            st["_rh"] = rhat
            if hasattr(pol, "observe"):
                pol.observe(st, rd)

        def decode(self, st, t):
            return st.get("_rh", dec.prior)

    return _P()


def agg(rows):
    rows = [r for r in rows if r]
    if not rows:
        return {}
    num = ["sum_abs_loss", "sum_abs_term_e", "sum_abs_term_E", "n_cells", "n_read", "n_unread",
           "sum_abs_loss_read", "sum_abs_loss_unread", "n_cancel", "n_zero_true_regions",
           "sum_abs_sh_at_zerotrue", "sum_abs_loss_at_zerotrue", "n_frames",
           "n_frames_den_nonpos", "n_frames_zero_true", "n_prop_points"]
    tot = {k: sum(float(r.get(k, 0)) for r in rows) for k in num}
    out = {k: tot[k] for k in num}
    if all("max_abs_resid" in r for r in rows):
        out["max_abs_resid"] = max(float(r["max_abs_resid"]) for r in rows)
    if rows[0].get("M4a") is not None:
        out["M4a"] = float(np.nanmean([r["M4a"] for r in rows]))
    out["mean_abs_loss"] = tot["sum_abs_loss"] / max(tot["n_cells"], 1)
    out["mean_abs_term_e"] = tot["sum_abs_term_e"] / max(tot["n_cells"], 1)
    out["mean_abs_term_E"] = tot["sum_abs_term_E"] / max(tot["n_cells"], 1)
    out["loss_read"] = tot["sum_abs_loss_read"] / max(tot["n_read"], 1)
    out["loss_unread"] = tot["sum_abs_loss_unread"] / max(tot["n_unread"], 1)
    out["cancel_rate"] = tot["n_cancel"] / max(tot["n_cells"], 1)
    out["zero_true_rate"] = tot["n_zero_true_regions"] / max(tot["n_cells"], 1)
    out["mean_abs_sh_at_zerotrue"] = tot["sum_abs_sh_at_zerotrue"] / max(tot["n_zero_true_regions"], 1)
    out["loss_share_zerotrue"] = tot["sum_abs_loss_at_zerotrue"] / max(tot["sum_abs_loss"], 1e-12)
    for key in ("r2_test", "r2_train", "median_abs_E_over_M", "q90_abs_E_over_M", "log_mass_slope"):
        vals = [r.get(key) for r in rows]
        if any(v is not None for v in vals):
            out[key] = float(np.nanmean([np.nan if v is None else v for v in vals]))
    for key in ("propagation_slope", "propagation_r2"):
        if rows[0].get(key) is not None:
            out[key] = float(np.nanmean([r.get(key, np.nan) for r in rows]))
    return out


if __name__ == "__main__":
    main()

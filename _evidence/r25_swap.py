"""R25C：等预算反事实读点交换诊断（oracle 仅作诊断，不上线）。

对每一帧，把当前选中的 9 个区之一与一个未选区交换，用**真值**评估
每帧份额 L1（`mean_r |s_hat - s|`）的变化 ΔL。然后检验：
  1) oracle 交换能带来多大改进（上界）；
  2) 该改进能否被**上线可见**的量（prior / sd / age）预测（帧内 Spearman + 捕获率）；
  3) 现有策略的选点离 oracle 有多远。
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import r25_lib as Q
import r24_lib as R


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.size < 3:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 1e-12 else 0.0


def frame_swaps(y, M, za, prior, sd, age, A, nreg):
    """返回 (L0, cand, dL) 三个数组；cand 为 (out, in) 对。"""
    s = y / M
    r0 = prior.copy()
    r0[list(A)] = za[list(A)]
    z0 = r0.sum()
    L0 = float(np.abs(r0 / z0 - s).mean()) if z0 > 1e-12 else float(np.abs(s).mean())
    outs = list(A)
    ins = [r for r in range(nreg) if r not in A]
    if not outs or not ins:
        return L0, [], np.zeros(0)
    cand, dL = [], []
    for o in outs:
        for i in ins:
            r1 = r0.copy()
            r1[o] = prior[o]
            r1[i] = za[i]
            z1 = r1.sum()
            L1 = float(np.abs(r1 / z1 - s).mean()) if z1 > 1e-12 else float(np.abs(s).mean())
            cand.append((o, i))
            dL.append(L1 - L0)
    return L0, cand, np.array(dL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1", choices=["d1", "ego", "stag"])
    ap.add_argument("--policy", default="static", choices=["static", "ucb", "rr", "rand"])
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--folds", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    ds = {"d1": R.ds_d1, "ego": R.ds_ego, "stag": R.ds_stag}[args.db]()
    tag = ds.name if ds.name != "EgoTactile" else "EGO"
    fold_keys = sorted(ds.folds)
    if args.folds:
        fold_keys = fold_keys[: args.folds]
    nreg = ds.nreg
    get = Q.getrec(ds)

    rows = []
    for g in fold_keys:
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        _h, sd = R.region_sd(tot)
        sub2, a2, b2 = R.bank(tot, ds, ks=(2,))[2]
        prior = np.array([tot["Sy"][r] / max(tot["N"], 1.0) for r in range(nreg)])
        regs = Q.static_regions(b2)
        if args.policy == "static":
            pol = Q.StaticPolicy(regs, sub2)
        elif args.policy == "ucb":
            pol = Q.UCBPolicy(sub2, b2, sd, m=Q.M_REG, beta=0.5)
        elif args.policy == "rr":
            pol = Q.RRPolicy(sub2, b2, sd, m=Q.M_REG)
        else:
            pol = Q.RandPolicy(sub2, b2, sd, m=Q.M_REG)
        for j, Rt, X in get(g):
            W = Rt.shape[1]
            st = pol.init(nreg, W)
            st["rhat"] = prior.copy()
            for t in range(W):
                nodes = pol.select(st, t)
                A = [int(r) for r, _ in nodes]
                if t % args.stride:
                    rd = {}
                    for r, arr in nodes:
                        arr = np.asarray(arr, int)
                        rd[r] = max(a2[r] * float(X[arr, t].sum()) + b2[r], 0.0)
                    if hasattr(pol, "observe"):
                        pol.observe(st, rd)
                    st["rhat"] = np.where(np.isin(np.arange(nreg), A),
                                          np.array([rd.get(r, prior[r]) for r in range(nreg)]), prior)
                    continue
                za = np.array([max(a2[r] * float(X[np.asarray(sub2[r], int), t].sum()) + b2[r], 0.0)
                               if len(sub2[r]) else 0.0 for r in range(nreg)])
                y = Rt[:, t].astype(np.float64)
                M = float(y.sum())
                rd = {r: za[r] for r in A}
                if M <= 0:
                    if hasattr(pol, "observe"):
                        pol.observe(st, rd)
                    st["rhat"] = np.where(np.isin(np.arange(nreg), A), za, prior)
                    continue
                L0, cand, dL = frame_swaps(y, M, za, prior, sd, st.get("age"), A, nreg)
                if dL.size:
                    outs = np.array([c[0] for c in cand]); ins = np.array([c[1] for c in cand])
                    f_sd = sd[ins] - sd[outs]
                    f_pr = prior[ins] - prior[outs]
                    f_age = np.array([float(st["age"][i] - st["age"][o]) if "age" in st else 0.0
                                      for o, i in cand])
                    k = int(np.argmin(dL))
                    kb = int(np.argmax(f_sd))
                    rows.append({
                        "fold": str(g), "L0": L0, "oracle_dL": float(dL[k]),
                        "oracle_gain": float(-dL[k]), "n_better": int((dL < -1e-9).sum()),
                        "n_cand": int(dL.size),
                        "rho_sd": spearman(f_sd, dL), "rho_prior": spearman(f_pr, dL),
                        "rho_age": spearman(f_age, dL),
                        "gain_sd_top1": float(-dL[kb]),
                        "gain_prior_top1": float(-dL[int(np.argmax(f_pr))]),
                    })
                if hasattr(pol, "observe"):
                    pol.observe(st, rd)
                st["rhat"] = np.where(np.isin(np.arange(nreg), A), za, prior)
        print(f"  [{tag}] fold {g} frames={len(rows)} (t={time.time()-t0:.0f}s)", flush=True)

    def m(key):
        v = np.array([r[key] for r in rows], float)
        return float(np.nanmean(v))

    orc = np.array([r["oracle_gain"] for r in rows], float)
    sd1 = np.array([r["gain_sd_top1"] for r in rows], float)
    pr1 = np.array([r["gain_prior_top1"] for r in rows], float)
    out = {
        "db": tag, "policy": args.policy, "n_frames": len(rows), "nreg": nreg,
        "L0": m("L0"),
        "oracle_gain_mean": float(orc.mean()),
        "oracle_gain_q90": float(np.quantile(orc, 0.9)),
        "frac_frames_oracle_improves": float((orc > 1e-6).mean()),
        "frac_cand_improve": float(np.mean([r["n_better"] / max(r["n_cand"], 1) for r in rows])),
        "rho_sd_mean": m("rho_sd"), "rho_prior_mean": m("rho_prior"), "rho_age_mean": m("rho_age"),
        "gain_sd_top1": float(sd1.mean()), "gain_prior_top1": float(pr1.mean()),
        "capture_sd": float(sd1.mean() / orc.mean()) if orc.mean() > 1e-12 else float("nan"),
        "capture_prior": float(pr1.mean() / orc.mean()) if orc.mean() > 1e-12 else float("nan"),
        "runtime_s": round(time.time() - t0, 1),
        "note": "gain = -dL（正为改进）；capture = top1-by-feature 的 gain / oracle gain",
    }
    fn = f"R25C_SWAP_{tag}_{args.policy}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[{tag}/{args.policy}] frames={len(rows)} L0={out['L0']:.4f} "
          f"oracle_gain={out['oracle_gain_mean']:.5f} (q90={out['oracle_gain_q90']:.5f}) "
          f"improve_frames={out['frac_frames_oracle_improves']:.2f} "
          f"rho_sd={out['rho_sd_mean']:+.3f} rho_prior={out['rho_prior_mean']:+.3f} "
          f"capture_sd={out['capture_sd']:.2f} t={out['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()

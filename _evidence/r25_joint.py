"""R25D：采样策略 × 解码器交叉实验 —— 分解解码收益、采样收益与联合收益。

策略（只换选点，解码器固定）
  static_top9   按训练侧先验取前 9 区（R24 的口径）
  static_greedy 训练侧贪心前向选 9 区（目标 = 训练样本的份额 L1，允许用训练侧密集真值）
  ucb / rr / rand
  ncats         预期耦合风险（sd + s_r*sum sd）
  ncats_noshare 去掉份额项的隔离对照
  acap          年龄封顶 UCB

解码器：mean / dual / mridge（mean 为基线）
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np

import r25_lib as Q
import r24_lib as R
from r25_decoder import mk

POLICIES = ["static_top9", "static_greedy", "ucb", "rr", "rand", "ncats", "ncats_noshare", "acap"]
DECODERS = ["mean", "dual", "mridge"]


def greedy_layout(Y, za, prior, nreg, m=Q.M_REG):
    """训练侧贪心前向选点：每步选让步份额 L1 最小的区（未选区用 prior）。"""
    n = Y.shape[1]
    S = Y / np.maximum(Y.sum(0), 1e-12)[None, :]
    chosen = []
    cur = np.repeat(prior[:, None], n, axis=1)
    Z = np.maximum(cur.sum(0), 1e-12)[None, :]
    best_loss = float(np.abs(cur / Z - S).mean())
    for _ in range(m):
        cand = (np.inf, None)
        for r in range(nreg):
            if r in chosen:
                continue
            P = cur.copy()
            P[r, :] = za[r, :]
            Zp = np.maximum(P.sum(0), 1e-12)[None, :]
            v = float(np.abs(P / Zp - S).mean())
            if v < cand[0]:
                cand = (v, r)
        if cand[1] is None:
            break
        chosen.append(int(cand[1]))
        cur[chosen[-1], :] = za[chosen[-1], :]
        best_loss = cand[0]
    return sorted(chosen), best_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1", choices=["d1", "ego", "stag"])
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--n_train", type=int, default=200)
    args = ap.parse_args()
    t0 = time.time()
    ds = {"d1": R.ds_d1, "ego": R.ds_ego, "stag": R.ds_stag}[args.db]()
    tag = ds.name if ds.name != "EgoTactile" else "EGO"
    fold_keys = sorted(ds.folds)
    if args.folds:
        fold_keys = fold_keys[: args.folds]
    nreg = ds.nreg
    get = Q.getrec(ds)
    per = {f"{p}|{d}": [] for p, d in itertools.product(POLICIES, DECODERS)}
    gl = []

    for fi, g in enumerate(fold_keys):
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        _h, sd = R.region_sd(tot)
        sub2, a2, b2 = R.bank(tot, ds, ks=(2,))[2]
        prior_m = np.array([tot["Sy"][r] / max(tot["N"], 1.0) for r in range(nreg)])
        top9 = Q.static_regions(b2)
        recs = get(g)
        Y, C = Q.train_frames(ds, g, sub2, n_per_rec=2, seed=2000 + fi, max_frames=args.n_train)
        za = np.maximum(a2[:, None] * C + b2[:, None], 0.0)
        if Y.size:
            gre, _ = greedy_layout(Y, za, prior_m, nreg)
            gl.append({"fold": str(g), "top9": top9, "greedy": gre,
                       "overlap": len(set(gre) & set(top9))})
        else:
            gre = top9
        masks = Q.random_masks(nreg, max(Y.shape[1], 1), m=Q.M_REG, seed=11 + fi)
        fdesc = np.arange(Y.shape[1]) % max(len(fold_keys) - 1, 2) if Y.size else np.zeros(1, int)

        decs = {}
        for name in DECODERS:
            d = mk(name, prior_m, b2, sd, a2, b2)
            if d.needs_fit and Y.size:
                d.fit(Y, C, masks=masks, za=za, folds=fdesc)
            decs[name] = d

        for pname in POLICIES:
            if pname == "static_top9":
                pl = Q.StaticPolicy(top9, sub2)
            elif pname == "static_greedy":
                pl = Q.StaticPolicy(gre, sub2)
            elif pname == "ucb":
                pl = Q.UCBPolicy(sub2, b2, sd, m=Q.M_REG, beta=0.5)
            elif pname == "rr":
                pl = Q.RRPolicy(sub2, b2, sd, m=Q.M_REG)
            elif pname == "rand":
                pl = Q.RandPolicy(sub2, b2, sd, m=Q.M_REG, seed=100 + fi)
            elif pname == "ncats":
                pl = Q.NCATSPolicy(sub2, b2, sd, m=Q.M_REG, mode="ncats")
            elif pname == "ncats_noshare":
                pl = Q.NCATSPolicy(sub2, b2, sd, m=Q.M_REG, mode="ncats_noshare")
            else:
                pl = Q.AgeCapPolicy(sub2, b2, sd, m=Q.M_REG, beta=0.5)
            for dname in DECODERS:
                o = Q.run_cfg(recs, pl, decs[dname], nreg, a2, b2)
                per[f"{pname}|{dname}"].append(float(o["M4a"]))
        if (fi + 1) % 5 == 0 or fi == len(fold_keys) - 1:
            print(f"  [{tag}] {fi+1}/{len(fold_keys)} t={time.time()-t0:.0f}s", flush=True)

    res = {}
    for k, v in per.items():
        arr = np.asarray(v, float)
        res[k] = {"M4a": float(np.nanmean(arr)), "sd": float(np.nanstd(arr)), "n": int(np.isfinite(arr).sum())}
    base = np.asarray(per["static_top9|mean"], float)

    def paired(key):
        v = np.asarray(per[key], float)
        ok = np.isfinite(v) & np.isfinite(base)
        d = v[ok] - base[ok]
        n = int(ok.sum())
        se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        return {"delta": float(d.mean()), "t": float(d.mean() / se) if se and se > 0 else float("nan"),
                "win": int((d < 0).sum()), "n": n}

    for k in res:
        res[k].update(paired(k))
    best_pol = min(POLICIES, key=lambda p: res[f"{p}|mean"]["M4a"])
    best_dec = min(DECODERS, key=lambda d: res[f"static_top9|{d}"]["M4a"])
    best_all = min(res, key=lambda k: res[k]["M4a"])
    dec_gain = res["static_top9|mean"]["M4a"] - res[f"static_top9|{best_dec}"]["M4a"]
    pol_gain = res["static_top9|mean"]["M4a"] - res[f"{best_pol}|mean"]["M4a"]
    joint_gain = res["static_top9|mean"]["M4a"] - res[best_all]["M4a"]
    out = {
        "db": tag, "nreg": nreg, "n_folds": len(base), "results": res,
        "greedy_overlap": float(np.mean([x["overlap"] for x in gl])) if gl else None,
        "layouts": gl,
        "best_policy_at_mean": best_pol, "best_decoder_at_static": best_dec,
        "best_cell": best_all,
        "decomposition": {"decoder_gain": dec_gain, "sampling_gain": pol_gain,
                          "joint_gain": joint_gain,
                          "marginal_sampling_given_best_decoder":
                              res[f"static_top9|{best_dec}"]["M4a"] - res[best_all]["M4a"]},
        "runtime_s": round(time.time() - t0, 1),
        "note": "M4a 越低越好；delta 相对 static_top9|mean（负 = 更好）",
    }
    fn = f"R25D_JOINT_{tag}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    hdr = "policy".ljust(16) + "".join(d.rjust(9) for d in DECODERS)
    print(hdr)
    for p in POLICIES:
        print(p.ljust(16) + "".join(f"{res[f'{p}|{d}']['M4a']:9.4f}" for d in DECODERS))
    print(f"[{tag}] best={best_all} {res[best_all]['M4a']:.4f} "
          f"dec_gain={dec_gain:+.4f} pol_gain={pol_gain:+.4f} joint={joint_gain:+.4f} "
          f"greedy_overlap={out['greedy_overlap']} t={out['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()

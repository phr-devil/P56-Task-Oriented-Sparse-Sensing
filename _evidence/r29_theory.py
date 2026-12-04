# -*- coding: utf-8 -*-
"""R29-C：预测性理论 —— 在**训练侧**预测未见过配置的最优读出结构。

可控合成族，五因子独立操纵（每个对应真实库差异的一个轴）：
  cvM    共同尺度变异      drift  差模时间动态
  even   区内节点权重均匀度  cap    区容量异质
  T      记录长度

对每个配置：
  · 用训练侧量 V[k]（逐深度读数噪声）、q（份额漂移率）、S2=E[M²] 计算
        e(τ) = mean_r [ V[k̄(τ)] + q_r·(τ/2)·S2 ],   k̄ = round(B·τ/n)
    并给出预测最优周期 τ* = argmin_τ e(τ) 与预测收益 1 - e(τ*)/e(1)；
  · 在测试记录上实跑 τ=1..6，得到实测最优 τ 与实测收益；
  · 对照 R28 的 G 判据。

被检验的断言
------------
A1  e(τ) 的 argmin 等于实测 argmin（离散命中率）
A2  预测收益与实测收益线性相关（R²、斜率≈1）
A3  G 不能预测同一量（R28 把它当"收益上限"是错的）
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "p_b"))

import r24_lib as R          # noqa: E402
import r28_lib as E28        # noqa: E402
import r29_lib as V          # noqa: E402


# ------------------------------------------------------------------ 合成库
def gen(cvM=0.5, drift=0.01, even=0.5, cap="hom", T=400, nrec=7, nreg=18,
        base_size=14, seed=0):
    rng = np.random.default_rng(seed)
    if cap == "hom":
        sizes = [base_size] * nreg
    else:
        sizes = [base_size] * nreg
        for i in range(5):
            sizes[i] = 1
        sizes[5] = 60
    nch = int(sum(sizes))
    region_pos, p = [], 0
    for s in sizes:
        region_pos.append(np.arange(p, p + s))
        p += s
    recs, folds = [], {}
    for k in range(nrec):
        act = rng.random(nreg) < 0.6
        s = np.where(act, rng.random(nreg) * 3.0, rng.random(nreg) * 0.3)
        Y = np.zeros((nreg, T))
        for t in range(T):
            s = np.maximum(s + drift * rng.standard_normal(nreg), 1e-4)
            Y[:, t] = s / s.sum()
        Mv = np.exp(np.log(1000.0) + cvM * np.cumsum(rng.standard_normal(T) * 0.02))
        Rt = np.maximum(Y * Mv[None, :], 0.0)
        Xm = np.zeros((nch, T))
        for r, idx in enumerate(region_pos):
            m = len(idx)
            if m == 1:
                Xm[idx[0], :] = Rt[r, :]
                continue
            w = rng.random(m) ** (2.0 / max(even, 1e-3))
            w = w / w.sum()
            jit = np.maximum(1.0 + 0.05 * rng.standard_normal((m, T)), 0.0)
            Wm = np.maximum(w[:, None] * jit, 1e-9)
            Wm = Wm / Wm.sum(axis=0, keepdims=True)
            Xm[idx, :] = Wm * Rt[r, :][None, :]
        recs.append(Xm.astype(np.float32))
        folds[k] = [k]
    ds = R.DS("SYN", nreg, nch, region_pos, recs, list(range(nrec)), folds, "record")
    ds.stats = {k: R.accum_generic(ds, folds[k]) for k in folds}
    ds.recs_override = None
    return ds


# ------------------------------------------------------------------ 跑一个 τ
def run_tau(ds, g, B, P, pr=None):
    pr = pr or V.prep_fold(ds, g, kmax=B, order_kind="ols_cv")
    prior = pr["prior_m"]
    order = [int(r) for r in np.argsort(-prior)]
    rank = {r: i for i, r in enumerate(order)}
    pol, depth = E28.make_sched(ds, pr["banks"], order, P, B, "rr", rank,
                                seed=11, weight=prior)
    ab = E28.ab_of(pr["banks"], depth, ds.nreg)
    dec = E28.DECS["carry"](prior)
    o = E28.run(ds.recs(g), pol, dec, ds.nreg, ab)
    o.pop("per_region", None)
    return o


# ------------------------------------------------------------------ 判据
def stats_train(ds, g, B, Pmax):
    pr = V.prep_fold(ds, g, kmax=B, order_kind="ols_cv")
    n = ds.nreg
    Vm = pr["V"]                                  # (kmax+1, n)
    Vm = np.where(np.isfinite(Vm), Vm, np.nan)
    q, S2 = pr["q"], pr["S2"]
    tau = np.arange(1, Pmax + 1)
    e = []
    for t in tau:
        kb = np.clip(np.round(B * t / n).astype(int), 1, Vm.shape[0] - 1)
        er = Vm[kb, np.arange(n)] + q * (t / 2.0) * S2
        e.append(float(np.nanmean(er)))
    e = np.array(e)
    # G：训练侧弱基线（depth-1）的共同模抵消比例
    tr = [k for k in ds.folds if k != g]
    tot = R.merge_tot([ds.stats[k] for k in tr])
    order = V.order_mean(tot, ds)
    A, Bb = V.ab_by_k(tot, order, ds, 1)
    num = den = 0.0
    for j, Rt, Xm in ds.recs(tr[0])[:1]:
        W = min(Rt.shape[1], 400)
        for t in range(0, W, 5):
            y = np.asarray(Rt[:, t], float)
            M = float(y.sum())
            if M <= 0:
                continue
            mh = np.array([max(A[1, r] * float(Xm[np.asarray(order[r][:1], int), t].sum())
                               + Bb[1, r], 0.0) for r in range(n)])
            if mh.sum() <= 0:
                continue
            e_ = mh - y
            E = float(e_.sum())
            D = (e_ - y / M * E) / (M + E)
            num += np.abs(D).mean()
            den += np.abs(e_).mean() / M
    G = float(1.0 - num / max(den, 1e-12)) if den > 0 else 0.0
    return {"e": e.tolist(), "tau_pred": int(tau[int(np.argmin(e))]),
            "gain_pred": float(1.0 - e.min() / e[0]), "G": G,
            "V1": float(np.nanmean(Vm[1])), "S2": float(S2),
            "q": float(np.mean(q))}


def main():
    B = 9
    Pmax = 6
    cfgs = []
    for cvM in [0.2, 1.0, 3.0]:
        for drift in [0.005, 0.05]:
            for even in [0.3, 0.9]:
                cfgs.append(dict(cvM=cvM, drift=drift, even=even, cap="hom"))
    for cvM in [0.2, 3.0]:
        for drift in [0.005, 0.05]:
            cfgs.append(dict(cvM=cvM, drift=drift, even=0.6, cap="het"))
    t0 = time.time()
    rows = []
    for i, c in enumerate(cfgs):
        ds = gen(T=400, nrec=7, seed=200 + i, **c)
        g = 1                                    # 用第 2 条记录做测试
        s = stats_train(ds, g, B, Pmax)
        pr = V.prep_fold(ds, g, kmax=B, order_kind="ols_cv")
        m = [run_tau(ds, g, B, P, pr)["M4a"] for P in range(1, Pmax + 1)]
        m = np.array(m)
        tau_meas = int(np.argmin(m)) + 1
        gain_meas = float(1.0 - m.min() / m[0])
        rows.append(dict(cfg=c, m4a=m.round(5).tolist(), tau_meas=tau_meas,
                         gain_meas=gain_meas, **s))
        print(f"[{i+1}/{len(cfgs)}] {c} tau*={s['tau_pred']}/{tau_meas} "
              f"gain pred={s['gain_pred']:+.3f} meas={gain_meas:+.3f} "
              f"G={s['G']:+.3f} ({time.time()-t0:.0f}s)", flush=True)
    gp = np.array([r["gain_pred"] for r in rows])
    gm = np.array([r["gain_meas"] for r in rows])
    G = np.array([r["G"] for r in rows])
    hit = int(sum(r["tau_pred"] == r["tau_meas"] for r in rows))
    out = {"B": B, "Pmax": Pmax, "rows": rows, "n": len(rows),
           "wall_s": round(time.time() - t0, 1),
           "A1_tau_hit": f"{hit}/{len(rows)}",
           "A1_tau_within1": f"{int(sum(abs(r['tau_pred']-r['tau_meas'])<=1 for r in rows))}/{len(rows)}"}
    for nm, x in [("H_pred", gp), ("G", G)]:
        if x.std() > 1e-12:
            sl, ic = np.polyfit(x, gm, 1)
            pred = sl * x + ic
            out[nm] = {"r2": round(float(np.corrcoef(x, gm)[0, 1] ** 2), 3),
                       "slope": round(float(sl), 3),
                       "rmse": round(float(np.sqrt(((gm - pred) ** 2).mean())), 3),
                       "pearson": round(float(np.corrcoef(x, gm)[0, 1]), 3)}
        else:
            out[nm] = {"r2": 0.0}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"},
                     ensure_ascii=False, indent=1))
    (HERE / "R29T_PREDICT.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved R29T_PREDICT.json")


if __name__ == "__main__":
    main()

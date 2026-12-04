"""R21 / 附加：动态观测子集的可行性上限（零参数因果策略）

动机：R21 已排除三个动作空间——静态布局（后悔 ≤2.9%）、正则/解码器（M4a 变化 <0.0005）、
后处理补偿（不如固定低通）。剩下唯一未测的是**在线改变观测算子本身**：
每帧重新决定读哪 18 个 sensel（每区一个代表点）。

本脚本只测**上限与最简单的可行策略**，不做完整算法：
  static_mean   每区取平均质量最大的点（= 生产 region1 布局），全帧固定
  static_mse    每区取与区质量 MSE 最优的单点（由训练集解出），全帧固定 —— 最强静态基线
  peak_lag1     每帧取**上一帧**该区读数最大的点（因果、零参数、零训练）
  peak_oracle   每帧取**当前帧**该区读数最大的点（用真值，仅天花板）
  rand_rep      每帧每区随机取点（对照：证明收益不是"抖动"带来的）

统一口径：公共评估窗 W = n - 120，份额空间 CVaR，LOSO 22 折，受试者等权。
解码器统一为"逐区取一个代表点的读数"（不训练），故四个变体只差**选哪个点**。

只读；不写 56-data；不改生产代码。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "p_b"))

import exp_core as EC          # noqa: E402
import protocol as P           # noqa: E402
import r19_a0 as A0            # noqa: E402

DMAX = 120
MIN_WIN = 60


def main() -> int:
    t0 = time.time()
    act, region_pos, ns, na = EC.load_geom()
    rr = {r: np.array(region_pos[r]) for r in range(18)}

    means = np.zeros((ns, na, EC.DIM))
    for s in range(ns):
        for j, xa, _ in EC.iter_subject(s, act):
            means[s, j] = np.maximum(xa, 0.0).mean(axis=1)

    def pickings(tr):
        """返回 (mean 选点的区内位置, mse 选点的区内位置)，均为长度 18。"""
        h = means[tr].mean(axis=(0, 1))
        sel_mean = np.asarray(P.layout_region1(h / float(h.mean()), region_pos), dtype=int)
        pm = [int(np.where(rr[r] == sel_mean[r])[0][0]) for r in range(18)]
        num = [None] * 18; den = [None] * 18
        for t in tr:
            for j, xa, _ in EC.iter_subject(t, act):
                n = xa.shape[1]
                if n - DMAX < MIN_WIN:
                    continue
                W = n - DMAX
                Rt = P.region_mass(xa, region_pos)[:, :W]
                X = np.maximum(xa, 0.0).astype(np.float64)[:, :W]
                for r in range(18):
                    sub = X[rr[r], :]
                    c = sub @ Rt[r]; q = (sub * sub).sum(axis=1)
                    num[r] = c if num[r] is None else num[r] + c
                    den[r] = q if den[r] is None else den[r] + q
        ps = [int(np.argmax(num[r] / np.maximum(den[r], 1e-12))) for r in range(18)]
        return pm, ps

    res = {m: [] for m in ("static_mean", "static_mse", "peak_lag1",
                           "peak_oracle", "rand_rep")}
    for s in range(ns):
        tr = [t for t in range(ns) if t != s]
        pm, ps = pickings(tr)
        recs = []
        for j, xa, _ in EC.iter_subject(s, act):
            n = xa.shape[1]
            if n - DMAX < MIN_WIN:
                continue
            W = n - DMAX
            recs.append((j, P.region_mass(xa, region_pos)[:, :W],
                         np.maximum(xa, 0.0).astype(np.float64)[:, :W]))
        for mode in res:
            Rt_by, Rh_by = {}, {}
            rng = np.random.default_rng(7)
            for j, Rt, X in recs:
                W = Rt.shape[1]
                Rh = np.zeros_like(Rt)
                for r in range(18):
                    sub = X[rr[r], :]
                    if mode == "static_mean":
                        pk = np.full(W, pm[r])
                    elif mode == "static_mse":
                        pk = np.full(W, ps[r])
                    elif mode == "peak_oracle":
                        pk = sub.argmax(axis=0)
                    elif mode == "rand_rep":
                        pk = rng.integers(0, sub.shape[0], W)
                    else:
                        pk = np.concatenate([np.zeros(1, int),
                                             sub[:, :-1].argmax(axis=0)])
                    Rh[r] = sub[pk, np.arange(W)]
                Rt_by[j] = Rt; Rh_by[j] = Rh
            res[mode].append(A0.m4a_of(Rt_by, Rh_by)["M4a"])
        print(f"  [fold {s:2d}] " + " ".join(
            f"{m}={res[m][-1]:.4f}" for m in ("static_mean", "peak_lag1", "peak_oracle"))
            + f" {time.time()-t0:.0f}s", flush=True)

    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "decoder": "逐区单代表点求和（不训练）",
           "window": f"W = n - {DMAX}", "cv": "LOSO 22",
           "result": {}}
    for m, v in res.items():
        a = np.asarray(v)
        out["result"][m] = {"M4a": float(a.mean()),
                            "se": float(a.std(ddof=1) / np.sqrt(a.size)), "per_fold": v}
    base = out["result"]["static_mean"]["M4a"]
    out["delta_vs_static_mean"] = {m: float((base - out["result"][m]["M4a"]) / base)
                                   for m in res}
    Path(HERE / "R21F_DYNAMIC.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    for m in res:
        r = out["result"][m]
        print(f"{m:12s} M4a = {r['M4a']:.4f} (SE {r['se']:.4f})  "
              f"rel={out['delta_vs_static_mean'][m]*100:+.1f}%", flush=True)
    print(f"[done] {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

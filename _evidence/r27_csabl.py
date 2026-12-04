# -*- coding: utf-8 -*-
"""R27：cs（份额纠正网络）的机制归因与独立收益。

配置固定为 s=1 / 全覆盖（每帧每区 1 点，18 sensel），只换解码器：
  pass       先验
  carry      保持上次读数
  ema{α}     一阶指数平滑（2 参数，零学习）
  cs         份额纠正网络（全特征）
  cs_noctx   同上但去掉跨区上下文（use_ctx=False）

若 ema 已能达到 cs 的水平 ⇒ cs 的收益只是时序平滑，网络没有独立贡献。
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import r26_lib as X
import r26_mlp as M
import r24_lib as R


class EmaDec(X.SeqDecoder):
    name = "ema"

    def __init__(self, prior, alpha=0.5):
        super().__init__(prior)
        self.alpha = float(alpha)

    def decode(self, rd, mask, st=None):
        prev = self.last.copy()
        out = prev.copy()
        for r, v in rd.items():
            out[r] = self.alpha * v + (1.0 - self.alpha) * prev[r]
        out = np.maximum(out, 0.0)
        self.last = out.copy()
        self.age += 1.0
        for r in rd:
            self.age[r] = 0.0
        self.t += 1
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="ego")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n_train_folds", type=int, default=5)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--skip_net", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    keys = sorted(ds.folds)[: args.folds]
    get = R.get(ds)
    nreg = ds.nreg
    cfgs = {c: [] for c in ("pass", "carry", "ema0.3", "ema0.5", "ema0.7", "cs", "cs_noctx")}
    for fi, g in enumerate(keys):
        ctx = X.fold_ctx(ds, g)
        prior, sd = ctx["prior_m"], ctx["sd"]
        sub1, a1, b1 = R.bank(ctx["tot"], ds, ks=(1,))[1]
        subn = [list(map(int, sub1[r])) for r in range(nreg)]
        pol = X.PhasePolicy(subn, [list(range(nreg))])   # P=1：每帧全覆盖
        recs = get(g)

        def run(dec):
            return float(X.run_seq(recs, pol, dec, nreg, a1, b1)["M4a"])

        cfgs["pass"].append(run(X.SeqMean(prior)))
        cfgs["carry"].append(run(X.CarryDec(prior)))
        for al in (0.3, 0.5, 0.7):
            cfgs[f"ema{al}"].append(run(EmaDec(prior, al)))
        if not args.skip_net:
            tr = [k for k in sorted(ds.folds) if k != g][: args.n_train_folds]
            seqs = [(r[1], r[2]) for k in tr for r in get(k)[:2]]
            for name, uc in (("cs", True), ("cs_noctx", False)):
                net = M.TemporalMLP(prior, sd, a1, b1, mode="share", epochs=args.epochs,
                                    h=128, seed=900 + 17 * fi, use_ctx=uc, replace_all=True)
                net.fit(seqs, subn, a1, b1, P_list=(1,), seed=900 + 17 * fi,
                        max_frames=args.frames)
                cfgs[name].append(run(net))
        print(f"  {tag} fold {g}: " + " ".join(f"{k}={cfgs[k][-1]:.4f}"
                                               for k in cfgs if cfgs[k]), flush=True)

    base = np.array(cfgs["carry"], float)
    res = {}
    for c, v in cfgs.items():
        if not v:
            continue
        v = np.array(v, float)
        d = v - base
        se = float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else float("nan")
        res[c] = {"M4a": float(v.mean()), "rel_vs_carry": float(d.mean() / base.mean()),
                  "t_vs_carry": float(d.mean() / se) if se and se > 0 else float("nan"),
                  "win": int((d < 0).sum()), "n": int(d.size)}
    if res.get("cs") and res.get("ema0.5"):
        d = np.array(cfgs["cs"], float) - np.array(cfgs["ema0.5"], float)
        se = float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else float("nan")
        res["cs_vs_ema0.5"] = {"delta": float(d.mean()),
                              "t": float(d.mean() / se) if se and se > 0 else float("nan"),
                              "win": int((d < 0).sum()), "n": int(d.size)}
    out = {"db": tag, "n_folds": len(keys), "config": "s=1, P=1（全覆盖薄读，18 sensel）",
           "results": res, "runtime_s": round(time.time() - t0, 1)}
    fn = f"R27C_CSABL_{tag}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for c, r in res.items():
        if "M4a" in r:
            print(f"  {c:10s} {r['M4a']:.4f} vs_carry {r['rel_vs_carry']*100:+6.1f}% "
                  f"(t={r['t_vs_carry']:+.1f}, {r['win']}/{r['n']})", flush=True)
    if "cs_vs_ema0.5" in res:
        r = res["cs_vs_ema0.5"]
        print(f"  cs - ema0.5: {r['delta']:+.4f} (t={r['t']:+.1f}, {r['win']}/{r['n']})", flush=True)
    print(f"[{tag}] {out['runtime_s']}s -> {fn}", flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""R77-C · §2.1 布局迁移实验（修复"选择—评价耦合"）。

R77-B 的缺陷
-----------
`r77b_gran_transfer.py` 用**外层测试集**算单区价值 → 排序 → 选布局，然后又在
同一个测试集上评价迁移性能。这是典型的选择/评价耦合，迁移惩罚与排序一致性
都会被乐观偏置。

R77-C 的做法
-----------
1. 在外层训练折内部按**受试者**切出设计训练/设计验证集（25% 主体）。
2. 单区价值、top-k 排序、贪心布局、联合（局部搜索）布局全部只用设计侧。
3. 冻结后才在外层测试集评价（解码器在全部外层训练折上重拟合）。
4. 同时给出三种"布局"口径，避免把单区加性排序当成最优布局：
   - `value`  ：单区价值升序 top-k（线性加性代理排序）
   - `greedy` ：设计侧前向贪心
   - `joint`  ：从 greedy 出发做换区局部搜索（单一粒度下的受限最优）
5. 排序一致性（Spearman / top-k 重合）在设计侧计算，迁移矩阵在测试侧计算。
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r77_measure as M            # noqa: E402
import r77_train as T              # noqa: E402
import r77c_common as CM           # noqa: E402
import r77c_fast as FT             # noqa: E402

KINDS = ("point", "region_mean", "sub2x2", "region_stats", "full")
GM_KINDS = ("point", "region_mean", "region_stats", "sub2x2")   # Gram 内核支持的四种低成本粒度


def _spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else None


def _overlap(a, b, k):
    return len(set(np.argsort(a)[:k].tolist()) & set(np.argsort(b)[:k].tolist())) / float(k)


class Side:
    """一侧（设计或测试）的评分器：固定 α 的 masked Ridge，走 Gram 内核。"""

    def __init__(self, ds, fit_idx, ev_idx, prep, alpha):
        self.ds = ds
        self.fit_idx, self.ev_idx = np.asarray(fit_idx), np.asarray(ev_idx)
        self.prep = prep
        bank = CM.bank_arrays(CM.feat_bank(ds, fit_idx, prep, CM.GRAN, "r77c_%s" % self._tag()))
        bank_e = CM.bank_arrays(CM.feat_bank(ds, ev_idx, prep, CM.GRAN, "r77c_%s" % self._tag(True)))
        self.gm = FT.GramModel(FT.wide(bank), CM.targets(ds, fit_idx, CM.prior_of(ds, fit_idx)),
                              ds.V[self.fit_idx], alpha=alpha)
        self.Zev = FT.wide(bank_e)
        self.J, self.V, self.sid = ds.J[self.ev_idx], ds.V[self.ev_idx], ds.sid[self.ev_idx]
        self.alpha = alpha

    def _tag(self, ev=False):
        return "ev" if ev else "fit"

    def err(self, layout, gran):
        ix = FT.col_index(layout, gran)
        pred = self.gm.predict(self.Zev, ix)
        e = T.frame_err_px(pred, self.J, self.V)
        return float(T.subject_equal_error(e, self.sid)[0])


def value_curve(S, kind):
    """单区价值：只用该区读数时的误差（越低越值钱）。"""
    return np.array([S.err([r], [kind]) for r in range(M.NRG)])


def greedy_layout(S, kind, k):
    lay, cur = [], np.inf
    for _ in range(k):
        best = None
        for r in range(M.NRG):
            if r in lay:
                continue
            e = S.err(lay + [r], [kind] * (len(lay) + 1))
            if best is None or e < best[0]:
                best = (e, r)
        lay.append(best[1])
        cur = best[0]
    return lay, cur


def joint_layout(S, kind, k, seed=0, rounds=6):
    """单粒度下的受限联合优化：从贪心出发做换区局部搜索。"""
    rng = np.random.RandomState(seed)
    lay, cur = greedy_layout(S, kind, k)
    for _ in range(rounds):
        best = None
        pool = [r for r in range(M.NRG) if r not in lay]
        cand = rng.choice(pool, size=min(len(pool), 18), replace=False)
        for i in range(len(lay)):
            for r in cand:
                nl = list(lay)
                nl[i] = int(r)
                if len(set(nl)) != len(nl):
                    continue
                e = S.err(nl, [kind] * k)
                if best is None or e < best[0]:
                    best = (e, nl)
        if best is not None and best[0] < cur - 1e-6:
            lay, cur = best[1], best[0]
        else:
            break
    return lay, cur


def run_fold(fold, ks, kinds=GM_KINDS, n_rand=1):
    ds = CM.dataset()
    tr, te = CM.outer(ds, fold)
    dtr, dva, val_s, _ = CM.design_split(ds, tr, 0.25, 2026)
    prep_d = CM.prep_fit(ds, dtr, fold, "design_train")
    alpha, _ = T.strict_alpha(ds, dtr, fold, "region_mean",
                              CM.energy_layout(prep_d, 8), masked=True)
    D = Side(ds, dtr, dva, prep_d, alpha)                 # 设计侧
    prep_o = CM.prep_fit(ds, tr, fold, "outer_train")
    E = Side(ds, tr, te, prep_o, alpha)                   # 评价侧

    vals = {k: value_curve(D, k) for k in kinds}
    out = {"fold": fold, "alpha": alpha, "design_val_subjects": val_s,
           "single_region": {k: v.tolist() for k, v in vals.items()},
           "spearman": {}, "topk_overlap": {}, "layouts": {}, "transfer": {}}
    for i, x in enumerate(kinds):
        for y in kinds[i + 1:]:
            out["spearman"]["%s|%s" % (x, y)] = _spearman(vals[x], vals[y])
            for k in ks:
                out["topk_overlap"]["%s|%s|k%d" % (x, y, k)] = _overlap(vals[x], vals[y], k)

    for kind in kinds:
        for k in ks:
            lay_v = np.argsort(vals[kind])[:k].tolist()
            lay_g, e_g = greedy_layout(D, kind, k)
            lay_j, e_j = joint_layout(D, kind, k)
            out["layouts"]["%s|k%d" % (kind, k)] = {
                "value": lay_v, "greedy": lay_g, "joint": lay_j,
                "design_err": {"value": D.err(lay_v, [kind] * k),
                               "greedy": e_g, "joint": e_j}}
            # 迁移矩阵：X 选出的布局，用 Y 的测量评价
            for y in kinds:
                for nm, lay in (("value", lay_v), ("greedy", lay_g), ("joint", lay_j)):
                    out["transfer"]["%s>%s|k%d|%s" % (kind, y, k, nm)] = E.err(
                        lay, [y] * k)
    print("[fold %d] rho(region_mean,sub2x2)=%.3f  rho(full,region_mean)=%.3f"
          % (fold, out["spearman"]["region_mean|sub2x2"],
             out["spearman"].get("region_mean|full", float("nan"))), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--ks", default="4,8,12")
    ap.add_argument("--kinds", default=",".join(GM_KINDS))
    ap.add_argument("--out", default="R77C_TRANSFER.json")
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    ks = [int(x) for x in a.ks.split(",")]
    kinds = a.kinds.split(",")
    cells = [run_fold(f, ks, kinds) for f in folds]

    def agg(d):
        out = {}
        keys = sorted({k for c in d for k in c})
        for key in keys:
            arr = np.array([c[key] for c in d if key in c], float)
            out[key] = {"mean": float(arr.mean()),
                        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}
        return out

    sp = agg([{k: c["spearman"][k] for k in c["spearman"]} for c in cells])
    ov = agg([{k: c["topk_overlap"][k] for k in c["topk_overlap"]} for c in cells])
    tr_ = agg([{k: c["transfer"][k] for k in c["transfer"]} for c in cells])

    # 迁移惩罚：用 Y 自身布局作基准（同 k、同 Y 测量、同解码器）
    verdict = {}
    for x in kinds:
        for y in kinds:
            if x == y:
                continue
            for k in ks:
                for nm in ("value", "greedy", "joint"):
                    base = tr_.get("%s>%s|k%d|joint" % (y, y, k))
                    cur = tr_.get("%s>%s|k%d|%s" % (x, y, k, nm))
                    if not base or not cur or base["mean"] <= 0:
                        continue
                    gap = (cur["mean"] - base["mean"]) / base["mean"]
                    verdict["%s->%s|k%d|%s" % (x, y, k, nm)] = {
                        "px": cur["mean"], "gap_pct": 100 * gap,
                        "band": ("可迁移(<1%)" if abs(gap) < 0.01 else
                                 ("次优" if gap > 0 else "反超"))}
    CM.save_json({"version": "r77c-transfer-v1", "source": "xn",
                  "note": ("单区价值 / 排序 / 贪心 / 联合布局全部只用外层训练折内的"
                           "主体隔离设计集；外层测试集只在冻结后评价一次"),
                  "kinds": kinds, "ks": ks, "spearman": sp, "topk_overlap": ov,
                  "transfer": tr_, "verdict": verdict, "cells": cells}, a.out)
    print("\n排序一致性（设计侧，跨折均值）")
    for k, v in sp.items():
        print("  rho(%s) = %.3f" % (k, v["mean"]))
    print("\n迁移惩罚（相对同粒度 joint 布局，外层测试）")
    for k, v in list(verdict.items()):
        print("  %-34s %6.2f px  %+6.2f%%  %s" % (k, v["px"], v["gap_pct"], v["band"]))


if __name__ == "__main__":
    main()

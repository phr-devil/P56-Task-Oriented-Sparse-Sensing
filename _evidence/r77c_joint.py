# -*- coding: utf-8 -*-
"""R77-C · §3 测量粒度 × 布局联合优化（JAGO）。

问题
----
    min_{S, q}  R_0(S, q)      s.t.  sum_i c_i(q_i) <= B

`S` 是区域集合，`q_i` 是第 i 区粒度（region_mean=1 / region_stats=3 /
sub2x2=4 个标量读数）。R77-B 已证：固定区域数不能描述资源，单区价值之和也
不能预测整布局性能，所以必须**联合**搜索。

算法 JAGO（Joint grAnularity-layout Greedy + local search Optimization）
----------------------------------------------------------------------
1. 三个起点：能量序、空间均匀、随机（统一先给 region_mean）。
2. 构造：每一步在"未选区域 × 三种粒度"与"已选区域粒度升级"里取
   best-improvement，直到预算不允许或不再改进。
3. 局部搜索：六算子轮流——加区、删区、换区、升粒度、降粒度、区间重分配；
   预算可行、严格改进才接受，直到无改进或评估预算用尽。
4. 多起点取最优。

评分内核用 `r77c_fast.GramModel`：候选打分 = 该候选列子集上的精确
masked Ridge（与 `r77_train.Ridge(masked=True)` 逐位等价，误差 6e-8）。
因此"上千次候选评估"是精确拟合，不是代理模型。

设计侧 / 评价侧分离
------------------
所有排序、贪心、局部搜索只用外层训练折内部的主体隔离设计集（25% 主体）。
冻结的 (S,q) 才在外层测试集上评价，且解码器在**全部**外层训练折上重拟合。
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r77_measure as M            # noqa: E402
import r77c_common as CM           # noqa: E402
import r77c_fast as FT             # noqa: E402

LOW = ("region_mean", "region_stats", "sub2x2")     # 成本 1 / 3 / 4
UP = {"region_mean": "region_stats", "region_stats": "sub2x2", "sub2x2": None}
DOWN = {"sub2x2": "region_stats", "region_stats": "region_mean", "region_mean": None}


class Problem:
    """设计侧目标：精确 masked Ridge 的设计验证误差（主体等权，px）。"""

    def __init__(self, gm, Za_va, J_va, V_va, sid_va, budget=12):
        self.gm = gm
        self.Zva = Za_va
        self.Jva, self.Vva, self.sid = J_va, V_va, sid_va
        self.B = int(budget)
        self.cache = {}
        self.calls = 0

    def cost(self, gran):
        return int(sum(M.PER_READOUT[g] for g in gran))

    def score(self, layout, gran):
        key = (tuple(int(r) for r in layout), tuple(gran))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        c = self.cost(gran)
        if c > self.B or len(layout) == 0:
            self.cache[key] = (np.inf, c)
            return self.cache[key]
        self.calls += 1
        import r77_train as T          # 延迟导入：搜索/评分路径不依赖 torch
        ix = FT.col_index(key[0], key[1])
        pred = self.gm.predict(self.Zva, ix)
        e = T.frame_err_px(pred, self.Jva, self.Vva)
        err = T.subject_equal_error(e, self.sid)[0]
        self.cache[key] = (float(err), c)
        return self.cache[key]


# ------------------------------------------------------------------ 基线
def m_energy(P, prep, budget):
    k = min(budget, M.NRG)
    return CM.energy_layout(prep, k), ["region_mean"] * k


def m_uniform(P, prep, budget):
    k = min(budget, M.NRG)
    return CM.uniform_layout(k), ["region_mean"] * k


def m_random(P, prep, budget, rng):
    k = min(budget, M.NRG)
    return CM.random_layout(k, rng), ["region_mean"] * k


def m_greedy_fixed(P, prep, budget, rng=None):
    """固定粒度（region_mean）任务导向贪心：每次加一个最能降误差的区。"""
    lay, gran = [], []
    while len(lay) < min(budget, M.NRG):
        best = None
        for r in range(M.NRG):
            if r in lay:
                continue
            e, _ = P.score(lay + [r], gran + ["region_mean"])
            if best is None or e < best[0]:
                best = (e, r)
        if best is None:
            break
        lay.append(best[1])
        gran.append("region_mean")
    return lay, gran


# ------------------------------------------------------------------ 联合算子
def _best_add(P, lay, gran):
    best = None
    for r in range(M.NRG):
        if r in lay:
            continue
        for g in LOW:
            if P.cost(gran + [g]) > P.B:
                continue
            e, _ = P.score(lay + [r], gran + [g])
            if best is None or e < best[0]:
                best = (e, lay + [r], gran + [g])
    return best


def _best_upgrade(P, lay, gran):
    best = None
    for i, g in enumerate(gran):
        ng = list(gran)
        ng[i] = UP[g]
        if ng[i] is None or P.cost(ng) > P.B:
            continue
        e, _ = P.score(lay, ng)
        if best is None or e < best[0]:
            best = (e, list(lay), ng)
    return best


def _best_downgrade(P, lay, gran):
    best = None
    for i, g in enumerate(gran):
        ng = list(gran)
        ng[i] = DOWN[g]
        if ng[i] is None:
            continue
        e, _ = P.score(lay, ng)
        if best is None or e < best[0]:
            best = (e, list(lay), ng)
    return best


def _best_remove(P, lay, gran):
    best = None
    for i in range(len(lay)):
        nl = lay[:i] + lay[i + 1:]
        ng = gran[:i] + gran[i + 1:]
        if not nl:
            continue
        e, _ = P.score(nl, ng)
        if best is None or e < best[0]:
            best = (e, nl, ng)
    return best


def _best_swap(P, lay, gran, rng, cap=16):
    pool = [r for r in range(M.NRG) if r not in lay]
    if not pool:
        return None
    best = None
    out_idx = rng.choice(len(lay), size=min(len(lay), 5), replace=False)
    cand = rng.choice(pool, size=min(len(pool), cap), replace=False)
    for i in out_idx:
        for r in cand:
            nl = list(lay)
            nl[i] = int(r)
            if len(set(nl)) != len(nl):
                continue
            e, _ = P.score(nl, gran)
            if best is None or e < best[0]:
                best = (e, nl, list(gran))
    return best


def _best_realloc(P, lay, gran):
    """区间粒度重分配：i 降级、j 升级，保持预算。"""
    best = None
    for i, gi in enumerate(gran):
        di = DOWN[gi]
        if di is None:
            continue
        for j, gj in enumerate(gran):
            if i == j:
                continue
            uj = UP[gj]
            if uj is None:
                continue
            ng = list(gran)
            ng[i] = di
            ng[j] = uj
            if P.cost(ng) > P.B:
                continue
            e, _ = P.score(lay, ng)
            if best is None or e < best[0]:
                best = (e, list(lay), ng)
    return best


def m_jago(P, prep, budget, seed=0, max_calls=1200, restarts=3):
    rng = np.random.RandomState(seed)
    starts = [m_energy(P, prep, budget)[0],
              CM.uniform_layout(min(budget, M.NRG)),
              CM.random_layout(min(budget, M.NRG), rng)]
    best_all = None
    for s in starts[:restarts]:
        lay = list(s)
        gran = ["region_mean"] * len(lay)
        cur = P.score(lay, gran)[0]
        while P.calls < max_calls:
            cand = [x for x in (_best_add(P, lay, gran), _best_upgrade(P, lay, gran))
                    if x is not None]
            if not cand:
                break
            e, nl, ng = min(cand, key=lambda t: t[0])
            if e < cur - 1e-6:
                lay, gran, cur = nl, ng, e
            else:
                break
        improved = True
        while improved and P.calls < max_calls:
            improved = False
            ops = [_best_add, _best_upgrade, _best_downgrade, _best_remove, _best_realloc,
                   lambda p, l, g: _best_swap(p, l, g, rng)]
            for oi in rng.permutation(len(ops)):
                if P.calls >= max_calls:
                    break
                r = ops[oi](P, lay, gran)
                if r is None:
                    continue
                e, nl, ng = r
                if e < cur - 1e-6 and nl:
                    lay, gran, cur = nl, ng, e
                    improved = True
                    break
        if best_all is None or cur < best_all[0]:
            best_all = (cur, list(lay), list(gran))
    return best_all[1], best_all[2]


def m_plain_ls(P, prep, budget, seed=0, max_calls=1200):
    """等评估预算的普通局部搜索：只换区，粒度固定 region_mean。"""
    rng = np.random.RandomState(seed)
    lay = CM.energy_layout(prep, min(budget, M.NRG))
    gran = ["region_mean"] * len(lay)
    cur = P.score(lay, gran)[0]
    improved = True
    while improved and P.calls < max_calls:
        improved = False
        r = _best_swap(P, lay, gran, rng)
        if r is not None and r[0] < cur - 1e-6:
            lay, gran, cur = r[1], r[2], r[0]
            improved = True
    return lay, gran


def m_random_search(P, prep, budget, seed=0, max_calls=1200):
    """等评估预算的随机搜索：随机预算可行 (S,q)，取最好。"""
    rng = np.random.RandomState(seed)
    best = None
    while P.calls < max_calls:
        k = int(rng.randint(max(1, budget // 4), budget + 1))
        lay = CM.random_layout(min(k, M.NRG), rng)
        gran = [LOW[int(rng.randint(3))] for _ in lay]
        if P.cost(gran) > P.B:
            gran = ["region_mean"] * len(lay)
        e, _ = P.score(lay, gran)
        if best is None or e < best[0]:
            best = (e, lay, gran)
    return best[1], best[2]


METHODS = ("energy", "uniform", "random", "greedy_fixed", "plain_ls",
           "random_search", "jago")


def run_fold(fold, budgets, seed=0, max_calls=1200, n_rand=5):
    ds = CM.dataset()
    tr, te = CM.outer(ds, fold)
    dtr, dva, val_s, _ = CM.design_split(ds, tr, 0.25, 2026)
    prep_d = CM.prep_fit(ds, dtr, fold, "design_train")
    btr = CM.bank_arrays(CM.feat_bank(ds, dtr, prep_d, CM.GRAN, "r77c_d_f%d" % fold))
    bva = CM.bank_arrays(CM.feat_bank(ds, dva, prep_d, CM.GRAN, "r77c_v_f%d" % fold))
    Ytr = CM.targets(ds, dtr, CM.prior_of(ds, dtr))
    lay8 = CM.energy_layout(prep_d, 8)
    import r77_train as T              # 延迟导入：只有完整实验路径需要 torch
    alpha, atab = T.strict_alpha(ds, dtr, fold, "region_mean", lay8, masked=True)

    gm_d = FT.GramModel(FT.wide(btr), Ytr, ds.V[dtr], alpha=alpha)
    Zva = FT.wide(bva)

    prep_o = CM.prep_fit(ds, tr, fold, "outer_train")
    bo_tr = CM.bank_arrays(CM.feat_bank(ds, tr, prep_o, CM.GRAN, "r77c_ot_f%d" % fold))
    bo_te = CM.bank_arrays(CM.feat_bank(ds, te, prep_o, CM.GRAN, "r77c_oe_f%d" % fold))
    Yo = CM.targets(ds, tr, CM.prior_of(ds, tr))
    gm_o = FT.GramModel(FT.wide(bo_tr), Yo, ds.V[tr], alpha=alpha)
    Zte = FT.wide(bo_te)
    zi = CM.zero_info_error(ds, tr, te)[0]

    def outer_eval(lay, gran):
        import r77_train as T          # 延迟导入
        ix = FT.col_index(lay, gran)
        pred = gm_o.predict(Zte, ix)
        e = T.frame_err_px(pred, ds.J[te], ds.V[te])
        return T.subject_equal_error(e, ds.sid[te])

    out = {"fold": fold, "alpha": alpha, "alpha_table": atab,
           "zero_info_px": zi, "design_val_subjects": val_s, "budgets": {}}
    for B in budgets:
        P = Problem(gm_d, Zva, ds.J[dva], ds.V[dva], ds.sid[dva], budget=B)
        sel = {"energy": m_energy(P, prep_d, B),
               "uniform": m_uniform(P, prep_d, B)}
        g0 = P.calls
        sel["greedy_fixed"] = m_greedy_fixed(P, prep_d, B)
        calls_greedy = P.calls - g0
        rs = [m_random(P, prep_d, B, np.random.RandomState(100 + s)) for s in range(n_rand)]
        sel["random"] = rs[0]
        c0 = P.calls
        sel["plain_ls"] = m_plain_ls(P, prep_d, B, seed=seed, max_calls=c0 + max_calls)
        calls_ls = P.calls - c0
        c1 = P.calls
        sel["random_search"] = m_random_search(P, prep_d, B, seed=seed, max_calls=c1 + max_calls)
        calls_rs = P.calls - c1
        c2 = P.calls
        sel["jago"] = m_jago(P, prep_d, B, seed=seed, max_calls=c2 + max_calls)
        calls_jago = P.calls - c2

        rows = {}
        for name, (lay, gran) in sel.items():
            err_d, _c = P.score(lay, gran)
            err_te, by_s = outer_eval(lay, gran)
            rows[name] = {"layout": [int(x) for x in lay], "gran": list(gran),
                          "design_err_px": float(err_d), "test_err_px": float(err_te),
                          "gain_vs_zero": float(zi - err_te), "by_subject": by_s,
                          "cost": CM.cost_of(lay, gran), "k": len(lay),
                          "gran_mix": {g: list(gran).count(g) for g in set(gran)}}
        rr = [float(outer_eval(lay, gran)[0]) for lay, gran in rs]
        rows["random"]["draws_px"] = rr
        rows["random"]["draws_mean"] = float(np.mean(rr))
        rows["random"]["draws_sd"] = float(np.std(rr, ddof=1)) if len(rr) > 1 else 0.0
        out["budgets"][str(B)] = {"rows": rows,
                                  "calls": {"greedy_fixed": int(calls_greedy),
                                            "plain_ls": int(calls_ls),
                                            "random_search": int(calls_rs),
                                            "jago": int(calls_jago),
                                            "jago_incl_construction": int(calls_jago),
                                            "total": int(P.calls)}}
        print("[fold %d B=%d] %s" % (fold, B, "  ".join(
            "%s=%.2f" % (k, v["test_err_px"]) for k, v in rows.items())), flush=True)
    del gm_d, gm_o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--budgets", default="12,24")
    ap.add_argument("--max-calls", type=int, default=6000)
    ap.add_argument("--n-rand", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="R77C_JOINT.json")
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    budgets = [int(x) for x in a.budgets.split(",")]
    t0 = time.time()
    cells = []
    for f in folds:
        cells.append(run_fold(f, budgets, seed=a.seed, max_calls=a.max_calls,
                              n_rand=a.n_rand))
        print("  fold %d done %.0fs" % (f, time.time() - t0), flush=True)

    summ = {}
    for B in budgets:
        per = {}
        for name in METHODS:
            vals, gains, costs, ks, mixes, lay = [], [], [], [], [], []
            for c in cells:
                r = c["budgets"][str(B)]["rows"][name]
                vals.append(r["test_err_px"])
                gains.append(r["gain_vs_zero"])
                costs.append(r["cost"]["scalars"])
                ks.append(r["k"])
                mixes.append(r["gran_mix"])
                lay.append(r["layout"])
            per[name] = {"err_px": {"mean": float(np.mean(vals)),
                                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                    "per_fold": vals},
                         "gain_vs_zero": float(np.mean(gains)),
                         "scalars": float(np.mean(costs)), "k": float(np.mean(ks)),
                         "gran_mix": mixes[0] if mixes else {},
                         "layout_fold0": lay[0] if lay else []}
        summ[str(B)] = per
    CM.save_json({"version": "r77c-joint-v1", "source": "xn",
                  "note": ("设计侧：外层训练折内主体隔离设计集（25% 主体）；"
                           "评价侧：外层测试集；解码器：逐关节 masked Ridge，"
                           "α 在参考配置上一次固定；评分为精确列子集 Gram 解"),
                  "budgets": budgets, "max_calls": a.max_calls,
                  "summary": summ, "cells": cells}, a.out)
    for B in budgets:
        print("\n=== B=%d 外层测试（主体等权 px）===" % B)
        for name in METHODS:
            s = summ[str(B)][name]
            print("  %-14s %.2f ± %.2f  gain +%.2f  scalars=%.1f k=%.1f %s"
                  % (name, s["err_px"]["mean"], s["err_px"]["sd"], s["gain_vs_zero"],
                     s["scalars"], s["k"], s["gran_mix"]))
    print("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()

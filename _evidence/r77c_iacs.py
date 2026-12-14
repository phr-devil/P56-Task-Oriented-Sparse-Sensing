# -*- coding: utf-8 -*-
"""R77-C · §4 交互感知约束鲁棒测量设计（IACS）。

问题
----
    min_{S,q} max_{h in H} R_h(S,q)
    s.t.  R_0(S,q) <= R_0(S_nom,q_nom) + eps,   sum_i c_i(q_i) <= B

`R_0` 名义误差，`R_h` 扰动条件 h 下的误差。名义参考布局、容差 `eps`、扰动
集合 `H` 都在**看外层测试结果之前**固定。

方法对照
--------
- `nominal_opt`  : 只优化 R_0（即 JAGO 的解），不看扰动。
- `robust_greedy`: 直接对 max_h R_h 做贪心构造（普通约束鲁棒搜索）。
- `robust_ls`    : 从 nominal_opt 出发，对 max_h R_h 做换区局部搜索。
- `random_search`: 同评估预算随机采样，取最坏风险最小者。
- `iacs`         : 交互感知 —— 先用少量真实单区扰动探针估计**逐区脆弱度**，
                   用加性风险代理给候选排序，只把排名靠前的候选升级为
                   真实联合风险评估（自适应评估分配）。
                   代理保真度当场检验；若不达标就退回真实风险驱动搜索。

纪律
----
- 扰动是**逐区**预先分配的（`r77c_pert.region_plan`），所有候选面对同一
  扰动实例；不随布局大小重抽。
- 解码器一律在**干净**设计训练集上拟合，再在扰动后的设计验证集上评估
  ——这是"训练时不知道扰动、部署时遇到扰动"的真实设定。
- 冻结局在外层测试集、且在**未参与优化**的扰动条件上评价。
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r77_measure as M            # noqa: E402
import r77_train as T              # noqa: E402
import r77c_common as CM           # noqa: E402
import r77c_fast as FT             # noqa: E402
import r77c_pert as PT             # noqa: E402
import r77c_joint as JT            # noqa: E402

H_OPT = ("shift_common_unknown", "loss_unknown", "noise_l", "stuck", "multi_fail")
H_TEST = ("shift_zeromean_unknown", "drift", "noise_s", "shift_common_known")
EPS = 0.30          # px，名义非劣容差（预先固定，不看外层结果）


class Risk:
    """把干净模型 + 各扰动库的验证特征打包成风险函数。"""

    def __init__(self, gm, zas, J, V, sid, budget=12):
        self.gm = gm
        self.zas = zas             # {cond: Za (nva,576)}
        self.J, self.V, self.sid = J, V, sid
        self.B = int(budget)
        self.cache = {}
        self.calls = 0

    def cost(self, gran):
        return int(sum(M.PER_READOUT[g] for g in gran))

    def r(self, layout, gran):
        key = (tuple(int(x) for x in layout), tuple(gran))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        c = self.cost(gran)
        if c > self.B or not layout:
            self.cache[key] = None
            return None
        self.calls += 1
        ix = FT.col_index(key[0], key[1])
        per = {}
        for cond, Za in self.zas.items():
            pred = self.gm.predict(Za, ix)
            e = T.frame_err_px(pred, self.J, self.V)
            per[cond] = float(T.subject_equal_error(e, self.sid)[0])
        self.cache[key] = per
        return per


def _risk_tuple(R, layout, gran):
    per = R.r(layout, gran)
    if not isinstance(per, dict):
        return np.inf, np.inf, np.inf
    nom = per["normal"]
    hs = [v for k, v in per.items() if k != "normal"]
    return nom, float(np.mean(hs)), float(np.max(hs))


def m_robust_greedy(R, prep, budget):
    lay, gran = [], []
    cur = np.inf
    while len(lay) < min(budget, M.NRG):
        best = None
        for r in range(M.NRG):
            if r in lay:
                continue
            nl, ng = lay + [r], gran + ["region_mean"]
            nom, mean_h, worst = _risk_tuple(R, nl, ng)
            if best is None or worst < best[0]:
                best = (worst, r)
        if best is None:
            break
        lay.append(best[1])
        gran.append("region_mean")
        cur = best[0]
    return lay, gran


def m_robust_ls(R, prep, budget, start, seed=0, max_calls=300):
    rng = np.random.RandomState(seed)
    lay, gran = list(start[0]), list(start[1])
    cur = _risk_tuple(R, lay, gran)[2]
    improved = True
    while improved and R.calls < max_calls:
        improved = False
        best = None
        pool = [r for r in range(M.NRG) if r not in lay]
        cand = rng.choice(pool, size=min(len(pool), 20), replace=False) if pool else []
        for i in range(len(lay)):
            for r in cand:
                nl = list(lay)
                nl[i] = int(r)
                if len(set(nl)) != len(nl):
                    continue
                w = _risk_tuple(R, nl, gran)[2]
                if best is None or w < best[0]:
                    best = (w, nl, list(gran))
        if best is not None and best[0] < cur - 1e-9:
            lay, gran, cur = best[1], best[2], best[0]
            improved = True
    return lay, gran


def m_random(R, prep, budget, seed=0, max_calls=300):
    rng = np.random.RandomState(seed)
    best = None
    while R.calls < max_calls:
        k = int(rng.randint(max(1, budget // 3), budget + 1))
        lay = CM.random_layout(min(k, M.NRG), rng)
        gran = ["region_mean"] * len(lay)
        w = _risk_tuple(R, lay, gran)[2]
        if best is None or w < best[0]:
            best = (w, lay, gran)
    return best[1], best[2]


def m_iacs(R, prep, budget, nominal, seed=0, max_calls=340, n_probe=24,
           n_check=30, top_m=8):
    """交互感知：逐区脆弱度探针 → 加性代理排序 → 自适应真实评估。"""
    rng = np.random.RandomState(seed)
    # --- 1. 单区探针（真实联合扰动，区只是"单区布局"）
    cand = CM.energy_layout(prep, min(n_probe, M.NRG))
    vul = {}
    for r in cand:
        nom_r, _mh, worst_r = _risk_tuple(R, [r], ["region_mean"])
        vul[r] = max(0.0, worst_r - nom_r)
    vbar = float(np.mean(list(vul.values()))) if vul else 0.0
    vul_full = {r: vul.get(r, vbar) for r in range(M.NRG)}

    # --- 2. 代理保真度检查（代理 vs 真实最坏风险）
    probes = []
    for _ in range(n_check):
        k = int(rng.randint(max(1, budget // 4), budget + 1))
        lay = CM.random_layout(min(k, M.NRG), rng)
        gran = ["region_mean"] * len(lay)
        probes.append((lay, gran))
    proxy_s, real_s = [], []
    for lay, gran in probes:
        nom, _mh, worst = _risk_tuple(R, lay, gran)
        proxy_s.append(nom + sum(vul_full[r] for r in lay))
        real_s.append(worst)
    proxy_s, real_s = np.array(proxy_s), np.array(real_s)
    rho = _spearman(proxy_s, real_s)
    use_proxy = rho is not None and rho > 0.5

    def score(lay, gran):
        if not use_proxy:
            return _risk_tuple(R, lay, gran)[2]
        nom = _risk_tuple(R, lay, gran)[0]
        return nom + sum(vul_full[r] for r in lay)

    # --- 3. 代理/真实混合局部搜索
    lay, gran = list(nominal[0]), list(nominal[1])
    cur = score(lay, gran)
    promoted = 0
    improved = True
    while improved and R.calls < max_calls:
        improved = False
        pool = [r for r in range(M.NRG) if r not in lay]
        cands = []
        cpool = rng.choice(pool, size=min(len(pool), 16), replace=False) if pool else []
        for i in range(len(lay)):
            for r in cpool:
                nl = list(lay)
                nl[i] = int(r)
                if len(set(nl)) != len(nl):
                    continue
                cands.append((score(nl, gran), nl, list(gran)))
        for i, g in enumerate(gran):
            for up in (JT.UP[g], JT.DOWN[g]):
                if up is None:
                    continue
                ng = list(gran)
                ng[i] = up
                if R.cost(ng) > R.B:
                    continue
                cands.append((score(lay, ng), list(lay), ng))
        if not cands:
            break
        cands.sort(key=lambda t: t[0])
        # 自适应：只把代理最优的前 top_m 个升级为真实风险评估
        picked = None
        for _s, nl, ng in cands[:top_m]:
            w = _risk_tuple(R, nl, ng)[2]
            promoted += 1
            if picked is None or w < picked[0]:
                picked = (w, nl, ng)
        if picked is not None and picked[0] < _risk_tuple(R, lay, gran)[2] - 1e-9:
            lay, gran = picked[1], picked[2]
            cur = score(lay, gran)
            improved = True
    return lay, gran, {"proxy_spearman": rho, "used_proxy": bool(use_proxy),
                       "probes": n_probe, "promoted": promoted,
                       "vul_mean": float(np.mean(list(vul.values())))}


def _spearman(a, b):
    if len(a) < 3:
        return None
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else None


def run_fold(fold, budget=12, seed=0, max_calls=300):
    ds = CM.dataset()
    tr, te = CM.outer(ds, fold)
    dtr, dva, val_s, _ = CM.design_split(ds, tr, 0.25, 2026)
    prep_d = CM.prep_fit(ds, dtr, fold, "design_train")
    btr = CM.bank_arrays(CM.feat_bank(ds, dtr, prep_d, CM.GRAN, "r77c_d_f%d" % fold))
    bva = CM.bank_arrays(CM.feat_bank(ds, dva, prep_d, CM.GRAN, "r77c_v_f%d" % fold))
    Ytr = CM.targets(ds, dtr, CM.prior_of(ds, dtr))
    alpha, _ = T.strict_alpha(ds, dtr, fold, "region_mean", CM.energy_layout(prep_d, 8),
                              masked=True)
    gm_d = FT.GramModel(FT.wide(btr), Ytr, ds.V[dtr], alpha=alpha)
    xn_dva = prep_d.apply_idx(ds.P, dva)
    fill = float(prep_d.x0)

    zas_d = {"normal": FT.wide(bva)}
    for c in H_OPT:
        bk, _mk, _pl = PT.build_bank(xn_dva, c, seed=11, fill=fill, grans=FT.ORDER)
        zas_d[c] = FT.wide(bk)
    R_d = Risk(gm_d, zas_d, ds.J[dva], ds.V[dva], ds.sid[dva], budget=budget)

    # 名义参考布局（固定：能量序 + region_mean），容差在其上定义
    nom_ref = (CM.energy_layout(prep_d, min(budget, M.NRG)),
               ["region_mean"] * min(budget, M.NRG))
    R0_ref = _risk_tuple(R_d, *nom_ref)[0]

    # --- 各方法（设计侧）
    outs = {}
    nom_opt = JT.m_jago(_JointWrap(R_d), prep_d, budget, seed=seed, max_calls=200)
    outs["nominal_opt"] = nom_opt
    c_g = R_d.calls
    outs["robust_greedy"] = m_robust_greedy(R_d, prep_d, budget)
    c_l = R_d.calls
    outs["robust_ls"] = m_robust_ls(R_d, prep_d, budget, nom_opt, seed=seed,
                                    max_calls=c_l + max_calls)
    c_r = R_d.calls
    outs["random_search"] = m_random(R_d, prep_d, budget, seed=seed,
                                     max_calls=c_r + max_calls)
    c_i = R_d.calls
    lay_i, gran_i, meta_i = m_iacs(R_d, prep_d, budget, nom_opt, seed=seed,
                                   max_calls=c_i + max_calls)
    outs["iacs"] = (lay_i, gran_i)

    # --- 外层测试评价（干净 + 优化扰动 + 未参与优化的扰动）
    prep_o = CM.prep_fit(ds, tr, fold, "outer_train")
    bo_tr = CM.bank_arrays(CM.feat_bank(ds, tr, prep_o, CM.GRAN, "r77c_ot_f%d" % fold))
    bo_te = CM.bank_arrays(CM.feat_bank(ds, te, prep_o, CM.GRAN, "r77c_oe_f%d" % fold))
    Yo = CM.targets(ds, tr, CM.prior_of(ds, tr))
    gm_o = FT.GramModel(FT.wide(bo_tr), Yo, ds.V[tr], alpha=alpha)
    xn_te = prep_o.apply_idx(ds.P, te)
    zas_o = {"normal": FT.wide(bo_te)}
    for c in tuple(H_OPT) + tuple(H_TEST):
        if c in zas_o:
            continue
        bk, _mk, _pl = PT.build_bank(xn_te, c, seed=21, fill=float(prep_o.x0), grans=FT.ORDER)
        zas_o[c] = FT.wide(bk)
    R_o = Risk(gm_o, zas_o, ds.J[te], ds.V[te], ds.sid[te], budget=budget)

    rows = {}
    for name, (lay, gran) in outs.items():
        per = R_o.r(lay, gran)
        if per is None:
            print("  !! %s infeasible: k=%d cost=%d B=%d gran=%s"
                  % (name, len(lay), R_o.cost(gran), R_o.B, sorted(set(gran))), flush=True)
            per = {c: float("nan") for c in R_o.zas}
        nom = per["normal"]
        opt_h = [per[c] for c in H_OPT]
        tst_h = [per[c] for c in H_TEST]
        rows[name] = {"layout": [int(x) for x in lay], "gran": list(gran),
                      "nominal_px": float(nom),
                      "opt_mean_damage": float(np.mean(opt_h) - nom),
                      "opt_worst_damage": float(np.max(opt_h) - nom),
                      "test_mean_damage": float(np.mean(tst_h) - nom),
                      "test_worst_damage": float(np.max(tst_h) - nom),
                      "constraint_slack": float(R0_ref - nom),
                      "constraint_ok": bool(nom <= R0_ref + EPS),
                      "by_cond": {c: float(v) for c, v in per.items()},
                      "cost": CM.cost_of(lay, gran), "k": len(lay)}
    return {"fold": fold, "alpha": alpha, "R0_ref": float(R0_ref), "eps": EPS,
            "H_opt": list(H_OPT), "H_test": list(H_TEST),
            "design_val_subjects": val_s, "rows": rows,
            "iacs_meta": meta_i,
            "design_calls": {"greedy": int(c_g), "robust_ls": int(c_l - c_g),
                             "random_search": int(c_r - c_l),
                             "iacs": int(R_d.calls - c_i), "total": int(R_d.calls)}}


class _JointWrap:
    """把 Risk 包装成 r77c_joint.Problem 的接口（只用 normal 条件打分）。"""

    def __init__(self, R):
        self.R = R
        self.B = R.B
        self.cache = {}
        self.calls = 0

    def cost(self, gran):
        return self.R.cost(gran)

    def score(self, layout, gran):
        key = (tuple(int(x) for x in layout), tuple(gran))
        if key in self.cache:
            return self.cache[key]
        per = self.R.r(layout, gran)
        val = (per["normal"], self.R.cost(gran)) if isinstance(per, dict) else (np.inf, 0)
        self.cache[key] = val
        return val


METHODS = ("nominal_opt", "robust_greedy", "robust_ls", "random_search", "iacs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--max-calls", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="R77C_IACS.json")
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    t0 = time.time()
    cells = []
    for f in folds:
        cells.append(run_fold(f, a.budget, a.seed, a.max_calls))
        print("[fold %d] R0_ref=%.2f  %s" % (
            f, cells[-1]["R0_ref"],
            "  ".join("%s=%.2f/+%.2f" % (k, v["nominal_px"], v["opt_worst_damage"])
                      for k, v in cells[-1]["rows"].items())), flush=True)

    summ = {}
    for name in METHODS:
        keys = ("nominal_px", "opt_mean_damage", "opt_worst_damage",
                "test_mean_damage", "test_worst_damage", "constraint_slack")
        per = {k: [c["rows"][name][k] for c in cells] for k in keys}
        summ[name] = {k: {"mean": float(np.mean(v)),
                          "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
                      for k, v in per.items()}
        summ[name]["constraint_ok_frac"] = float(np.mean(
            [c["rows"][name]["constraint_ok"] for c in cells]))
        summ[name]["k"] = float(np.mean([c["rows"][name]["k"] for c in cells]))
        summ[name]["scalars"] = float(np.mean([c["rows"][name]["cost"]["scalars"] for c in cells]))
        summ[name]["layout_fold0"] = cells[0]["rows"][name]["layout"]
    CM.save_json({"version": "r77c-iacs-v1", "source": "xn",
                  "eps_px": EPS, "H_opt": list(H_OPT), "H_test": list(H_TEST),
                  "note": ("H_opt/H_test/eps 在看外层结果前固定；扰动逐区预分配；"
                           "解码器在干净设计训练集拟合，在扰动设计验证集/测试集评估"),
                  "summary": summ, "cells": cells}, a.out)
    print("\n=== B=%d 外层测试（主体等权 px）===" % a.budget)
    for name in METHODS:
        s = summ[name]
        print("  %-14s nom %.2f  opt_worst %+0.2f  test_worst %+0.2f  "
              "test_mean %+0.2f  约束满足 %.0f%%  k=%.1f"
              % (name, s["nominal_px"]["mean"], s["opt_worst_damage"]["mean"],
                 s["test_worst_damage"]["mean"], s["test_mean_damage"]["mean"],
                 100 * s["constraint_ok_frac"], s["k"]))
    print("iacs proxy rho:", [round(c["iacs_meta"]["proxy_spearman"], 3) if c["iacs_meta"]["proxy_spearman"] else None
                              for c in cells])
    print("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()

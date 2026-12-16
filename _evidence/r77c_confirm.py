# -*- coding: utf-8 -*-
"""P56 · 投稿前固定布局复算、主体级条件区间与有限扰动敏感性。

只做三类确定性计算，不重训神经网络、不搜索布局、不改动冻结证据：
  1. 以 `R77C_IACS_V2.json` 记录的每折固定布局 `nominal_opt` / `robust_ls`、
     折划分、外层训练预处理、α 与扰动种子，复用 Gram 内核重解岭回归并预测；
     保存逐折、逐主体、逐条件误差，核对冻结主结果。
  2. 保持外层折结构、主体聚类与方法配对关系，在折内按主体重采样
     （同一组重采样权重同时用于两方法、所有条件），每次重新计算折内风险、
     最坏条件与跨折均值，给出 95% 百分位条件置信区间。
  3. 固定布局/模型/协议，仅追加预先确定的 `stuck` 幅值与随机实例：
       stuck 幅值 ∈ {0.0, 0.8, 1.6, 2.4}（1.6 为原设定）；
       随机实例 seed ∈ {101,102,103,104,105} ×
       {noise_s, noise_l, loss_known, loss_unknown, multi_fail}。
     扰动按区预分配，两布局面对完全相同的实例。

边界：所有区间都是**条件区间**（条件于固定权重/固定折划分/固定评价帧）；
新增扰动只用于固定布局敏感性验证，未参与布局选择、训练或调参，也不代表
经过标定的实体传感器故障强度。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r77c_common as CM            # noqa: E402
import r77c_fast as FT              # noqa: E402
import r77c_pert as PT              # noqa: E402

DEST = os.path.join(HERE, "r62_out")
IACS = os.path.join(DEST, "R77C_IACS_V2.json")
OUT = os.path.join(DEST, "R77C_CONFIRM.json")

METHODS = ("nominal_opt", "robust_ls")
N_BOOT = 10000
BOOT_SEED = 20261215
STUCK_AMPS = (0.0, 0.8, 1.6, 2.4)
SENS_SEEDS = (101, 102, 103, 104, 105)
SENS_CONDS = ("noise_s", "noise_l", "loss_known", "loss_unknown", "multi_fail")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _subject_errors(ds, idx, pred):
    import r77_train as T
    e = T.frame_err_px(pred, ds.J[idx], ds.V[idx])
    val, sm = T.subject_equal_error(e, ds.sid[idx])
    return float(val), {str(int(k)): float(v) for k, v in sorted(sm.items())}


def _pool_subject(ds, idx, pred):
    """主体内所有有限 (帧,关节) 误差的均值 —— 与 subject_equal_error 同源。"""
    return _subject_errors(ds, idx, pred)


def _pred(gm, Za, layout, gran):
    return gm.predict(Za, FT.col_index(layout, gran))


def _ci(v):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return {"lo": float(lo), "hi": float(hi)}


def _boot_metrics(subj):
    """subj[fold][method][cond][sid] -> 配对主体聚类 bootstrap 条件区间。

    每次重采样：每折独立按主体有放回抽 n_f 名（保持折结构），同一份权重
    同时套到两方法和所有条件；折内先求主体等权条件均值，再在集合内取 max，
    损伤 = 最坏 − 名义，最后跨 5 折等权平均；改善率在同一重采样聚合量上算。
    """
    rng = np.random.RandomState(BOOT_SEED)
    folds = sorted(subj, key=int)
    n_boot = N_BOOT
    # 逐折重采样权重：每折一个 (B, n_f)，两方法/条件共用
    E, W = {}, {}
    for f in folds:
        sids = sorted(subj[f]["nominal_opt"]["normal"])
        E[f] = {
            m: {c: np.array([subj[f][m][c][s] for s in sids], float)
                for c in subj[f][m]}
            for m in METHODS
        }
        W[f] = rng.multinomial(len(sids), np.full(len(sids), 1.0 / len(sids)),
                               size=n_boot).astype(float)

    conds = list(subj[folds[0]]["nominal_opt"])
    hopt = [c for c in conds if c not in ("normal", "shift_zeromean_unknown", "drift",
                                          "noise_s", "shift_common_known")]
    htest = [c for c in conds if c in ("shift_zeromean_unknown", "drift", "noise_s",
                                        "shift_common_known")]

    # 逐折、逐方法、逐条件的重采样风险
    risk = {m: {c: [] for c in conds} for m in METHODS}
    for f in folds:
        for m in METHODS:
            for c in conds:
                risk[m][c].append((W[f] @ E[f][m][c]) / len(E[f][m][c]))  # (B,) 主体等权
    # 跨折平均：每折等权
    nom = {}
    for m in METHODS:
        nom[m] = {c: np.mean(risk[m][c], axis=0) for c in conds}

    def fold_mean_of_max(cset):
        """逐折先取集合内 max，再跨折平均 -> (B,)"""
        out = {}
        for m in METHODS:
            per_fold = []
            for i in range(len(folds)):
                stack = np.stack([risk[m][c][i] for c in cset], axis=0)
                per_fold.append(stack.max(0))
            out[m] = np.mean(per_fold, axis=0)
        return out

    w_opt = fold_mean_of_max(hopt)
    w_test = fold_mean_of_max(htest)
    d_opt = {m: w_opt[m] - nom[m]["normal"] for m in METHODS}
    d_test = {m: w_test[m] - nom[m]["normal"] for m in METHODS}

    def pack(base, robust):
        diff = robust - base
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = 100.0 * (1.0 - robust / base)
        return {"base": base, "robust": robust, "diff": diff, "rate": rate}

    metrics = {
        "nominal_diff": nom["robust_ls"]["normal"] - nom["nominal_opt"]["normal"],
        "h_opt_worst_abs": pack(w_opt["nominal_opt"], w_opt["robust_ls"]),
        "h_opt_worst_damage": pack(d_opt["nominal_opt"], d_opt["robust_ls"]),
        "h_test_worst_abs": pack(w_test["nominal_opt"], w_test["robust_ls"]),
        "h_test_worst_damage": pack(d_test["nominal_opt"], d_test["robust_ls"]),
    }
    out = {"n_boot": n_boot, "seed": BOOT_SEED,
           "method": ("outer-fold structure fixed; subjects resampled with replacement "
                      "within each fold (cluster bootstrap); identical weights applied "
                      "to both methods and all conditions; fold risk recomputed, then "
                      "worst condition within H_OPT/H_TEST, then equal-weight 5-fold mean"),
           "conditional_on": ("fixed weights, fixed outer folds, fixed evaluation frames "
                              "(full outer test fold), fixed decoder/alpha/layouts"),
           "metrics": {}}
    for k, v in metrics.items():
        if isinstance(v, dict):
            rec = {"point": {}}
            for name, arr in v.items():
                rec[name] = {"point": float(arr.mean()), "ci95": _ci(arr)}
            # 点估计应以确定性重算值为准：均值与重采样均值可略有蒙特卡洛差
            out["metrics"][k] = rec
        else:
            out["metrics"][k] = {"point": float(v.mean()), "ci95": _ci(v)}
    return out


def _point_metrics(subj):
    """确定性点估计：与冻结 summary 完全相同的聚合顺序。"""
    folds = sorted(subj, key=int)
    conds = list(subj[folds[0]]["nominal_opt"])
    hopt = [c for c in conds if c not in ("normal", "shift_zeromean_unknown", "drift",
                                          "noise_s", "shift_common_known")]
    htest = [c for c in conds if c in ("shift_zeromean_unknown", "drift", "noise_s",
                                        "shift_common_known")]

    def fold_val(f, m, c):
        d = subj[f][m][c]
        return float(np.mean(list(d.values())))

    def agg_mean(m, c):
        return float(np.mean([fold_val(f, m, c) for f in folds]))

    def worst_mean(m, cset):
        return float(np.mean([max(fold_val(f, m, c) for c in cset) for f in folds]))

    out = {}
    for m in METHODS:
        nom = agg_mean(m, "normal")
        wo = worst_mean(m, hopt)
        wt = worst_mean(m, htest)
        out[m] = {"nominal_px": nom,
                  "h_opt_worst_abs_px": wo,
                  "h_opt_worst_damage_px": wo - nom,
                  "h_test_worst_abs_px": wt,
                  "h_test_worst_damage_px": wt - nom}
    b, r = out["nominal_opt"], out["robust_ls"]
    out["_paired"] = {
        "nominal_diff_px": r["nominal_px"] - b["nominal_px"],
        "h_opt_worst_abs": {
            "base": b["h_opt_worst_abs_px"], "robust": r["h_opt_worst_abs_px"],
            "diff_px": r["h_opt_worst_abs_px"] - b["h_opt_worst_abs_px"],
            "I_abs_pct": 100.0 * (1.0 - r["h_opt_worst_abs_px"] / b["h_opt_worst_abs_px"])},
        "h_opt_worst_damage": {
            "base": b["h_opt_worst_damage_px"], "robust": r["h_opt_worst_damage_px"],
            "diff_px": r["h_opt_worst_damage_px"] - b["h_opt_worst_damage_px"],
            "I_damage_pct": 100.0 * (1.0 - r["h_opt_worst_damage_px"]
                                     / b["h_opt_worst_damage_px"])},
        "h_test_worst_abs": {
            "base": b["h_test_worst_abs_px"], "robust": r["h_test_worst_abs_px"],
            "diff_px": r["h_test_worst_abs_px"] - b["h_test_worst_abs_px"],
            "I_abs_pct": 100.0 * (1.0 - r["h_test_worst_abs_px"] / b["h_test_worst_abs_px"])},
        "h_test_worst_damage": {
            "base": b["h_test_worst_damage_px"], "robust": r["h_test_worst_damage_px"],
            "diff_px": r["h_test_worst_damage_px"] - b["h_test_worst_damage_px"],
            "I_damage_pct": 100.0 * (1.0 - r["h_test_worst_damage_px"]
                                     / b["h_test_worst_damage_px"])},
    }
    return out


def _sens_summary(cells, key):
    """cells[*].sens[key][method]['per_subject'] -> 逐折 + 跨折配对汇总。"""
    folds = sorted(cells, key=int)
    rec = {"per_fold": {}, "methods": {}}
    for m in METHODS:
        pf, subj_means = {}, []
        for f in folds:
            ps = cells[f]["sens"][key][m]["per_subject"]
            subj_means.append(np.mean(list(ps.values())))
            pf[f] = float(subj_means[-1])
        rec["methods"][m] = {"per_fold_px": pf,
                             "mean_px": float(np.mean(subj_means)),
                             "sd_fold_px": float(np.std(subj_means, ddof=1))}
    b, r = rec["methods"]["nominal_opt"], rec["methods"]["robust_ls"]
    diff_f = [r["per_fold_px"][f] - b["per_fold_px"][f] for f in folds]
    rec["diff_px"] = float(np.mean(diff_f))
    rec["diff_per_fold_px"] = {f: float(x) for f, x in zip(folds, diff_f)}
    rec["reduction_pct"] = (100.0 * (1.0 - r["mean_px"] / b["mean_px"])
                            if b["mean_px"] else None)
    rec["folds_robust_better"] = int(sum(x < 0 for x in diff_f))
    rec["direction"] = ("improvement" if rec["diff_px"] < -1e-12 else
                        ("degradation" if rec["diff_px"] > 1e-12 else "tie"))
    rec["per_fold_only"] = True
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-boot", action="store_true")
    a = ap.parse_args()

    iac = _load(IACS)
    cells = {int(c["fold"]): c for c in iac["cells"]}
    out = {"version": "r77c-confirm-v1",
           "source": "R77C_IACS_V2.json",
           "generated_by": "_evidence/r77c_confirm.py",
           "note": ("固定布局复算 + 主体级条件 bootstrap + 有限扰动敏感性；"
                    "不重训、不重新搜索布局；新增扰动未进入任何选择。"),
           "protocol": {
               "source": iac.get("source"), "eps_px": iac["eps_px"],
               "H_opt": iac["H_opt"], "H_test": iac["H_test"],
               "alpha_per_fold": {str(f): float(cells[f]["alpha"]) for f in cells},
               "outer_folds": "r55_data.SLP.folds(5,0)；完整外层测试折（未截取 2,000 帧）",
               "design_val": "外层训练折内 25% 主体（design_split, seed=2026）",
               "decoder": "逐关节 masked Ridge（Gram 重解；训练只用干净外层训练折）",
               "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED,
                             "unit": "subject within outer fold (cluster bootstrap)",
                             "paired": "同一权重同时用于两方法/所有条件",
                             "order": "折内主体均值 → 集合内最坏 → 5 折等权均值 → 改善率"},
               "sensitivity_predefined": {
                   "stuck_standardized_amplitudes": list(STUCK_AMPS),
                   "stuck_note": ("幅值作用在标准化对数场读数；1.6 为原 H_OPT 设定；"
                                  "0.8≈训练侧区均值第90百分位，2.4≈第99.7百分位，"
                                  "0≈中低读数。非标定实体故障强度。"),
                   "random_instance_seeds": list(SENS_SEEDS),
                   "random_conditions": list(SENS_CONDS),
                   "same_instance_for_both_layouts": True,
                   "used_for_selection": False},
               "frames_per_fold": "完整外层测试帧（2,835/2,835/2,700/2,700/2,700）"}}

    t0 = time.time()
    fold_recs = {}
    consistency = []
    train_read_percentiles = []
    for f in sorted(cells):
        c = cells[f]
        t1 = time.time()
        ds = CM.dataset()
        tr, te = CM.outer(ds, f)
        prep = CM.prep_fit(ds, tr, f, "outer_train")
        bo_tr = CM.bank_arrays(CM.feat_bank(ds, tr, prep, CM.GRAN, "r77c_ot_f%d" % f))
        bo_te = CM.bank_arrays(CM.feat_bank(ds, te, prep, CM.GRAN, "r77c_oe_f%d" % f))
        Y = CM.targets(ds, tr, CM.prior_of(ds, tr))
        gm = FT.GramModel(FT.wide(bo_tr), Y, ds.V[tr], alpha=float(c["alpha"]))
        Zte_clean = FT.wide(bo_te)
        xn = prep.apply_idx(ds.P, te)

        # 训练侧区均值读数分位数（仅用于说明 stuck 幅值预定义范围）
        import r77_measure as M
        Xtr, _ = M.measure(prep.apply_idx(ds.P, tr), list(range(M.NRG)),
                           "region_mean", source="xn")
        v = Xtr.ravel()
        train_read_percentiles.append({
            "fold": f, "n": int(v.size), "min": float(v.min()), "max": float(v.max()),
            "p50": float(np.percentile(v, 50)), "p90": float(np.percentile(v, 90)),
            "p95": float(np.percentile(v, 95)), "p99": float(np.percentile(v, 99)),
            "p99_7": float(np.percentile(v, 99.7))})

        # --- 原始 10 条件（与冻结运行同：normal + H_OPT + H_TEST, seed=21）
        conds = ["normal"] + list(iac["H_opt"]) + list(iac["H_test"])
        zas = {"normal": Zte_clean}
        for cond in conds[1:]:
            bk, _mk, _pl = PT.build_bank(xn, cond, seed=21, fill=float(prep.x0),
                                         grans=FT.ORDER)
            zas[cond] = FT.wide(bk)

        layouts = {m: (c["rows"][m]["layout"], c["rows"][m]["gran"]) for m in METHODS}
        subj = {m: {} for m in METHODS}
        maxdiff = 0.0
        for m in METHODS:
            lay, gran = layouts[m]
            ix = FT.col_index(lay, gran)
            for cond in conds:
                pred = gm.predict(zas[cond], ix)
                val, sm = _pred_subject(ds, te, pred)
                subj[m][cond] = sm
                diff = abs(val - float(c["rows"][m]["by_cond"][cond]))
                maxdiff = max(maxdiff, diff)
        consistency.append({"fold": f, "max_abs_diff_vs_frozen_by_cond": maxdiff,
                            "matches": bool(maxdiff < 1e-8)})

        # --- 敏感性：stuck 幅值 + 预固定随机实例（同一扰动实例用于两布局）
        sens = {}
        for amp in STUCK_AMPS:
            bk, _mk, _pl = PT.build_bank(xn, "stuck", seed=21, fill=float(prep.x0),
                                         grans=FT.ORDER, stuck_value=float(amp))
            Za = FT.wide(bk)
            tag = "stuck_%s" % ("%.1f" % amp)
            sens[tag] = {"kind": "stuck", "stuck_value": float(amp), "seed": 21}
            for m in METHODS:
                lay, gran = layouts[m]
                pred = gm.predict(Za, FT.col_index(lay, gran))
                val, sm = _pred_subject(ds, te, pred)
                sens[tag][m] = {"per_subject": sm, "subject_equal_px": val}
        for cond in SENS_CONDS:
            for seed in SENS_SEEDS:
                bk, _mk, _pl = PT.build_bank(xn, cond, seed=seed, fill=float(prep.x0),
                                             grans=FT.ORDER)
                Za = FT.wide(bk)
                tag = "%s_s%d" % (cond, seed)
                sens[tag] = {"kind": cond, "seed": seed}
                for m in METHODS:
                    lay, gran = layouts[m]
                    pred = gm.predict(Za, FT.col_index(lay, gran))
                    val, sm = _pred_subject(ds, te, pred)
                    sens[tag][m] = {"per_subject": sm, "subject_equal_px": val}

        fold_recs[f] = {
            "fold": f, "alpha": float(c["alpha"]),
            "n_train_frames": int(len(tr)), "n_test_frames": int(len(te)),
            "n_train_subjects": int(len(np.unique(ds.sid[tr]))),
            "n_test_subjects": int(len(np.unique(ds.sid[te]))),
            "train_subjects": [int(x) for x in np.unique(ds.sid[tr])],
            "test_subjects": [int(x) for x in np.unique(ds.sid[te])],
            "layouts": {m: {"layout": [int(x) for x in layouts[m][0]],
                            "gran": list(layouts[m][1]),
                            "k": len(layouts[m][0]),
                            "cost": CM.cost_of(*layouts[m])} for m in METHODS},
            "subject_equal_error": {m: {cond: float(np.mean(list(subj[m][cond].values())))
                                        for cond in conds} for m in METHODS},
            "nominal_slack_px": {m: {"design": float(c["rows"][m]["design_slack_nominal_opt"]),
                                     "outer": float(c["rows"][m]["outer_slack_nominal_opt"])}
                                 for m in METHODS},
            "per_subject_condition_error": subj,
            "sens": sens,
            "seconds": round(time.time() - t1, 1),
        }
        print("[fold %d] maxdiff=%.3e  %.0fs" % (f, maxdiff, time.time() - t1), flush=True)

    # 汇总已保存的 per-subject 记录（json 往返后键仍为 str）
    subj = {str(f): fold_recs[f]["per_subject_condition_error"] for f in fold_recs}
    point = _point_metrics(subj)
    boot = None if a.no_boot else _boot_metrics(subj)
    if boot is not None:
        # 将每个指标的 point 用确定性点估计覆盖（CI 仍来自 bootstrap）
        mm = boot["metrics"]
        pm = point["_paired"]
        mm["nominal_diff"]["point"] = pm["nominal_diff_px"]
        for k in ("h_opt_worst_abs", "h_opt_worst_damage",
                  "h_test_worst_abs", "h_test_worst_damage"):
            mm[k]["base"]["point"] = pm[k]["base"]
            mm[k]["robust"]["point"] = pm[k]["robust"]
            mm[k]["diff"]["point"] = pm[k]["diff_px"]
            mm[k]["rate"]["point"] = pm[k]["I_abs_pct" if k.endswith("abs") else "I_damage_pct"]

    # 敏感性汇总（主结果与新增敏感性分列；stuck 1.6 与原结果对照）
    keys = list(fold_recs[min(fold_recs)]["sens"])
    sens_agg = {k: _sens_summary(fold_recs, k) for k in keys}
    # 用原始 10 条件补上 seed=21 的参考值（不属于新增敏感性）
    orig_ref = {}
    avail = set(fold_recs[sorted(fold_recs)[0]]["per_subject_condition_error"]["nominal_opt"])
    for cond in ("stuck",) + SENS_CONDS:
        if cond not in avail:
            continue
        rec = {}
        for m in METHODS:
            pf = {}
            vals = []
            for f in sorted(fold_recs):
                d = fold_recs[f]["per_subject_condition_error"][m][cond]
                x = float(np.mean(list(d.values())))
                pf[str(f)] = x
                vals.append(x)
            rec[m] = {"per_fold_px": pf, "mean_px": float(np.mean(vals)),
                      "sd_fold_px": float(np.std(vals, ddof=1))}
        sens_agg["orig_seed21_%s" % cond] = {
            "kind": cond, "seed": 21, "is_original_main": True,
            "methods": rec,
            "claim_note": "原始主结果（seed=21），不并入新增敏感性实例",
        }

    # 锚点核对
    anchors = {
        "nominal_nominal_opt_px": (point["nominal_opt"]["nominal_px"], 15.658454465461258),
        "nominal_robust_ls_px": (point["robust_ls"]["nominal_px"], 15.805258992652105),
        "h_opt_base_worst_abs_px": (point["nominal_opt"]["h_opt_worst_abs_px"], 50.140472833853515),
        "h_opt_robust_worst_abs_px": (point["robust_ls"]["h_opt_worst_abs_px"], 34.87242057110583),
        "h_opt_I_abs_pct": (point["_paired"]["h_opt_worst_abs"]["I_abs_pct"], 30.4506),
        "h_opt_base_worst_damage_px": (point["nominal_opt"]["h_opt_worst_damage_px"], 34.48201836839226),
        "h_opt_robust_worst_damage_px": (point["robust_ls"]["h_opt_worst_damage_px"], 19.067161578453725),
        "h_opt_I_damage_pct": (point["_paired"]["h_opt_worst_damage"]["I_damage_pct"], 44.7040),
        "h_test_I_abs_pct": (point["_paired"]["h_test_worst_abs"]["I_abs_pct"], 3.2988),
        "h_test_I_damage_pct": (point["_paired"]["h_test_worst_damage"]["I_damage_pct"], 23.6972),
    }
    # 容差：px 1e-5，百分数 5e-3（文档锚点舍入到 4 位）
    report = {}
    for k, (got, want) in anchors.items():
        tol = 5e-3 if k.endswith("_pct") else 1e-5
        report[k] = {"got": float(got), "frozen": float(want),
                     "abs_diff": float(abs(got - want)), "tol": tol,
                     "ok": bool(abs(got - want) <= tol)}

    out.update({
        "folds": {str(f): fold_recs[f] for f in fold_recs},
        "recompute_consistency": consistency,
        "recomputed_point": point,
        "anchors": report,
        "bootstrap": boot,
        "sensitivity": {"summary": sens_agg,
                        "training_region_mean_read_percentiles": train_read_percentiles,
                        "n_new_random_instances": len(SENS_SEEDS) * len(SENS_CONDS),
                        "n_stuck_amplitudes": len(STUCK_AMPS)},
    })
    # 输出（固定键序，ensure_ascii=False，确定性）
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("wrote", a.out, "%.0fs" % (time.time() - t0))

    # 控制台摘要
    print("\n=== 复算一致性 ===")
    for c in consistency:
        print("  fold %d maxdiff %.3e ok=%s" % (c["fold"],
              c["max_abs_diff_vs_frozen_by_cond"], c["matches"]))
    print("\n=== 锚点 ===")
    for k, v in report.items():
        print("  %-32s got %.6f frozen %.6f diff %.2e %s"
              % (k, v["got"], v["frozen"], v["abs_diff"], "OK" if v["ok"] else "FAIL"))
    if boot is not None:
        print("\n=== 配对 bootstrap（%d 次, seed %d） ===" % (N_BOOT, BOOT_SEED))
        for k, v in boot["metrics"].items():
            if "rate" in v:
                print("  %-22s base %.3f [%.3f,%.3f] robust %.3f [%.3f,%.3f] "
                      "diff %+.3f [%+.3f,%+.3f] rate %.2f%% [%.2f,%.2f]"
                      % (k, v["base"]["point"], v["base"]["ci95"]["lo"], v["base"]["ci95"]["hi"],
                         v["robust"]["point"], v["robust"]["ci95"]["lo"], v["robust"]["ci95"]["hi"],
                         v["diff"]["point"], v["diff"]["ci95"]["lo"], v["diff"]["ci95"]["hi"],
                         v["rate"]["point"], v["rate"]["ci95"]["lo"], v["rate"]["ci95"]["hi"]))
            else:
                print("  %-22s %+.4f [%+.4f,%+.4f]"
                      % (k, v["point"], v["ci95"]["lo"], v["ci95"]["hi"]))
    print("\n=== 敏感性 ===")
    for k, v in sens_agg.items():
        if k.startswith("orig_seed21"):
            print("  %-24s %s  base %.3f robust %.3f diff %+.3f"
                  % (k, "MAIN", v["methods"]["nominal_opt"]["mean_px"],
                     v["methods"]["robust_ls"]["mean_px"],
                     v["methods"]["robust_ls"]["mean_px"] - v["methods"]["nominal_opt"]["mean_px"]))
        else:
            print("  %-24s base %.3f robust %.3f diff %+.3f (%+.2f%%) better %d/5 %s"
                  % (k, v["methods"]["nominal_opt"]["mean_px"],
                     v["methods"]["robust_ls"]["mean_px"], v["diff_px"],
                     v["reduction_pct"], v["folds_robust_better"], v["direction"]))
    return 0


def _pred_subject(ds, idx, pred):
    """预测 -> (主体等权误差, 逐主体字典)；与冻结口径同源。"""
    return _pool_subject(ds, idx, pred)


if __name__ == "__main__":
    raise SystemExit(main())

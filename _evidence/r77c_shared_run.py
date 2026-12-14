# -*- coding: utf-8 -*-
"""R77-C · §2.3 强非线性解码器的公平复验（SetDecoder vs 匹配岭 vs 定布局 MLP）。

三个被检查的问题
--------------
Q1 **位置元数据是否真的参与预测**？R77-B 的 MLP 在固定布局上训练，位置字段
   零方差 ⇒ 位置分支是死权重，`known`/`unknown` 损伤逐位相同。这里用
   **布局随机化 + 显式坐标编码**的 SetDecoder 重做：若位置真的被用上，
   `shift_common_known` 的损伤应显著小于 `shift_common_unknown`。
Q2 **同等信息下非线性是否优于线性**？用**同一份合法逐槽观测**（不是从重建场
   二次取数）比较 SetDecoder / 匹配 masked Ridge / 定布局 MLP。
Q3 **canonical 特征是否被污染**？所有解码器都直接吃 `r77c_pert` 产出的
   `reads/mask/coord/gran`，不做任何重建场回读。

所有解码器在**干净**训练集上拟合，再在正常/扰动条件下评估。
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
import r77c_pert as PT             # noqa: E402
import r77c_shared as SH           # noqa: E402

CONDS = ("normal", "shift_common_known", "shift_common_unknown",
         "loss_known", "loss_unknown", "noise_l")


def run_fold(fold, ks=(4, 8), epochs=40, seed=0, threads=6):
    import torch
    torch.set_num_threads(threads)
    ds = CM.dataset()
    tr, te = CM.outer(ds, fold)
    dtr, dva, val_s, _ = CM.design_split(ds, tr, 0.25, 2026)
    prep = CM.prep_fit(ds, dtr, fold, "design_train")
    btr = CM.bank_arrays(CM.feat_bank(ds, dtr, prep, CM.GRAN, "r77c_d_f%d" % fold))
    bva = CM.bank_arrays(CM.feat_bank(ds, dva, prep, CM.GRAN, "r77c_v_f%d" % fold))
    prior = CM.prior_of(ds, dtr)
    Ytr = CM.targets(ds, dtr, prior)
    Vtr = ds.V[dtr]
    alpha, _ = T.strict_alpha(ds, dtr, fold, "region_mean", CM.energy_layout(prep, 8),
                              masked=True)
    xn = prep.apply_idx(ds.P, dva)
    fill = float(prep.x0)

    # ---- SetDecoder（多布局 + 多粒度 + 位置编码）
    t0 = time.time()
    net, info = SH.train_shared(ds, btr, np.arange(len(dtr)), prior, seed=seed,
                                epochs=epochs, threads=threads, verbose=False)
    train_s = time.time() - t0

    rows = {}
    for k in ks:
        lay = CM.energy_layout(prep, k)
        gran = ["region_mean"] * k
        # 匹配岭（线性，同观测、同布局）
        Xtr = CM.flat_layout(btr, lay, gran)
        rdec = T.Ridge(alpha, masked=True).fit(Xtr, Ytr, Vtr)
        # 定布局 MLP（R77-B 口径：位置列在训练集零方差 ⇒ 学不到位置依赖）
        coord_tr = np.array([[M.CENTERS[r_][0] / M.C, M.CENTERS[r_][1] / M.R]
                             for r_ in lay], dtype=np.float32).reshape(1, -1)
        Xtr_p = np.concatenate([Xtr, np.repeat(coord_tr, len(Xtr), 0),
                                np.ones((len(Xtr), len(lay)), np.float32)], 1).astype(np.float32)
        mlp = T.MLP(seed=seed, epochs=150, hidden=256)
        mlp.fit(Xtr_p, Ytr, Vtr)

        for cond in CONDS:
            slots, state = PT.build(xn, lay, gran, cond, np.random.RandomState(31),
                                    fill=fill)
            J, V, sid = ds.J[dva], ds.V[dva], ds.sid[dva]
            pred_s = SH.predict_slots(net, slots)
            e_s = T.frame_err_px(pred_s, J, V)
            err_s, by_s = T.subject_equal_error(e_s, sid)
            Xc = PT.flat(slots, fill)
            e_r = T.frame_err_px(rdec.predict(Xc), J, V)
            err_r, _ = T.subject_equal_error(e_r, sid)
            # MLP 也拿到位置与掩码（否则"位置无效"是架构缺省，不是权重死掉）
            Xp = np.concatenate([Xc, slots["coord"].reshape(len(Xc), -1),
                                 slots["mask"]], 1).astype(np.float32)
            e_m = T.frame_err_px(mlp.predict(Xp), J, V)
            err_m, _ = T.subject_equal_error(e_m, sid)
            rows["k%d|%s" % (k, cond)] = {
                "setdecoder": float(err_s), "ridge": float(err_r), "mlp": float(err_m),
                "by_subject_setdecoder": by_s, "state": state}
    return {"fold": fold, "alpha": alpha, "design_val_subjects": val_s,
            "train_seconds": round(train_s, 1), "params": info["params"],
            "rows": rows,
            "position_effect": {
                "k%d" % k: rows["k%d|shift_common_known" % k]["setdecoder"]
                - rows["k%d|shift_common_unknown" % k]["setdecoder"] for k in ks},
            "mlp_position_effect": {
                "k%d" % k: rows["k%d|shift_common_known" % k]["mlp"]
                - rows["k%d|shift_common_unknown" % k]["mlp"] for k in ks}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--ks", default="4,8")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="R77C_SHARED.json")
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    ks = [int(x) for x in a.ks.split(",")]
    cells = []
    for f in folds:
        c = run_fold(f, ks, a.epochs, a.seed, a.threads)
        cells.append(c)
        print("[fold %d] %.0fs  pos_effect(setdec)=%s  pos_effect(mlp)=%s"
              % (f, c["train_seconds"], c["position_effect"], c["mlp_position_effect"]),
              flush=True)

    keys = list(cells[0]["rows"])
    summ = {}
    for key in keys:
        s = {}
        for dec in ("setdecoder", "ridge", "mlp"):
            vals = [c["rows"][key][dec] for c in cells]
            s[dec] = {"mean": float(np.mean(vals)),
                      "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        summ[key] = s
    pos = {k: {"setdecoder": float(np.mean([c["position_effect"][k] for c in cells])),
               "mlp": float(np.mean([c["mlp_position_effect"][k] for c in cells]))}
           for k in ("k%d" % x for x in ks)}
    CM.save_json({"version": "r77c-shared-v1",
                  "note": ("所有解码器吃同一份 r77c_pert 合法逐槽观测；"
                           "SetDecoder 在随机布局+随机粒度上训练（位置有梯度）"),
                  "conds": list(CONDS), "summary": summ, "position_effect": pos,
                  "train_seconds": [c["train_seconds"] for c in cells],
                  "params": cells[0]["params"], "cells": cells}, a.out)
    print("\n=== 设计验证集（主体等权 px）===")
    for key in keys:
        s = summ[key]
        print("  %-22s setdec %.2f | ridge %.2f | mlp %.2f"
              % (key, s["setdecoder"]["mean"], s["ridge"]["mean"], s["mlp"]["mean"]))
    print("\n位置元数据效应（known − unknown，负值=用上位置）")
    for k, v in pos.items():
        print("  %s  setdecoder %+0.3f | mlp %+0.3f" % (k, v["setdecoder"], v["mlp"]))


if __name__ == "__main__":
    main()

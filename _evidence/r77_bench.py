# -*- coding: utf-8 -*-
"""R77-B · 严格接线冒烟（折内预处理 + 统一测量 + 零信息基线）。

与 R77-A 版本的差别
-------------------
R77-A 的 bench 直接吃 `ds.xn`（全数据集 mu/sd），不能作为正式实验入口。
本版全部走 `r77_prep` 的**折内**参数，并给出零信息基线，用来判断
"这个解码器到底有没有从测量里学到东西"。

冒烟只证明接线正确（单折、小样本），**不产出性能结论**；正式结果见
`r77b_train.py` / `r77b_eval.py`。

用法
----
>>> python r77_bench.py            # 冒烟（约 2 分钟）
>>> python r77_bench.py --full     # 打印 R77-B 矩阵草案
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r77_measure as M          # noqa: E402
import r77_prep as PR            # noqa: E402
import r77_train as T            # noqa: E402
import r77_stats as ST           # noqa: E402


def zero_info_error(ds, tr, te):
    """零信息基线：只用训练折均值姿态预测。任何"强解码器"都必须明显优于它。"""
    p = T.prior_targets(ds, tr)
    pred = np.broadcast_to(p[None], (len(te), 14, 2))
    e = T.frame_err_px(pred, ds.J[te], ds.V[te])
    return T.subject_equal_error(e, ds.sid[te])[0]


def run_case(ds, prep, kind, dec, tr, te, layout, n_train=None, seed=0):
    rng = np.random.RandomState(seed)
    tr_use = tr if n_train is None else np.sort(rng.choice(tr, n_train, replace=False))
    t0 = time.time()
    Xtr, mtr = M.measure(prep.apply_idx(ds.P, tr_use), layout, kind, source="xn")
    Xte, mte = M.measure(prep.apply_idx(ds.P, te), layout, kind, source="xn")
    Ytr = T.impute_targets(ds.J[tr_use] / T.DIAG, ds.V[tr_use], T.prior_targets(ds, tr_use))
    Vtr = ds.V[tr_use]

    if dec == "ridge":
        deco = T.Ridge(1.0).fit(Xtr, Ytr)
        pred = deco.predict(Xte)
    elif dec in ("mlp", "cnn"):
        if dec == "cnn":
            Ftr = T_field(Xtr, mtr, prep.x0)
            Fte = T_field(Xte, mte, prep.x0)
            deco = T.make_nl("cnn", seed=seed, epochs=25, ch=mtr["n_readouts"] // mtr["n_regions"] + 0)
            deco.fit(Ftr, Ytr, Vtr)
            pred = deco.predict(Fte)
        else:
            deco = T.make_nl("mlp", seed=seed, epochs=80)
            deco.fit(Xtr, Ytr, Vtr)
            pred = deco.predict(Xte)
    else:
        raise ValueError(dec)
    e = T.frame_err_px(pred, ds.J[te], ds.V[te])
    err, _ = T.subject_equal_error(e, ds.sid[te])
    return {"kind": kind, "decoder": dec, "layout": layout,
            "n_train": int(len(tr_use)), "n_test": int(len(te)),
            "err_px": round(float(err), 3),
            "n_readouts": mtr["n_readouts"],
            "actual_support_px": mtr["actual_support_px"],
            "seconds": round(time.time() - t0, 1)}


def T_field(X, meta, x0):
    F, mask = M.to_field(X, meta, fill=x0)
    v = np.where(mask > 0, F, x0)
    return np.concatenate([v, mask], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--ntrain", type=int, default=2000)
    a = ap.parse_args()
    if a.full:
        print(json.dumps(MD_MATRIX(), ensure_ascii=False, indent=1))
        return

    import torch
    torch.set_num_threads(32)
    import r56_lib as L

    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    prep = PR.fit_from_ds(ds, tr, a.fold, "outer_train")
    rng = np.random.RandomState(4242)
    te_idx = np.sort(rng.choice(te, size=min(a.frames, len(te)), replace=False))
    layout = [38, 40, 9, 21]
    zi = zero_info_error(ds, tr, te_idx)

    rows = []
    for kind, dname in (("point", "ridge"), ("region_mean", "ridge"),
                        ("region_mean", "mlp"), ("region_stats", "mlp"),
                        ("region_mean", "cnn"), ("full", "ridge")):
        r = run_case(ds, prep, kind, dname, tr, te_idx, layout, n_train=a.ntrain)
        r["zero_info_px"] = round(zi, 3)
        r["gain_vs_zero_info_px"] = round(zi - r["err_px"], 3)
        rows.append(r)
        print("%-12s %-5s readouts=%3d  err=%6.2f px  (zero-info %.2f, gain %+.2f)"
              % (kind, dname, r["n_readouts"], r["err_px"], zi, zi - r["err_px"]))

    out = {"version": "r77-bench-smoke-v2", "fold": a.fold, "layout": layout,
           "n_test": int(len(te_idx)), "n_train_cap": a.ntrain,
           "preproc": prep.to_dict(), "zero_info_px": round(zi, 3), "rows": rows,
           "warning": ("冒烟：单折、抽样训练帧；**不得**作为性能结论。"
                       "但 zero_info_px 是有效参照：解码器若不明显优于它，就不是强对照。")}
    p = os.path.join(HERE, "r62_out", "R77BENCH.json")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", p)


def MD_MATRIX():
    return [
        {"block": "拓扑受控", "decoder": "japi_legacy", "preproc": "global(L0)"},
        {"block": "拓扑受控", "decoder": "japi_legacy", "preproc": "fold(L1)"},
        {"block": "拓扑受控", "decoder": "japi_anatomical", "preproc": "fold(A1)"},
        {"block": "拓扑受控", "decoder": "japi_independent", "preproc": "fold(I1)"},
        {"block": "解码器对照", "decoder": "ridge/mlp/cnn", "measurement": "5 种"},
        {"block": "多粒度", "objective": "C-R / C-S", "k": "4,8,12"},
        {"block": "扰动", "conditions": "9 种 × 代表布局"},
        {"block": "理论", "c3": "k=4 子集枚举 + k=8/12 抽样"},
    ]


if __name__ == "__main__":
    main()

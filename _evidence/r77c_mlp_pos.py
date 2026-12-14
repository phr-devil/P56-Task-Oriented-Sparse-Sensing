# -*- coding: utf-8 -*-
"""R77-D · §2.3 定布局 MLP 的位置通道诊断（专项、低成本，不重跑 SetDecoder）。

要回答的问题
----------
"位置元数据是否真正参与预测"对**定布局 specialist** 意味着什么？

R77-C 发现定布局 MLP 的 `known − unknown` 位置效应**恒为 0.000**。有两条完全
不同的解释，必须分开：

  H-num   数值伪影：`T.MLP.fit` 用 `sd + 1e-9` 标准化，位置列在训练集是常数
          ⇒ `sd≈0` ⇒ 测试时坐标一变就被放大到 ~1e7 量级，输出爆炸。
  H-info  信息缺失：位置列在训练集零方差 ⇒ 梯度恒为 0 ⇒ 权重停在初始化值，
          即使不爆炸也学不到任何位置依赖。

三个变体把两者分开
----------------
1. `mlp_xc`        —— R77-B/C 口径：只吃读数 `Xc`。位置效应恒 0（结构性缺省）。
2. `mlp_coord_raw` —— 吃 `Xc + coord + slot_mask`，用**未改**的 `T.MLP`
                      （`sd+1e-9`）。若 H-num 成立，误差会爆到 1e5 px 量级。
3. `mlp_coord_guard` —— 同样输入，但把常数列的 `sd` 置 1（`sd<1e-6→1.0`）。
                      若 H-info 成立，位置效应仍≈0 且误差回到正常量级。

结论口径
-------
- 变体 2 爆炸 ⇒ 说明"零方差列 + `sd+1e-9`"是不可用的数值配方，R77-B 的
  `pos_effect(mlp)=0` **不能**用"权重死掉"来解释，它只是位置列根本没进网络。
- 变体 3 位置效应≈0 ⇒ 定布局下位置元数据**确实没有可学的信息**，这是训练
  分布的性质，不是实现 bug。
- 因此"位置元数据是否有用"只能由**多布局**解码器（SetDecoder）回答；
  specialist 结构上无法回答，且其 0 值不应被引用为"位置编码无效"的证据。

用法
----
    python r77c_mlp_pos.py --folds 0,1,2,3,4 --ks 4,8 --out R77C_MLP_POS.json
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

CONDS = ("normal", "shift_common_known", "shift_common_unknown")


class MLPGuard(T.MLP):
    """与 T.MLP 完全相同，只把常数列的 sd 置 1（避免 sd≈1e-9 的数值爆炸）。"""

    def fit(self, X, Y, V):                      # noqa: N803
        import torch
        torch.manual_seed(self.seed)
        X = np.asarray(X, np.float64)
        Y = np.asarray(Y, np.float64).reshape(len(X), -1)
        V = np.asarray(V, np.float64).reshape(len(X), T.NJ)
        self.mu_ = X.mean(0)
        sd = X.std(0)
        sd[sd < 1e-6] = 1.0                      # 关键差异
        self.sd_ = sd
        Xt = torch.from_numpy(((X - self.mu_) / self.sd_).astype(np.float32))
        Yt = torch.from_numpy(Y.astype(np.float32))
        Vt = torch.from_numpy(V.astype(np.float32))
        d = Xt.shape[1]
        import torch.nn as nn
        self.net = nn.Sequential(nn.Linear(d, self.hidden), nn.SiLU(),
                                 nn.Linear(self.hidden, self.hidden), nn.SiLU(),
                                 nn.Linear(self.hidden, 2 * T.NJ))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr,
                               weight_decay=self.wd)
        n = len(Xt)
        for _ in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n)
            for s in range(0, n, self.bs):
                j = perm[s:s + self.bs]
                opt.zero_grad()
                p = self.net(Xt[j]).reshape(len(j), T.NJ, 2)
                m = (Vt[j] > 0)[..., None]
                loss = (((p - Yt[j].reshape(len(j), T.NJ, 2)) ** 2) * m).sum() \
                    / (m.sum() * 2 + 1e-6)
                loss.backward()
                opt.step()
        self.net.eval()
        return self


def _pos_inputs(slots, Xc, with_coord):
    """读数 + 逐槽坐标 + 逐槽有效位（与训练侧同宽）。"""
    if not with_coord:
        return Xc.astype(np.float32)
    n, K, _ = slots["coord"].shape
    return np.concatenate([Xc, slots["coord"].reshape(n, -1),
                           slots["mask"][:, :K]], 1).astype(np.float32)


def run_fold(fold, ks, epochs=150, seed=0):
    ds = CM.dataset()
    tr, te = CM.outer(ds, fold)
    dtr, dva, val_s, _ = CM.design_split(ds, tr, 0.25, 2026)
    prep = CM.prep_fit(ds, dtr, fold, "design_train")
    btr = CM.bank_arrays(CM.feat_bank(ds, dtr, prep, CM.GRAN, "r77c_d_f%d" % fold))
    prior = CM.prior_of(ds, dtr)
    Ytr = CM.targets(ds, dtr, prior)
    Vtr = ds.V[dtr]
    xn = prep.apply_idx(ds.P, dva)
    fill = float(prep.x0)
    J, V, sid = ds.J[dva], ds.V[dva], ds.sid[dva]

    rows = {}
    for k in ks:
        lay = CM.energy_layout(prep, k)
        gran = ["region_mean"] * k
        Xtr = CM.flat_layout(btr, lay, gran)
        # 训练侧位置列：定布局 ⇒ 常数（这正是"零方差"的来源）
        coord_tr = np.array([[M.CENTERS[r_][0] / M.C, M.CENTERS[r_][1] / M.R]
                             for r_ in lay], dtype=np.float32).reshape(1, -1)
        Xtr_c = np.concatenate([Xtr, np.repeat(coord_tr, len(Xtr), 0),
                                np.ones((len(Xtr), k), np.float32)], 1).astype(np.float32)

        models = {
            "mlp_xc": (T.MLP(seed=seed, epochs=epochs, hidden=256), Xtr, False),
            "mlp_coord_raw": (T.MLP(seed=seed, epochs=epochs, hidden=256), Xtr_c, True),
            "mlp_coord_guard": (MLPGuard(seed=seed, epochs=epochs, hidden=256), Xtr_c, True),
        }
        for name, (mdl, X, wc) in models.items():
            mdl.fit(X, Ytr, Vtr)

        for cond in CONDS:
            slots, state = PT.build(xn, lay, gran, cond, np.random.RandomState(31),
                                    fill=fill)
            Xc = PT.flat(slots, fill)
            for name, (mdl, _X, wc) in models.items():
                pred = mdl.predict(_pos_inputs(slots, Xc, wc))
                e = T.frame_err_px(pred, J, V)
                err, _by = T.subject_equal_error(e, sid)
                rows["k%d|%s|%s" % (k, cond, name)] = float(err)
        rows["k%d|train_sd_min" % k] = float(np.min(Xtr_c.std(0)))
        rows["k%d|n_const_cols" % k] = int((Xtr_c.std(0) < 1e-6).sum())
    eff = {}
    for k in ks:
        for name in ("mlp_xc", "mlp_coord_raw", "mlp_coord_guard"):
            a = rows["k%d|shift_common_known|%s" % (k, name)]
            b = rows["k%d|shift_common_unknown|%s" % (k, name)]
            eff["k%d|%s" % (k, name)] = float(a - b)
    return {"fold": fold, "design_val_subjects": val_s, "rows": rows,
            "position_effect": eff}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--ks", default="4,8")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="R77C_MLP_POS.json")
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    ks = [int(x) for x in a.ks.split(",")]
    t0 = time.time()
    cells = []
    for f in folds:
        c = run_fold(f, ks, a.epochs, a.seed)
        cells.append(c)
        print("[fold %d] pos_effect %s" % (f, {k: round(v, 3) for k, v in
                                               c["position_effect"].items()}), flush=True)

    keys = [k for k in cells[0]["rows"] if "|" in k and k.count("|") == 2]
    summ = {}
    for key in keys:
        v = [c["rows"][key] for c in cells]
        summ[key] = {"mean": float(np.mean(v)),
                     "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                     "per_fold": [float(x) for x in v]}
    eff = {}
    for key in cells[0]["position_effect"]:
        v = [c["position_effect"][key] for c in cells]
        eff[key] = {"mean": float(np.mean(v)),
                    "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                    "per_fold": [float(x) for x in v]}
    meta = {"k%d" % k: {"n_const_cols": cells[0]["rows"]["k%d|n_const_cols" % k],
                        "train_sd_min": cells[0]["rows"]["k%d|train_sd_min" % k]}
            for k in ks}
    CM.save_json({"version": "r77c-mlppos-v1",
                  "note": ("三个 MLP 变体区分'数值伪影'与'信息缺失'；"
                           "位置效应 = err(shift_common_known) − err(shift_common_unknown)，"
                           "负值=用上位置有帮助"),
                  "conds": list(CONDS), "params": {"epochs": a.epochs, "seed": a.seed},
                  "train_input_meta": meta,
                  "summary": summ, "position_effect": eff, "cells": cells}, a.out)
    print("\n=== 位置效应（known − unknown，px；负=用上位置）===")
    for k, v in eff.items():
        print("  %-22s %+9.3f ± %.3f  %s"
              % (k, v["mean"], v["sd"], [round(x, 2) for x in v["per_fold"]]))
    print("\n=== 名义误差（normal，px）===")
    for k in ks:
        print("  k=%d  " % k + "  ".join(
            "%s %.2f" % (n, summ["k%d|normal|%s" % (k, n)]["mean"])
            for n in ("mlp_xc", "mlp_coord_raw", "mlp_coord_guard")))
    print("\n训练输入：%s" % meta)
    print("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()

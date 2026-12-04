# -*- coding: utf-8 -*-
r"""R70 · 任务 2 的核心：把代理的训练目标从"孤立单区损伤"换成"布局内条件损伤"。

两级分解（避免把"特征好不好"和"聚合对不对"混在一起）：

**Stage A（聚合）**：已知逐区条件敏感度 b_r（**实测**），能否预测任意子集 S 的损伤 Δ(S)？
  模型：sum（c1=1）· scaled（c1 自由）· concave（c0+c1x+c2x²）· redundancy（加 Σb/(1+nb4)）。
  验证：**布局不交叠** GroupKFold（按布局元组分组），报留出布局的 R² 与 ρ。

**Stage B（逐区预测）**：用特征预测 b_r，留出布局。
  对照：R69 的 `reg_x` 特征在**孤立**损伤上训练（旧目标）vs 在**条件**损伤上训练（新目标）。

输出 MODEL70.json
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DEST = os.path.join(HERE, "r62_out")

import r69_alg as ALG          # noqa: E402
import r70_ctx as CX           # noqa: E402
import r55_sparse as SP        # noqa: E402


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def gkfold(groups, k=5, seed=3):
    """按 group 划分，返回每折的 (train_idx, test_idx)。"""
    gs = sorted(set(groups), key=lambda t: tuple(int(x) for x in t))
    rng = np.random.default_rng(seed)
    order = [gs[i] for i in rng.permutation(len(gs))]
    fold_of = {g: i % k for i, g in enumerate(order)}
    fid = np.array([fold_of[g] for g in groups])
    return [(np.where(fid != f)[0], np.where(fid == f)[0]) for f in range(k)]


def lin(X, y):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def main():
    ctx = CX.load_ctx(12)
    if not ctx:
        print("CTX70 未就绪")
        return
    R = CX.rows_of(ctx, 12)
    out = {"n_rows": len(R)}

    # ================= Stage A =================
    print("== Stage A：已知逐区条件敏感度，预测任意子集损伤（布局不交叠）==")
    S = []          # (layout, dir, |S|, x_sum, x_red, y)
    for r in R:
        if r["side"] != "D":
            continue
        lay = [int(x) for x in r["layout"]]
        layset = set(lay)
        nb4 = {}
        for rg in lay:
            i, j = divmod(rg, 6)
            nb4[rg] = sum(1 for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
                          if 0 <= i + di < 12 and 0 <= j + dj < 6
                          and (i + di) * 6 + j + dj in layset)
        for d in ("up", "dn"):
            b = {rg: v[d] for rg, v in r["single"].items() if d in v}
            if len(b) < 3:
                continue
            sub = [(list(lay), d, r["whole_" + d])]
            for (Ss, dd, val) in r.get("subS", []):
                if dd == d and Ss:
                    sub.append(([int(x) for x in Ss], d, val))
            for Ss, dd, val in sub:
                xs = sum(b[x] for x in Ss if x in b)
                xr = sum(b[x] / (1.0 + nb4.get(x, 0)) for x in Ss if x in b)
                bv = [b[x] for x in Ss if x in b]
                S.append({"layout": tuple(sorted(lay)), "dir": dd, "m": len(Ss),
                          "x": xs, "xr": xr, "y": val, "f": len(Ss) / len(lay),
                          "mx": max(bv) if bv else np.nan,
                          "mn": float(np.mean(bv)) if bv else np.nan,
                          "sq": sum(v * v for v in bv),
                          "sgn": 1.0 if dd == "dn" else -1.0})
    print("  样本 n=%d（含整布局端点），布局 %d 个"
          % (len(S), len(set(s["layout"] for s in S))))

    groups = [s["layout"] for s in S]
    y = np.array([s["y"] for s in S])
    xs = np.array([s["x"] for s in S])
    xr = np.array([s["xr"] for s in S])
    fk = np.array([s["f"] for s in S])
    folds = gkfold(groups, 5)

    smax = np.array([s_["mx"] for s_ in S])
    smean = np.array([s_["mn"] for s_ in S])
    ssq = np.array([s_["sq"] for s_ in S])
    sg_ = np.array([s_["sgn"] for s_ in S])

    def build(names, tr):
        cols = {"1": np.ones(len(tr))}
        cols["x"] = xs[tr]
        cols["x2"] = xs[tr] ** 2
        cols["max"] = smax[tr]
        cols["mean"] = smean[tr]
        cols["sgn"] = sg_[tr]
        cols["f"] = fk[tr]
        return np.stack([cols[n] for n in names], 1)

    models = {
        "sum(c1=1)": (["x"], None),
        "scaled": (["1", "x"], None),
        "concave": (["1", "x", "x2"], None),
        "max-only": (["1", "max"], None),
        "sum+max": (["1", "x", "max"], None),
        "sum+max+f": (["1", "x", "max", "f"], None),
        "full": (["1", "x", "x2", "max", "mean", "f"], None),
    }
    res = {}
    for nm, (names, _) in models.items():
        pred = np.full(len(S), np.nan)
        for tr, te in folds:
            if nm == "sum(c1=1)":
                pred[te] = xs[te]
                continue
            coef = lin(build(names, tr), y[tr])
            pred[te] = build(names, te) @ coef
        res[nm] = {"r2": CX.r2(y, pred), "rho": CX.spearman(y, pred),
                   "corr": CX.pearson(y, pred),
                   "rmse": float(np.sqrt(np.nanmean((y - pred) ** 2)))}
        print("  %-12s R² %+0.3f  ρ %+0.3f  r %+0.3f  RMSE %.2f"
              % (nm, res[nm]["r2"], res[nm]["rho"], res[nm]["corr"], res[nm]["rmse"]))
    out["stageA"] = {"n": len(S), "models": res}

    # ---- 端点：只在整个布局（S = L）上检验"能不能排序" ----
    print("\n  A2) 整布局端点（S=L）：Σb 与实测 whole 的关系")
    kk = max(s["m"] for s in S)
    iw = np.array([i for i, s in enumerate(S) if s["m"] == kk])
    xw, yw = xs[iw], y[iw]
    out["stageA_whole"] = {"n": int(len(iw)),
                           "x_mean": float(xw.mean()), "y_mean": float(yw.mean()),
                           "rho": CX.spearman(xw, yw), "corr": CX.pearson(xw, yw),
                           "slope": float(np.polyfit(xw, yw, 1)[0]),
                           "ratio": float(xw.mean() / yw.mean()),
                           "r2_sum": CX.r2(yw, xw),
                           "r2_affine": CX.r2(yw, np.polyval(np.polyfit(xw, yw, 1), xw))}
    print("    n=%d  Σb 均值 %+7.2f  whole 均值 %+7.2f  比 %.2f  ρ %+0.3f  r %+0.3f  "
          "斜率 %.2f  R²(sum)=%+0.3f"
          % (len(iw), xw.mean(), yw.mean(), xw.mean() / yw.mean(),
             CX.spearman(xw, yw), CX.pearson(xw, yw),
             np.polyfit(xw, yw, 1)[0], CX.r2(yw, xw)))

    # 分阶数看（concave 模型）
    print("\n  分阶数（concave 模型，留出布局）：")
    for m in sorted(set(s["m"] for s in S)):
        idx = np.where(np.array([s["m"] for s in S]) == m)[0]
        if len(idx) < 10:
            continue
        yh = np.full(len(S), np.nan)
        for tr, te in folds:
            coef = lin(np.stack([np.ones(len(tr)), xs[tr], xs[tr] ** 2], 1), y[tr])
            yh[te] = np.stack([np.ones(len(te)), xs[te], xs[te] ** 2], 1) @ coef
        print("    m=%2d n=%3d  y均值 %+7.2f  预测 %+7.2f  R² %+0.3f  ρ %+0.3f"
              % (m, len(idx), y[idx].mean(), yh[idx].mean(),
                 CX.r2(y[idx], yh[idx]), CX.spearman(y[idx], yh[idx])))
    out["by_order"] = {}
    for m in sorted(set(s["m"] for s in S)):
        idx = np.where(np.array([s["m"] for s in S]) == m)[0]
        out["by_order"][m] = {"n": int(len(idx)), "y_mean": float(y[idx].mean())}

    # ================= Stage B =================
    print("\n== Stage B：用特征预测逐区条件敏感度（留出布局）==")
    # 条件目标
    recs = []
    for r in R:
        if r["side"] != "D":
            continue
        lay = [int(x) for x in r["layout"]]
        layset = set(lay)
        me = np.load(os.path.join(DEST, "ME69_f%d.npy" % r["fold"]))
        for rg, dd in r["single"].items():
            i, j = divmod(rg, 6)
            nb4 = sum(1 for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
                      if 0 <= i + di < 12 and 0 <= j + dj < 6
                      and (i + di) * 6 + j + dj in layset)
            near = min((abs(i - divmod(x, 6)[0]) + abs(j - divmod(x, 6)[1])
                        for x in lay if x != rg), default=6)
            aff = ALG._aff(rg, min((x for x in lay if x != rg),
                                   key=lambda x: abs(i - divmod(x, 6)[0])
                                   + abs(j - divmod(x, 6)[1])))
            for d, v in dd.items():
                recs.append({"lay": tuple(sorted(lay)), "fold": r["fold"], "v": v,
                             "x": ALG.reg_x(me, rg, d, -1 if d == "up" else 1),
                             "ctx": [1.0, nb4 / 4.0, near / 6.0, aff, len(lay) / 16.0]})
    Xc = np.array([x["x"] for x in recs], float)
    Xk = np.array([x["x"] + x["ctx"] for x in recs], float)
    yc = np.array([x["v"] for x in recs], float)
    gc = [x["lay"] for x in recs]
    print("  条件目标样本 n=%d，布局 %d" % (len(yc), len(set(gc))))
    Xf = np.array([[1.0] + list(x["x"][1:]) + list(x["ctx"][1:]) for x in recs], float)
    for nm, Xd in (("reg_x(原特征)", Xc), ("reg_x+context", Xf)):
        pred = np.full(len(yc), np.nan)
        for tr, te in gkfold(gc, 5):
            beta = lin(Xd[tr], yc[tr])
            pred[te] = Xd[te] @ beta
        print("  %-16s R² %+0.3f  ρ %+0.3f" % (nm, CX.r2(yc, pred), CX.spearman(yc, pred)))
        out["stageB_%s" % nm] = {"r2": CX.r2(yc, pred), "rho": CX.spearman(yc, pred),
                                 "n": len(yc)}
    # 旧目标：reg_x 在 REG69 孤立损伤上训练 → 预测条件损伤
    RX, Ry, Rg = [], [], []
    for F in sorted(ctx):
        p = os.path.join(DEST, "REG69_f%d.json" % F)
        if not os.path.exists(p):
            continue
        RG = jl(p)
        me = np.load(os.path.join(DEST, "ME69_f%d.npy" % F))
        for rr, v in RG["regions"].items():
            rr = int(rr)
            for tag, dr in (("up", -1), ("dn", 1)):
                val = v["D"].get(tag)
                if val is None:
                    continue
                x = ALG.reg_x(me, rr, tag, dr)
                if x is None:
                    continue
                RX.append(x)
                Ry.append((val - v["D"]["nom"]) / v["D"]["nom"] * 100)
                Rg.append(rr)
    RX, Ry = np.array(RX, float), np.array(Ry, float)
    pred = np.full(len(yc), np.nan)
    beta_old = lin(RX, Ry)                     # 全部孤立数据（旧协议）
    pred = Xc @ beta_old
    print("  %-16s R² %+0.3f  ρ %+0.3f  （在孤立目标上训练、预测条件目标）"
          % ("旧目标迁移", CX.r2(yc, pred), CX.spearman(yc, pred)))
    out["stageB_old"] = {"r2": CX.r2(yc, pred), "rho": CX.spearman(yc, pred),
                         "beta": beta_old.tolist()}

    json.dump(out, open(os.path.join(DEST, "MODEL70.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("\nsaved MODEL70.json")


if __name__ == "__main__":
    main()

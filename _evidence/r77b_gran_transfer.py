# -*- coding: utf-8 -*-
"""R77-B · §5-C 粒度与布局价值（布局迁移曲线）。

要回答的问题
------------
"在高分辨率测量下优良的布局，能否迁移到低分辨率测量下？"

做法（避免笛卡尔积）
--------------------
1. **单区价值**：对每个区域 r、每个测量算子 X，用**同一个**线性解码器
   （闭式岭，α 固定，只喂该区读数）算 test 误差 ⇒ `err_X[r]`。
   这给出"该区在 X 下有多值钱"的排序。
2. **布局排序**：按 `err_X` 升序取 top-k 得到 `layout_X(k)`，这是"纯 X 口径下最优的布局"。
3. **迁移**：用算子 Y 的实际测量去评估 `layout_X(k)` ⇒ `transfer[X→Y]`。
   若 `X=full` 选出的布局在 `Y=point` 下仍优于 `point` 自己选的布局（或接近），
   则"高分辨率布局可迁移低分辨率"。
4. **排序一致性**：`err_X` 与 `err_Y` 的 Spearman ρ 与 top-k 重合率。

注意
----
- 这里的"最优布局"是**线性代理下的单区加性排序**，不是联合最优；只用于回答
  "排序是否随粒度重排"，不能当成最优布局搜索算法。
- α 固定为 1.0，所有算子同一取值，不做逐算子调参（否则迁移性被调参掩盖）。
- 报告里必须写清：`region_mean` 是**标准化对数压力**的区域均值。

用法
----
>>> python r77b_gran_transfer.py --folds 0,1,2,3,4 --ks 4,8,12
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r77_measure as M            # noqa: E402
import r77_stats as ST             # noqa: E402
import r77_train as T              # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KINDS = ("point", "region_mean", "sub2x2", "region_stats", "full")
ALPHA = 1.0


def _ridge_err(Xtr, Ytr, Xte, Yte, Vte):
    n, nj, nd = Ytr.shape
    Ytr = Ytr.reshape(len(Ytr), -1)
    Yte = Yte.reshape(len(Yte), -1)
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    A = np.concatenate([(Xtr - mu) / sd, np.ones((len(Xtr), 1))], 1)
    B = np.concatenate([(Xte - mu) / sd, np.ones((len(Xte), 1))], 1)
    d = A.shape[1]
    P = np.eye(d)
    P[-1, -1] = 0.0
    W = np.linalg.solve(A.T @ A + ALPHA * P, A.T @ Ytr)
    pred = (B @ W).reshape(len(Xte), nj, nd)
    return T.frame_err_px(pred, Yte.reshape(len(Xte), nj, nd) * T.DIAG, Vte), pred


def single_region_value(ds, tr, te, prep, kind):
    """返回 (72,) 的该算子下单区误差（px，主体等权）。

    性能：一次测 72 个区，再按区域切列（列是区域优先，
    每区 `PER_READOUT[kind]` 列）。等价于逐区单独测量，但快 72 倍。
    """
    xn_tr = prep.apply_idx(ds.P, tr)
    xn_te = prep.apply_idx(ds.P, te)
    Ytr = T.impute_targets(ds.J[tr] / T.DIAG, ds.V[tr], T.prior_targets(ds, tr))
    Yte = T.impute_targets(ds.J[te] / T.DIAG, ds.V[te], T.prior_targets(ds, tr))
    Xtr_all, _ = M.measure(xn_tr, list(range(72)), kind, source="xn")
    Xte_all, _ = M.measure(xn_te, list(range(72)), kind, source="xn")
    per = M.PER_READOUT[kind]
    out = np.zeros(72)
    for r in range(72):
        sl = slice(r * per, (r + 1) * per)
        e, _p = _ridge_err(Xtr_all[:, sl], Ytr, Xte_all[:, sl], Yte, ds.V[te])
        out[r] = T.subject_equal_error(e, ds.sid[te])[0]
    return out


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else None


def overlap(a, b, k):
    return len(set(np.argsort(a)[:k].tolist()) & set(np.argsort(b)[:k].tolist())) / float(k)


def evaluate_layout(ds, tr, te, prep, kind, layout):
    xn_tr = prep.apply_idx(ds.P, tr)
    xn_te = prep.apply_idx(ds.P, te)
    Ytr = T.impute_targets(ds.J[tr] / T.DIAG, ds.V[tr], T.prior_targets(ds, tr))
    Yte = T.impute_targets(ds.J[te] / T.DIAG, ds.V[te], T.prior_targets(ds, tr))
    Xtr, _ = M.measure(xn_tr, list(layout), kind, source="xn")
    Xte, _ = M.measure(xn_te, list(layout), kind, source="xn")
    e, _ = _ridge_err(Xtr, Ytr, Xte, Yte, ds.V[te])
    return T.subject_equal_error(e, ds.sid[te])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--ks", default="4,8,12")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--out", default="R77B_GRAN_TRANSFER.json")
    a = ap.parse_args()
    import r56_lib as L
    import r77_prep as PR

    ds = L.Data()
    folds = [int(x) for x in a.folds.split(",")]
    ks = [int(x) for x in a.ks.split(",")]
    kinds = a.kinds.split(",")

    per_fold = []
    for f in folds:
        tr, te = ds.folds(5, 0)[f]
        prep = PR.fit_from_ds(ds, tr, f, "outer_train")
        vals = {kd: single_region_value(ds, tr, te, prep, kd) for kd in kinds}
        lay = {kd: np.argsort(vals[kd]).tolist() for kd in kinds}
        trans = {}
        for x in kinds:
            for y in kinds:
                for k in ks:
                    trans["%s->%s|k%d" % (x, y, k)] = evaluate_layout(
                        ds, tr, te, prep, y, lay[x][:k])
        rho = {("%s|%s" % (x, y)): spearman(vals[x], vals[y])
               for x in kinds for y in kinds if x < y}
        ov = {("%s|%s|k%d" % (x, y, k)): overlap(vals[x], vals[y], k)
              for x in kinds for y in kinds if x < y for k in ks}
        per_fold.append({"fold": f, "single_region": {k2: v.tolist() for k2, v in vals.items()},
                         "layouts": {k2: v[:24] for k2, v in lay.items()},
                         "transfer": trans, "spearman": rho, "topk_overlap": ov})
        print("[fold %d] done; rho(point,full)=%.3f" % (f, rho.get("full|point") or float("nan")),
              flush=True)

    keys = per_fold[0]["transfer"].keys()
    agg_t = {}
    for kk in keys:
        arr = np.array([pf["transfer"][kk] for pf in per_fold])
        agg_t[kk] = {"mean": float(arr.mean()),
                     "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "n": len(arr)}
    agg_rho = {}
    for kk in per_fold[0]["spearman"]:
        arr = np.array([pf["spearman"][kk] for pf in per_fold], float)
        agg_rho[kk] = {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1))
                       if len(arr) > 1 else 0.0}
    agg_ov = {}
    for kk in per_fold[0]["topk_overlap"]:
        arr = np.array([pf["topk_overlap"][kk] for pf in per_fold], float)
        agg_ov[kk] = float(arr.mean())

    # 直接回答"高分辨率布局能否迁移低分辨率"
    verdict = {}
    for k in ks:
        for hi, lo in (("full", "point"), ("full", "region_mean"),
                       ("region_mean", "point")):
            hi_lay = "full->point|k%d" % k if (hi, lo) == ("full", "point") else "%s->%s|k%d" % (hi, lo, k)
            own = "%s->%s|k%d" % (lo, lo, k)
            other = "%s->%s|k%d" % (hi, lo, k)
            if other in agg_t and own in agg_t and agg_t[own]["mean"]:
                gap = (agg_t[other]["mean"] - agg_t[own]["mean"]) / agg_t[own]["mean"]
                verdict["%s_layout_on_%s_k%d" % (hi, lo, k)] = {
                    "gap_vs_own_layout_pct": 100 * gap,
                    "verdict": "可迁移" if abs(gap) < 0.01 else ("次优" if gap > 0 else "反超")}

    out = {"version": "r77b-gran-transfer-v1",
           "source": "xn", "alpha": ALPHA,
           "kinds": kinds, "ks": ks,
           "single_region_value": "单区、单一线性解码器（α=1.0）、主体等权误差（px）",
           "transfer": agg_t, "spearman": agg_rho, "topk_overlap": agg_ov,
           "verdict": verdict, "per_fold": per_fold,
           "definitions": {
               "layout_X": "按单区误差升序 top-k；这是线性加性代理排序，不是联合最优",
               "transfer[X->Y]": "用 Y 的实际测量评估 X 选出的布局",
               "spearman": "单区价值排序的秩相关；低相关意味着粒度改变了『哪个区值钱』",
               "caveat": "α 对所有算子固定为 1.0，未逐算子调参",
           }}
    p = os.path.join(DEST, a.out)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""R62-C | sigma 的外层训练集 OOF 标定与概率校准检验（尺度版，单位统一为像素）

协议（严格，无泄漏）：
  1) 外层拆 5 折；fold=f 的外层训练集 T_f 按受试者再切 inner_k 份，
     对每份 i 用 T_f \\ i 训练（--inner i），在 i 上预测 -> T_f 上的 OOF 预测 (pred_in<i>.npz)。
  2) 只用 OOF 的 (误差, sigma) 拟合一个**尺度** a：sigma_cal = a * sigma
     （a 由最小化高斯 NLL 的网格搜索得到）。
  3) 把 a 用到外层测试集的模型输出上，检验 NLL、cov50/80/95、风险排序 AUC。
     标定参数从未接触外层测试集 -> 真样本外检验。

单位：误差与 sigma 全部换算到像素后再比较（sigma = exp(0.5*logvar) * DIAG）。
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r56_lib as L  # noqa: E402
import r63_japi3 as J3  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
KS = [1, 2, 4, 10, 20, 36, 72]
Q = [0.6744898, 1.2815516, 1.9599640]      # cov50 / cov80 / cov95 的正态分位


def nll_of(e, s):
    s = np.maximum(s, 1e-6)
    return float(np.mean(0.5 * (e ** 2 / s ** 2 + 2 * np.log(s) + np.log(2 * np.pi))))


def cov_at(e, s):
    return [float(np.mean(e <= q * s)) for q in Q]


def auc_risk(e, s):
    lab = e > np.median(e)
    if lab.all() or (~lab).all():
        return None
    r = np.argsort(np.argsort(s)) + 1.0
    n1, n0 = lab.sum(), (~lab).sum()
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pair(z, k):
    """返回 (pred_px, sigma_px)，形状 (n,NJ,2) 与 (n,NJ,2)。"""
    pk = "pk%d" % k if ("pk%d" % k) in z.files else ("p%d" % k)
    sk = "ps%d" % k if ("ps%d" % k) in z.files else ("s%d" % k)
    if pk not in z.files or sk not in z.files:
        return None, None
    P = z[pk].astype(np.float64)                    # npz 内已是像素单位
    sig = np.exp(0.5 * z[sk].astype(np.float64)) * J3.DIAG   # log 方差(归一化) -> 像素
    # 各向同性化：与 r63 的 cov_95 口径一致（关节误差范数 vs 逐关节平均 sigma）
    return P, sig.mean(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--inner-tags", default="in0,in1,in2,in3")
    ap.add_argument("--outer-tag", default="")
    ap.add_argument("--lo", type=float, default=0.25)
    ap.add_argument("--hi", type=float, default=8.0)
    ap.add_argument("--n", type=int, default=156)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    grid = np.linspace(a.lo, a.hi, a.n)
    tags = [t for t in a.inner_tags.split(",") if t]

    oof = {}
    for t in tags:
        f = os.path.join(DEST, "pred_%s.npz" % t)
        if not os.path.exists(f):
            print("missing", f)
            continue
        z = np.load(f)
        idx = z["te"]
        gt, vis = ds.J[idx], ds.V[idx] > 0
        for k in KS:
            P, S = pair(z, k)
            if P is None:
                continue
            e = np.linalg.norm(P - gt, axis=-1)
            oof.setdefault(k, []).append((e[vis].ravel(), S[vis].ravel()))

    res = {"fold": a.fold, "inner_tags": tags, "budget": {}}
    print("== OOF 标定（仅用外层训练集；单位=像素）")
    fits = {}
    for k in sorted(oof.keys()):
        e = np.concatenate([x[0] for x in oof[k]])
        s = np.concatenate([x[1] for x in oof[k]])
        nll = [nll_of(e, g * s) for g in grid]
        i = int(np.argmin(nll))
        av = float(grid[i])
        fits[k] = av
        res["budget"]["k%d" % k] = {
            "n": int(len(e)), "a": av,
            "nll_raw": nll_of(e, s), "nll_cal": float(nll[i]),
            "cov_raw": cov_at(e, s), "cov_cal": cov_at(e, av * s),
            "auc": auc_risk(e, s), "auc_cal": auc_risk(e, av * s),
            "e_mean_px": float(e.mean()), "sig_mean_px": float(s.mean())}
        r = res["budget"]["k%d" % k]
        print("  k=%-3d a=%.2f  err %.2f px / sig %.2f px  NLL %.2f->%.2f  "
              "cov95 %.3f->%.3f  cov80 %.3f->%.3f  AUC %.3f"
              % (k, av, r["e_mean_px"], r["sig_mean_px"], r["nll_raw"], r["nll_cal"],
                 r["cov_raw"][2], r["cov_cal"][2], r["cov_raw"][1], r["cov_cal"][1],
                 r["auc"] or float("nan")), flush=True)

    if a.outer_tag:
        fo = os.path.join(DEST, "pred_%s.npz" % a.outer_tag)
        if os.path.exists(fo):
            z = np.load(fo)
            assert np.array_equal(z["te"], te), "外层测试帧不一致"
            gt, vis = ds.J[te], ds.V[te] > 0
            print("== 外层测试集样本外检验（a 来自 OOF）")
            res["outer"] = {}
            for k in sorted(oof.keys()):
                P, S = pair(z, k)
                if P is None:
                    continue
                e = np.linalg.norm(P - gt, axis=-1)[vis]
                s = S[vis]
                av = fits[k]
                r = {"a": av, "nll_raw": nll_of(e, s), "nll_cal": nll_of(e, av * s),
                     "cov_raw": cov_at(e, s), "cov_cal": cov_at(e, av * s),
                     "auc": auc_risk(e, s),
                     "e_mean_px": float(e.mean()), "sig_mean_px": float(s.mean())}
                res["outer"]["k%d" % k] = r
                print("  k=%-3d NLL %.2f->%.2f  cov50 %.3f->%.3f  cov80 %.3f->%.3f  "
                      "cov95 %.3f->%.3f  AUC %.3f"
                      % (k, r["nll_raw"], r["nll_cal"], r["cov_raw"][0], r["cov_cal"][0],
                         r["cov_raw"][1], r["cov_cal"][1], r["cov_raw"][2], r["cov_cal"][2],
                         r["auc"] or float("nan")), flush=True)

    fo = a.out or "CALIB_f%d.json" % a.fold
    with open(os.path.join(DEST, fo), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved", fo)


if __name__ == "__main__":
    main()

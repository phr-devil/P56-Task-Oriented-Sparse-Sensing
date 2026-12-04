# -*- coding: utf-8 -*-
"""R27 P3：TaF 读出结构的任务条件化（独立真值：ATI 六轴）。

1. 读出结构扫描（序列内前 50% 标定 / 后 50% 测试）：shared-k、pertask-k、rot、hyb。
   选点方案三种：
     shared       —— 按通带活动选（跨序列，与任务无关）
     pertask_x    —— 按与目标的相关选，在**其它序列**上算（跨序列，含标度漂移污染）
     pertask_in   —— 按与目标的相关选，在**本序列标定段**上算（部署可行）
2. 标定帧数 → R² 曲线（跨序列 vs 少量序列内标定），用迹启发式 λ 避免小样本病态。
3. 混合读出：固定深读 + 轮转薄读。
"""
from __future__ import annotations

import json
import time

import numpy as np

import r26_phys as P

NAMES = ["Fx", "Fy", "Fz_c", "Tx", "Ty", "Tz"]


def prep(n_seq=24, max_frames=1200):
    seqs = P.load_taf(n_seq=n_seq, max_frames=max_frames)
    for s in seqs:
        ft = s["ft"]
        s["Y"] = np.column_stack([ft[:, 0], ft[:, 1], np.maximum(0.0, -ft[:, 2]),
                                  ft[:, 3], ft[:, 4], ft[:, 5]])
    return seqs


def r2vec(Y, Q):
    return np.array([P.r2(Y[:, k], Q[:, k]) for k in range(Y.shape[1])])


def fit_cal(f_tr, y_tr, f_te):
    """标准化 + 迹启发式 λ：λ_abs = tr(XᵀX)·p/n。小样本不至于爆炸，大样本近似无收缩。"""
    A = np.vstack(f_tr); Y = np.vstack(y_tr)
    st = P.Std().fit(A); ys = P.Std().fit(Y)
    X = np.hstack([st(A), np.ones((A.shape[0], 1))])
    Ys = ys(Y)
    XtX = X.T @ X
    p = X.shape[1]; n = X.shape[0]
    lam = float(np.trace(XtX)) * p / max(n, 1)
    W = np.linalg.solve(XtX + lam * np.eye(p), X.T @ Ys)
    Z = np.hstack([st(f_te), np.ones((f_te.shape[0], 1))])
    return ys.inv(Z @ W)


def corr_top(X, y, k):
    Xc = X - X.mean(0); yc = y - y.mean()
    den = np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum()) + 1e-12
    return np.argsort(-np.abs((Xc * yc[:, None]).sum(0) / den))[:k]


def main():
    t0 = time.time()
    seqs = prep()
    n = len(seqs)
    Xall = np.vstack([s["X"] for s in seqs])
    act = np.abs(Xall).mean(0)
    order_act = np.argsort(-act)
    out = {"db": "TaF", "n_seq": n, "targets": NAMES,
           "protocol": "序列内前 50% 标定 / 后 50% 测试",
           "note": "R² 逐目标；Fz_c = max(0,-Fz) 压缩力；真值来自 ATI 六轴传感器"}

    res = {}
    for S in (18, 36):
        for scheme in ("shared", "pertask_x", "pertask_in"):
            per = []
            for i, te in enumerate(seqs):
                tr = [s for j, s in enumerate(seqs) if j != i]
                T = te["X"].shape[0]; half = T // 2
                pred = np.zeros((T - half, 6))
                for tgt in range(6):
                    if scheme == "shared":
                        idx = order_act[:S]
                    elif scheme == "pertask_x":
                        idx = corr_top(np.vstack([s["X"] for s in tr]),
                                       np.concatenate([s["Y"][:, tgt] for s in tr]), S)
                    else:
                        idx = corr_top(te["X"][:half], te["Y"][:half, tgt], S)
                    pr = fit_cal([te["X"][:half][:, idx]], [te["Y"][:half]],
                                 te["X"][half:][:, idx])
                    pred[:, tgt] = pr[:, tgt]
                per.append(r2vec(te["Y"][half:], pred))
            A = np.array(per)
            key = f"{scheme}{S}"
            res[key] = {"R2_mean": A.mean(0).tolist(), "R2_median": np.median(A, 0).tolist(),
                        "frac_seq_gt0p5": (A > 0.5).mean(0).tolist(), "sensel": S,
                        "R2_q25": np.percentile(A, 25, axis=0).tolist()}
            print(f"  {key:12s} " + " ".join(f"{nm}:{res[key]['R2_median'][k]:+.3f}"
                                             for k, nm in enumerate(NAMES)), flush=True)

    # ---- 轮转与混合
    def rot_groups(S, Pn):
        return [order_act[g * S:(g + 1) * S] for g in range(Pn)]

    for name, nstat, nrotS, Pn in (("rot18x8", 0, 18, 8), ("hyb12+6x8", 12, 6, 8),
                                   ("hyb9+9x8", 9, 9, 8)):
        groups = rot_groups(nrotS, Pn)
        per = []
        for i, te in enumerate(seqs):
            tr = [s for j, s in enumerate(seqs) if j != i]
            T = te["X"].shape[0]; half = T // 2
            pred = np.zeros((T - half, 6))

            def feats(X):
                F = P.rot_feats(X, groups, Pn) if nrotS else np.zeros((X.shape[0], 0))
                if nstat:
                    return np.hstack([X[:, order_act[:nstat]], F])
                return F
            Ftr = [feats(s["X"]) for s in tr]
            Fall = feats(te["X"])
            pr = fit_cal([x[:half] for x in Ftr], [s["Y"][:half] for s in tr], Fall[half:])
            pred[:] = pr
            per.append(r2vec(te["Y"][half:], pred))
        A = np.array(per)
        res[name] = {"R2_mean": A.mean(0).tolist(), "R2_median": np.median(A, 0).tolist(),
                     "frac_seq_gt0p5": (A > 0.5).mean(0).tolist(),
                     "sensel": int(nstat + nrotS)}
        print(f"  {name:12s} " + " ".join(f"{nm}:{res[name]['R2_median'][k]:+.3f}"
                                          for k, nm in enumerate(NAMES)), flush=True)

    # ---- 标定帧数曲线
    curve = {}
    grid = [0, 25, 50, 100, 200, 400]
    for scheme in ("shared", "pertask_in"):
        rows = []
        for nc in grid:
            per = []
            for i, te in enumerate(seqs):
                tr = [s for j, s in enumerate(seqs) if j != i]
                T = te["X"].shape[0]
                ncut = T // 2 if nc == 0 else min(int(nc), T // 2)
                pred = np.zeros((T - ncut, 6))
                for tgt in range(6):
                    idx = (order_act[:18] if scheme == "shared"
                           else corr_top(te["X"][:ncut], te["Y"][:ncut, tgt], 18))
                    if nc == 0:
                        f_tr = [s["X"][:, idx] for s in tr]
                        y_tr = [s["Y"] for s in tr]
                    else:
                        f_tr = [te["X"][:ncut][:, idx]]
                        y_tr = [te["Y"][:ncut]]
                    pr = fit_cal(f_tr, y_tr, te["X"][ncut:][:, idx])
                    pred[:, tgt] = pr[:, tgt]
                per.append(r2vec(te["Y"][ncut:], pred))
            Am = np.array(per)
            rows.append({"n_cal": int(nc), "R2_median": np.median(Am, 0).tolist(),
                         "R2_mean": Am.mean(0).tolist()})
            print(f"  cal {scheme:10s} n_cal={nc:4d} Fz={rows[-1]['R2_median'][2]:+.3f} "
                  f"Fx={rows[-1]['R2_median'][0]:+.3f} Tx={rows[-1]['R2_median'][3]:+.3f}",
                  flush=True)
        curve[scheme] = rows
    out["structures"] = res
    out["calib_curve"] = curve
    out["runtime_s"] = round(time.time() - t0, 1)
    json.dump(out, open("R27P3_TAF.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[TaF] {out['runtime_s']}s -> R27P3_TAF.json", flush=True)


if __name__ == "__main__":
    main()

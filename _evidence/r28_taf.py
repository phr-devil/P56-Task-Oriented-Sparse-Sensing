# -*- coding: utf-8 -*-
"""R28 物理检验（TaF）：绝对标度不可辨识，但归一化结构可跨序列迁移。

背景：R26/R27 已记录 TaF 跨序列绝对标度漂移 2–3 个数量级，绝对 Fz 的跨序列
回归全负。本实验把恒等式的"归一化不变性"搬到物理量上做可证伪检验：

  若跨序列失效的原因是**绝对标度**（共同模），则
  (a) 把输入换成压力份额图、目标换成力方向 / 力比，
  (b) 跨序列 R² 应当由负转正，且接近序列内水平。

协议：序列内（前 50% 训练 / 后 50% 测试）与留一序列（其余序列池化训练）。
量：输入 {raw, share}；目标 {Fz 绝对值, 力方向 3 分量, Fx/Fz 与 Fy/Fz}。
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import r26_phys as P26


def r2(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    ss = ((y - y.mean(0)) ** 2).sum()
    return float(1.0 - ((y - p) ** 2).sum() / max(ss, 1e-12))


def ridge_fit(A, B, lam):
    d = A.shape[1]
    G = A.T @ A + lam * A.shape[0] * np.eye(d)
    G = np.vstack([np.hstack([G, A.sum(0)[:, None]]),
                   np.hstack([A.sum(0)[None, :], np.array([[A.shape[0]]])])])
    rhs = np.vstack([A.T @ B, B.sum(0)[None, :]])
    return np.linalg.solve(G, rhs)


def ridge_pred(A, W):
    return np.hstack([A, np.ones((A.shape[0], 1))]) @ W


def std_fit(A):
    mu = A.mean(0)
    sd = A.std(0)
    floor = 1e-3 * float(np.mean(sd[sd > 0])) if (sd > 0).any() else 1e-9
    sd = np.maximum(sd, floor)
    return mu, sd


def feats(X, mode):
    if mode == "raw":
        return X
    tot = X.sum(1, keepdims=True)
    sh = X / np.maximum(tot, 1e-9)
    if mode == "share":
        return sh
    raise KeyError(mode)


def targ(ft, mode):
    F = ft[:, :3]
    if mode == "fz":
        return ft[:, 2:3]
    if mode == "dir":
        n = np.linalg.norm(F, axis=1, keepdims=True)
        return F / np.maximum(n, 1e-9)
    if mode == "ratio":
        fz = np.maximum(ft[:, 2:3], 1e-6 * np.maximum(ft[:, 2:3].max(), 1e-9))
        return np.clip(np.hstack([ft[:, 0:1] / fz, ft[:, 1:2] / fz]), -5, 5)
    raise KeyError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_seq", type=int, default=24)
    ap.add_argument("--frames", type=int, default=1200)
    ap.add_argument("--cap_cross", type=int, default=2500)
    ap.add_argument("--out", default="R28P_TAF_SCALE.json")
    args = ap.parse_args()
    seqs = P26.load_taf(n_seq=args.n_seq, max_frames=args.frames)
    # 只保留力范数非零的帧
    keep = []
    for s in seqs:
        m = np.linalg.norm(s["ft"][:, :3], axis=1) > 0
        if m.sum() > 200:
            keep.append({"name": s["name"], "X": s["X"][m], "ft": s["ft"][m]})
    out = {"n_seq": len(keep), "configs": {}}

    for fmode in ("raw", "share"):
        for tmode in ("fz", "dir", "ratio"):
            within, cross, cal, seq_scale = [], [], [], []
            for i, s in enumerate(keep):
                F = feats(s["X"], fmode)
                Y = targ(s["ft"], tmode)
                T = F.shape[0]
                h = T // 2
                mu, sd = std_fit(F[:h])
                W = ridge_fit((F[:h] - mu) / sd, Y[:h], 1e-4)
                within.append(r2(Y[h:], ridge_pred((F[h:] - mu) / sd, W)))
                # 留一序列：其余序列池化（每序列截断 cap_cross 帧）
                A, B = [], []
                for j, t in enumerate(keep):
                    if j == i:
                        continue
                    Fj = feats(t["X"], fmode)
                    Yj = targ(t["ft"], tmode)
                    idx = np.linspace(0, Fj.shape[0] - 1,
                                      min(args.cap_cross, Fj.shape[0])).astype(int)
                    A.append(Fj[idx]); B.append(Yj[idx])
                A = np.vstack(A); B = np.vstack(B)
                mu2, sd2 = std_fit(A)
                W2 = ridge_fit((A - mu2) / sd2, B, 1e-4)
                pr = ridge_pred((F - mu2) / sd2, W2)
                cross.append(r2(Y, pr))
                # 诊断：单参数（逐维标量增益）在目标序列前 10% 帧上重标定
                n0 = max(20, T // 10)
                if tmode == "fz":
                    num = float((pr[:n0] * Y[:n0]).sum()); den = float((pr[:n0] ** 2).sum())
                    alpha = num / den if den > 1e-12 else 1.0
                    cal.append(r2(Y[n0:], pr[n0:] * alpha))
                else:
                    cal.append(float("nan"))
                seq_scale.append(float(np.median(np.abs(Y))))
            w = np.array(within); c = np.array(cross)
            ca = np.array(cal, float)
            out["configs"][f"{fmode}|{tmode}"] = {
                "recal_med": float(np.nanmedian(ca)) if np.isfinite(ca).any() else None,
                "within_med": float(np.median(w)), "within_mean": float(w.mean()),
                "cross_med": float(np.median(c)), "cross_mean": float(c.mean()),
                "cross_pos_frac": float((c > 0).mean()), "n": int(len(w)),
                "corr_cross_scale": float(np.corrcoef(np.log10(np.maximum(seq_scale, 1e-12)),
                                                      c)[0, 1]) if len(c) > 3 else None,
            }
            print(f"  {fmode:5s}|{tmode:5s} within R2 med {np.median(w):+.3f} "
                  f"| cross R2 med {np.median(c):+.3f} (pos {int((c > 0).sum())}/{len(c)})"
                  + (f" | 1-param recal {np.nanmedian(ca):+.3f}" if np.isfinite(ca).any() else ""),
                  flush=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("->", args.out)


if __name__ == "__main__":
    main()

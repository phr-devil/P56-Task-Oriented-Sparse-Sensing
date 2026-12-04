# -*- coding: utf-8 -*-
"""R55C | 为什么"读能量最大的区域"不一定更好：选择集的信息含量诊断

不训练新策略，只对已用选择集（center / oracle / random）度量
"被读区内线性可解码的姿态信息量"，并对照 100% 读出的线性上界。

做法: 每区取均值压力与标准差 -> k 或 2k 维特征；岭回归（嵌套选 alpha）
      预测 14 关节坐标（28 维）；在同一测试折的同一半/半划分下报告 R^2。
"""
import json
import os

import numpy as np

import r55_sparse as SP
import r56_lib as L

OUTD = L.OUTD
NR, NC = 12, 6




def feats(P, sel):
    """与「选了哪几个区」无关的对齐表示: 72 区均值/标准差乘以读入指示 + 指示本身。

    这样线性探针只能通过**真正读到的区**获取信息，且不同帧选的区不同不会造成列错位。
    返回 (n, 216)。
    """
    n = len(P)
    mu = np.zeros((n, NR * NC), np.float32)
    sd = np.zeros((n, NR * NC), np.float32)
    ind = np.zeros((n, NR * NC), np.float32)
    for r in range(NR):
        for c in range(NC):
            rid = r * NC + c
            blk = P[:, r * 16:(r + 1) * 16, c * 14:(c + 1) * 14].reshape(n, -1)
            mu[:, rid] = blk.mean(1)
            sd[:, rid] = blk.std(1)
            ind[:, rid] = (sel == rid).any(1)
    return np.concatenate([mu * ind, sd * ind, ind], 1)


class Ridge:
    def __init__(self, alpha):
        self.a = alpha

    def fit(self, X, Y):
        self.mx, self.my = X.mean(0), Y.mean(0)
        Xc = X - self.mx
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.W = Vt.T @ ((s / (s ** 2 + self.a))[:, None] * (U.T @ (Y - self.my)))
        return self

    def predict(self, X):
        return (X - self.mx) @ self.W + self.my


def r2(pred, y):
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def probe(X, Y, tr, te, alphas=(0.01, 0.1, 1, 10, 100, 1000)):
    best = None
    idx = np.arange(len(tr))
    for a in alphas:
        errs = []
        for f in range(3):
            h = idx % 3 == f
            m = Ridge(a).fit(X[tr][~h], Y[tr][~h])
            errs.append(r2(m.predict(X[tr][h]), Y[tr][h]))
        s = float(np.mean(errs))
        if best is None or s > best[0]:
            best = (s, a)
    m = Ridge(best[1]).fit(X[tr], Y[tr])
    return round(r2(m.predict(X[te]), Y[te]), 4), best[1]


def main():
    d = L.Data()
    P = d.P.astype(np.float32)
    J = d.J.reshape(len(P), -1).astype(np.float32)
    tr, te = d.folds(5, 0)[0]
    E = SP.region_energy(P[te]); Etr = SP.region_energy(P[tr]).mean(0)
    n = len(te); half = n // 2
    a_idx = np.arange(half); b_idx = np.arange(half, n)
    out = {"note": "线性可解码姿态信息量（岭回归 R^2，14 关节坐标 28 维）", "budget": {}}
    # 100% 读出上界（用全集 72 区）
    fall = feats(P[te], np.tile(np.arange(NR * NC), (n, 1)))
    ref, _ = probe(fall, J[te], a_idx, b_idx)
    out["linear_r2_full"] = ref
    print("100%% readout linear R^2 = %.4f" % ref, flush=True)
    for b in (0.05, 0.14, 0.28, 0.50):
        k = L.kof(b)
        sel = {"center": np.tile(SP.sel_center(k, Etr), (n, 1)),
               "oracle": SP.sel_oracle(k, E),
               "random": SP.sel_random(k, n, np.random.RandomState(0))}
        row = {}
        for nm, s in sel.items():
            X = feats(P[te], s)
            r, a = probe(X, J[te], a_idx, b_idx)
            row[nm] = {"lin_r2": r, "alpha": a, "frac_of_full": round(r / ref, 3) if ref > 0 else None}
        out["budget"]["%.2f" % b] = row
        print("b=%.2f  " % b + "  ".join(
            "%-6s R2 %.3f (%.0f%% of full)" % (nm, v["lin_r2"], 100 * (v["frac_of_full"] or 0))
            for nm, v in row.items()), flush=True)
    with open(os.path.join(OUTD, "RANK.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved RANK.json")


if __name__ == "__main__":
    main()

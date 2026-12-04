# -*- coding: utf-8 -*-
"""R55C | 神谕泄漏诊断：oracle 选点的优势里有多少来自"掩码本身"

背景：oracle 选点是拿**同一帧的真实压力场**算能量再取 top-k。因此在部署时不可得。
更麻烦的是：被保留下来的二值掩码本身就是一张"人体大致在哪"的粗布局图，
而这张图也是用真值算出来的。于是 oracle 曲线同时混了两件事：
  (a) 读到了关键区域（真实的选点收益）
  (b) 掩码通道泄漏了姿态位置（不是读点收益，而是标签旁路）

两部分测法：
A. 无模型（岭回归探针）—— 把特征拆成 {指示} / {读到的压力} / {指示+压力}，
   看 oracle 的高 R^2 有多少能由 72 位指示单独解释。不涉及任何训练。
B. 有模型（已训练 mask 模型，压力通道全部置零，只留掩码）——
   与"压力与掩码都为零"的无信息基线比较，算出掩码单独兑现的比例。
"""
import argparse
import json
import os

import numpy as np

import r55_sparse as SP
import r56_lib as L

OUTD = L.OUTD
NR, NC = 12, 6
BUD = (0.05, 0.14, 0.28, 0.50)


def _blocks(P):
    n = len(P)
    mu = np.zeros((n, NR * NC), np.float32)
    sd = np.zeros((n, NR * NC), np.float32)
    for r in range(NR):
        for c in range(NC):
            rid = r * NC + c
            blk = P[:, r * 16:(r + 1) * 16, c * 14:(c + 1) * 14].reshape(n, -1)
            mu[:, rid] = blk.mean(1)
            sd[:, rid] = blk.std(1)
    return mu, sd


def feats3(P, sel, mu, sd):
    """返回三组特征：仅指示 / 仅读到的压力 / 两者并用"""
    n = len(P)
    ind = np.zeros((n, NR * NC), np.float32)
    for r in range(NR):
        for c in range(NC):
            rid = r * NC + c
            ind[:, rid] = (sel == rid).any(1)
    rd = np.concatenate([mu * ind, sd * ind], 1)
    return {"ind": ind, "read": rd, "both": np.concatenate([rd, ind], 1)}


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
    idx = np.arange(len(tr))
    best = None
    for a in alphas:
        sc = []
        for f in range(3):
            h = idx % 3 == f
            m = Ridge(a).fit(X[tr][~h], Y[tr][~h])
            sc.append(r2(m.predict(X[tr][h]), Y[tr][h]))
        s = float(np.mean(sc))
        if best is None or s > best[0]:
            best = (s, a)
    m = Ridge(best[1]).fit(X[tr], Y[tr])
    return round(r2(m.predict(X[te]), Y[te]), 4), best[1]


def part_probe():
    d = L.Data()
    P = d.P.astype(np.float32)
    J = d.J.reshape(len(P), -1).astype(np.float32)
    tr, te = d.folds(5, 0)[0]
    E = SP.region_energy(P[te])
    Etr = SP.region_energy(P[tr]).mean(0)
    n = len(te)
    half = n // 2
    a_idx, b_idx = np.arange(half), np.arange(half, n)
    mu, sd = _blocks(P[te])

    sels = {"full": np.tile(np.arange(NR * NC), (n, 1)),
            "center": None, "oracle": None, "random": None, "none": np.zeros((n, 0), int)}
    out = {"note": "岭回归 R^2：把掩码指示与读到的压力分开度量", "budget": {}}
    for b in BUD:
        k = L.kof(b)
        sels["center"] = np.tile(SP.sel_center(k, Etr), (n, 1))
        sels["oracle"] = SP.sel_oracle(k, E)
        sels["random"] = SP.sel_random(k, n, np.random.RandomState(0))
        row = {}
        for nm in ("none", "center", "random", "oracle", "full"):
            F = feats3(P[te], sels[nm], mu, sd)
            r = {}
            for part in ("ind", "read", "both"):
                r[part] = probe(F[part], J[te], a_idx, b_idx)[0]
            row[nm] = r
        out["budget"]["%.2f" % b] = row
        print("b=%.2f " % b + "  ".join(
            "%s[ind %.3f read %.3f both %.3f]" % (nm, v["ind"], v["read"], v["both"])
            for nm, v in row.items()), flush=True)
    # 全读出（无掩码概念）作为上界：both 与 read 相同
    F = feats3(P[te], sels["full"], mu, sd)
    out["full_readout_r2"] = probe(F["read"], J[te], a_idx, b_idx)[0]
    print("full readout R^2 = %.4f" % out["full_readout_r2"], flush=True)
    return out


def part_model(folds=(0, 1, 2)):
    out = {"note": "压力通道全置零、只留掩码时的模型误差（mask* 检查点，无新训练）", "folds": {}}
    for f in folds:
        m = L.load_pose("mask_f%d_s0" % f)
        if m is None:
            print("skip fold", f, flush=True)
            continue
        e_none, cell_none, _ = L.eval_budget(m, f, 0.05, "none", mask_only=True)
        row = {"none": {"err": round(e_none, 5), "cell": round(cell_none, 2)}}
        for b in BUD:
            for pol in ("center", "random", "oracle"):
                ep, _, _ = L.eval_budget(m, f, b, pol)
                em, _, _ = L.eval_budget(m, f, b, pol, mask_only=True)
                row.setdefault("%.2f" % b, {})[pol] = {
                    "err_pressure": round(ep, 5), "err_mask_only": round(em, 5),
                    "leak_share": round((e_none - em) / max(1e-9, e_none - ep), 3)}
        out["folds"]["%d" % f] = row
        print("fold %d none=%.5f  " % (f, e_none) + "  ".join(
            "b%s %s p%.5f m%.5f leak%.0f%%" % (b, pol,
                                               v["err_pressure"], v["err_mask_only"],
                                               100 * v["leak_share"])
            for b in row if b != "none" for pol, v in row[b].items()), flush=True)
    return out


def main(a):
    fp = os.path.join(OUTD, "LEAK.json")
    res = {}
    if os.path.exists(fp):
        try:
            res = json.load(open(fp, encoding="utf-8"))
        except Exception:
            res = {}
    if a.part in ("probe", "both"):
        res["probe"] = part_probe()
    if a.part in ("model", "both"):
        res["model"] = part_model()
    L.jdump(res, "LEAK.json")
    print("saved LEAK.json (keys: %s)" % list(res))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", default="both", choices=["probe", "model", "both"])
    main(p.parse_args())

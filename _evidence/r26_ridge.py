# -*- coding: utf-8 -*-
"""R26 Branch A（线性版）：全覆盖读数的空间/时空反演（Ridge）。

动机：k=1 的逐区仿射 `max(a_r x_r + b_r, 0)` 是**逐区独立**的拟合，浪费了
「多个区同时受力」这一跨区信息。全覆盖给出 18 维读数向量，天然可以解一个
线性反问题：  y = W x + c   （W: 18x18），或时空版 y_t = W1 x_t + W2 y_{t-1} + c。

全部只用训练折拟合（内层留一选 lambda）；部署只用合法读数与历史。
"""
from __future__ import annotations

import numpy as np


def _ridge(X, Y, lam):
    n, d = X.shape
    A = X.T @ X + lam * np.eye(d)
    A[-1, -1] -= lam                      # 截距列不惩罚
    B = X.T @ Y
    return np.linalg.solve(A, B)


def build_xy(seqs, sub, a, b, prior, nreg, max_frames=200, seed=0, lags=(1,)):
    """返回 (X, Y, F) 其中 X 含 [meas, (opts) y_prev]，F 为帧 id（用于内层切分）。"""
    rng = np.random.default_rng(seed)
    Xs, Ys, Fs = [], [], []
    for si, (Rt, Xr) in enumerate(seqs):
        y = np.asarray(Rt, float)
        W = y.shape[1]
        if W < 8:
            continue
        M = y.sum(axis=0)
        ok = np.where(M > 0)[0]
        if ok.size < 8:
            continue
        take = ok if ok.size <= max_frames else np.sort(rng.choice(ok, max_frames, replace=False))
        meas = np.zeros((nreg, W), float)
        for r in range(nreg):
            if len(sub[r]) == 0:
                meas[r] = prior[r]
                continue
            s = np.asarray(Xr[np.asarray(sub[r], int), :].sum(axis=0), float)
            meas[r] = np.maximum(a[r] * s + b[r], 0.0)
        for t in take:
            feats = [meas[:, t]]
            for _L in lags:
                feats.append(meas[:, max(t - _L, 0)])
            feats.append(np.ones(1))
            Xs.append(np.concatenate(feats))
            Ys.append(y[:, t])
            Fs.append(si * 100000 + t)
    if not Xs:
        return None
    return np.array(Xs), np.array(Ys), np.array(Fs)


class SpatialRidge:
    """y_hat = W [meas; (meas_{t-L}); 1]，逐帧全覆盖解码。"""

    name = "sridge2"

    def __init__(self, prior, sd=None, a=None, b=None, lags=(1,), lam_grid=(0.01, 0.1, 1.0, 10.0, 100.0)):
        self.prior = np.asarray(prior, float)
        self.sd = np.zeros_like(self.prior) if sd is None else np.asarray(sd, float)
        self.nreg = self.prior.size
        self.lags = tuple(lags)
        self.lam_grid = lam_grid
        self.W = None
        self.lam = None
        self.reset()

    def reset(self):
        self.last = self.prior.copy()
        self.hist = [self.prior.copy() for _ in self.lags]
        self.t = 0

    def _x(self, meas):
        f = [np.asarray(meas, float)]
        for i in range(len(self.lags)):
            f.append(self.hist[i])
        f.append(np.ones(1))
        return np.concatenate(f)

    def fit(self, seqs, sub, a, b, prior, max_frames=200, seed=0, n_inner=4):
        d = build_xy(seqs, sub, a, b, prior, self.nreg, max_frames=max_frames,
                     seed=seed, lags=self.lags)
        if d is None:
            return self
        X, Y, F = d
        best = (np.inf, None, None)
        for lam in self.lam_grid:
            errs = []
            for k in range(n_inner):
                tr = (F % n_inner) != k
                te = ~tr
                if tr.sum() < 20 or te.sum() < 5:
                    continue
                Wk = _ridge(X[tr], Y[tr], lam)
                P = np.maximum(X[te] @ Wk, 0.0)
                # 份额空间 L1（与 M4a 同口径的相对量）
                pm = P.sum(axis=1, keepdims=True)
                ym = Y[te].sum(axis=1, keepdims=True)
                okm = (pm[:, 0] > 0) & (ym[:, 0] > 0)
                if okm.sum() == 0:
                    continue
                errs.append(float(np.abs(P[okm] / pm[okm] - Y[te][okm] / ym[okm]).mean()))
            if errs and np.mean(errs) < best[0]:
                best = (float(np.mean(errs)), lam, None)
        self.lam = best[1] if best[1] is not None else 1.0
        self.W = _ridge(X, Y, self.lam)
        self.inner_err = best[0]
        return self

    def decode(self, rd, mask, st=None):
        meas = self.prior.copy()
        for r, v in rd.items():
            meas[r] = v
        x = self._x(meas)
        out = np.maximum(x @ self.W, 0.0) if self.W is not None else np.maximum(meas, 0.0)
        # 更新历史：hist[0] = 上一帧读数，hist[1] = 上上帧 ...
        self.hist = [meas.copy()] + self.hist[:-1]
        self.last = out.copy()
        self.t += 1
        return out

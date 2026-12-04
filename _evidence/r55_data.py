# -*- coding: utf-8 -*-
"""R55 | SLP 卧床压力 -> 14 关节 数据层（真实数据，受试者隔离）

数据快照: _data_staging/R55/slp_cache.npz
  P (N,192,84) uint8   压力计数
  J (N,14,2)  float16  关节在压力栅格 (col,row)
  V (N,14)    uint8    可视野
  sid/cov/frm/site
来源: 项目 55 的 runs/r32/slp_cache.npz（由 SLP v2022 原始 danaLab 102 人构建），
本项目只读复制并记录 sha256。许可: SLP 允许非商业科研使用（项目 55 r24 审计）。
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NPZ = os.path.join(ROOT, "_data_staging", "R55", "slp_cache.npz")
R, C = 192, 84
NJ = 14
JOINT_NAMES = ["Head", "Neck", "Thorax", "Waist", "Hip", "LThigh", "LShin",
               "LFoot", "RThigh", "RShin", "RFoot", "LHand", "RHand", "?"]


class SLP:
    def __init__(self, path=NPZ):
        z = np.load(path)
        self.P = z["P"]
        self.J = z["J"].astype(np.float32)
        self.V = z["V"].astype(np.float32)
        self.sid = z["sid"].astype(np.int32)
        self.cov = z["cov"].astype(np.int32)
        self.frm = z["frm"].astype(np.int32)
        self.site = z["site"].astype(np.int32)
        self.n = len(self.P)
        # 输入标度：log1p 压缩尖峰，除以 log1p(64) 使常规接触区落在 O(1)
        self.x = (np.log1p(self.P.astype(np.float32)) / np.log1p(64.0)).astype(np.float32)
        self.mu = float(self.x.mean())
        self.sd = float(self.x.std())

    def folds(self, k=5, seed=0):
        subs = np.unique(self.sid)
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(subs))
        out = []
        for f in range(k):
            te = set(subs[perm[f::k]].tolist())
            m = np.array([s in te for s in self.sid])
            out.append((np.where(~m)[0], np.where(m)[0]))
        return out

    def heat(self, idx, sigma=3.0, scale=1):
        """返回 (n,14,H*scale? ) 全分辨率热图：H=R, W=C（scale 保留接口）。"""
        J = self.J[idx]
        V = self.V[idx]
        H, W = R // scale, C // scale
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        hm = np.zeros((len(idx), NJ, H, W), np.float32)
        for j in range(NJ):
            cx = J[:, j, 0] / scale
            cy = J[:, j, 1] / scale
            d2 = (xx[None] - cx[:, None, None]) ** 2 + (yy[None] - cy[:, None, None]) ** 2
            hm[:, j] = np.exp(-d2 / (2 * sigma ** 2)) * V[:, j, None, None]
        return hm


def soft_argmax(hm):
    """hm: (n,14,H,W) -> (n,14,2) 坐标（像素单位）。全局 soft-argmax（会受平坦背景拖累，仅作对照）。"""
    n, J, H, W = hm.shape
    p = hm.reshape(n, J, -1)
    p = p - p.max(-1, keepdims=True)
    e = np.exp(p)
    e /= e.sum(-1, keepdims=True)
    idx = np.arange(H * W)
    yy = (idx // W).astype(np.float32)
    xx = (idx % W).astype(np.float32)
    cy = (e * yy).sum(-1)
    cx = (e * xx).sum(-1)
    return np.stack([cx, cy], -1)


def decode(hm, win=5, thr=0.25):
    """argmax + 局部阈值化质心（亚像素）。实测比全局 soft-argmax 低 2.7 倍误差。"""
    n, J, H, W = hm.shape
    flat = hm.reshape(n, J, -1)
    am = flat.argmax(-1)
    ay, ax = am // W, am % W
    out = np.zeros((n, J, 2), np.float32)
    r = win // 2
    for j in range(J):
        ys = np.clip(ay[:, j][:, None] + np.arange(-r, r + 1)[None], 0, H - 1)
        xs = np.clip(ax[:, j][:, None] + np.arange(-r, r + 1)[None], 0, W - 1)
        yy = np.repeat(ys, win, 1)
        xx = np.tile(xs, (1, win))
        v = hm[np.arange(n)[:, None], j, yy, xx]
        v = np.maximum(v - thr * v.max(1, keepdims=True), 0)
        s = v.sum(1, keepdims=True) + 1e-9
        out[:, j, 0] = (v * xx).sum(1) / s[:, 0]
        out[:, j, 1] = (v * yy).sum(1) / s[:, 0]
    return out


def joint_err(pred, gt, vis, norm=True):
    """pred/gt (n,14,2); 返回逐关节欧氏误差（norm=True 时除以压力栅格对角线）。"""
    d = np.linalg.norm(pred - gt, axis=-1)
    if norm:
        d = d / np.sqrt(R ** 2 + C ** 2)
    d = np.where(vis > 0, d, np.nan)
    return d


def region_map(nreg=(12, 6)):
    """把 192x84 划成 (rows,cols) 个区域，返回每像素区域 id。"""
    nr, nc = nreg
    rid = np.zeros((R, C), np.int32)
    rb = np.linspace(0, R, nr + 1).astype(int)
    cb = np.linspace(0, C, nc + 1).astype(int)
    for i in range(nr):
        for j in range(nc):
            rid[rb[i]:rb[i + 1], cb[j]:cb[j + 1]] = i * nc + j
    return rid, (rb, cb)


def apply_mask_batch(x, keep):
    """x: (n,H,W) float; keep: (n,H,W) bool -> 掩掉未读位置（置为 0=无接触）。"""
    return x * keep.astype(np.float32)


if __name__ == "__main__":
    ds = SLP()
    print("n=%d subjects=%d" % (ds.n, len(np.unique(ds.sid))))
    print("x mean %.4f sd %.4f p99 %.3f" % (ds.mu, ds.sd, float(np.percentile(ds.x, 99))))
    fl = ds.folds(5, 0)
    for i, (tr, te) in enumerate(fl):
        print("fold%d train %d test %d subj %d" % (i, len(tr), len(te), len(set(ds.sid[te].tolist()))))

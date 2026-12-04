# -*- coding: utf-8 -*-
"""R55 | 原创算法：任务输出 Fisher 的 D-最优感测区域选择（TF-D-opt）

动机（与本项目 R29 的 VoI 一脉相承，但落在真实任务上）：
  常见的"敏感度选点"按单区影响排序（saliency），会重复选同一块高影响区域，
  忽略区域之间的**功能冗余**。真正决定位姿可辨识性的是所选区域对**输出**的
  联合 Fisher 信息：  F(S) = Σ_{r∈S} C_r ,  C_r = J_r J_rᵀ ∈ R^{28x28}
  其中 J_r = ∂ŷ/∂x_r。D-最优准则 max logdet(F(S)+εI) 是次模的，贪心可达 (1-1/e)。

估计：对区域 r 施加 T 个 Rademacher 探针 δ，用 Δy = f(x+δ_r)-f(x) 估 C_r ≈ mean(Δy Δyᵀ)。
代价：72 区 x T 次前向，与训练无关，无需标签。
"""
import json
import os

import numpy as np
import torch

from r55_data import NJ, R, C

NRG = 72
RB = np.linspace(0, R, 13).astype(int)
CB = np.linspace(0, C, 7).astype(int)


def region_slices():
    out = []
    for i in range(12):
        for j in range(6):
            out.append((slice(RB[i], RB[i + 1]), slice(CB[j], CB[j + 1])))
    return out


RS = region_slices()


@torch.no_grad()
def output_cov(model, xb, nprobe=4, seed=0, amp=0.25):
    """返回 C (72,28,28)：各区对输出的一阶敏感协方差。xb: (n,1,R,C) tensor on cuda"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    model.eval()
    out = np.zeros((len(RS), 2 * NJ, 2 * NJ), np.float64)
    def summ(h):
        n, J, H, W = h.shape
        idx = torch.arange(H * W, device=h.device, dtype=torch.float32)
        p = h.reshape(n, J, -1)
        p = p / (p.sum(-1, keepdim=True) + 1e-6)
        cx = (p * (idx % W)).sum(-1)
        cy = (p * (idx // W)).sum(-1)
        return torch.cat([cx, cy], 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y0 = summ(model(xb).float()).cpu().numpy().astype(np.float64)
    cnt = 0
    for r, (si, sj) in enumerate(RS):
        acc = np.zeros((2 * NJ, 2 * NJ), np.float64)
        for t in range(nprobe):
            d = (torch.randint(0, 2, (xb.shape[0], 1, si.stop - si.start, sj.stop - sj.start),
                               generator=g).float() * 2 - 1) * amp
            xp = xb.clone()
            xp[:, :, si, sj] = xp[:, :, si, sj] + d.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y1 = summ(model(xp).float()).cpu().numpy().astype(np.float64)
            dy = y1 - y0
            acc += dy.T @ dy / max(1, len(dy))
        out[r] = acc
        cnt += 1
    return out / max(1, nprobe)


def greedy_dopt(C, k, eps=1e-3):
    """贪心最大化 logdet(Σ_{r∈S} C_r + eps I)。返回选中区索引。"""
    d = C.shape[1]
    M = np.eye(d) * eps
    sel = []
    cand = list(range(len(C)))
    for _ in range(k):
        best, bi = -1e18, -1
        for r in cand:
            trial = M + C[r]
            sign, ld = np.linalg.slogdet(trial)
            if sign <= 0:
                continue
            if ld > best:
                best, bi = ld, r
        sel.append(bi)
        M = M + C[bi]
        cand.remove(bi)
    return np.array(sel)


def saliency(C):
    return np.array([np.trace(C[r]) for r in range(len(C))])


def build(model, x, x0, idx, k, nprobe=4, seed=0, nfr=120):
    """离线一次：返回 (sel_dopt, sel_sal, C)"""
    sub = idx[:: max(1, len(idx) // nfr)][:nfr]
    xb = torch.from_numpy(x[sub]).unsqueeze(1).cuda()
    Cm = output_cov(model, xb, nprobe=nprobe, seed=seed)
    return greedy_dopt(Cm, k), np.argsort(-saliency(Cm))[:k], Cm

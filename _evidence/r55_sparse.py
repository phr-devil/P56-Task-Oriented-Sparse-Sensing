# -*- coding: utf-8 -*-
"""R55 | 稀疏读出策略：均匀 / 随机 / 先验 / 预言 / 功能敏感度(FSS) / 两阶段自适应

区域网格 12x6 = 72 区（每区 16x14 感测单元）。预算 B 以"读到的感测单元占比"计，
区域级策略取 k=round(B*72) 个区。
"""
import json
import os

import numpy as np

from r55_data import C, R

NR, NC = 12, 6
NRG = NR * NC
RB = np.linspace(0, R, NR + 1).astype(int)
CB = np.linspace(0, C, NC + 1).astype(int)


def region_id():
    rid = np.zeros((R, C), np.int32)
    for i in range(NR):
        for j in range(NC):
            rid[RB[i]:RB[i + 1], CB[j]:CB[j + 1]] = i * NC + j
    return rid


RID = region_id()
RMASK = [(RID == k) for k in range(NRG)]


def mask_from_regions(sel):
    """sel: (n,k) 区域索引 -> (n,R,C) bool"""
    m = np.zeros((len(sel), R, C), bool)
    for i, s in enumerate(sel):
        for k in s:
            m[i][RMASK[k]] = True
    return m


def budget_k(budget):
    return max(1, int(round(budget * NRG)))


def sel_uniform(k):
    """确定性均匀铺开：按 (i*NC+j) 的固定分层顺序取前 k 个。"""
    order = []
    for d in range(NR + NC):
        for i in range(NR):
            j = d - i
            if 0 <= j < NC:
                order.append(i * NC + j)
    return np.array(order[:k])


def sel_center(k, meanE):
    return np.argsort(-meanE)[:k]


def sel_random(k, n, rng):
    return np.stack([rng.choice(NRG, k, replace=False) for _ in range(n)])


def sel_oracle(k, energy):
    """energy (n,NRG) 逐帧压力能量；预言上界（用真值场，仅作上界）。"""
    return np.argsort(-energy, 1)[:, :k]


def region_energy(P):
    """P (n,192,84) uint8 -> (n,72) 每区总压力"""
    e = np.zeros((len(P), NRG), np.float32)
    for k in range(NRG):
        e[:, k] = P[:, RMASK[k]].sum(1)
    return e


def occlusion_sensitivity(model, x, idx, nj=14, nsub=400, bs=64):
    """区域遮挡敏感度：把某区置 0 后关节预测的位移（像素）。

    返回 (72,) 平均位移；这就是"功能敏感度"，与任务输出直接挂钩。
    """
    import torch

    from r55_data import decode

    sub = idx[:: max(1, len(idx) // nsub)][:nsub]
    xb = torch.from_numpy(x[sub]).unsqueeze(1).cuda()
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = decode(model(xb).float().cpu().numpy())
    imp = np.zeros(NRG, np.float32)
    for k in range(NRG):
        xm = xb.clone()
        xm[:, :, RMASK[k]] = 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            p = decode(model(xm).float().cpu().numpy())
        imp[k] = float(np.nanmean(np.linalg.norm(p - base, axis=-1)))
    return imp


class Scout:
    """两阶段：先读 k_scout 个固定"侦察区"，用岭回归预测全区能量，再补选其余区。"""

    SCOUT = [2 * NC + 2, 5 * NC + 2, 8 * NC + 2]  # 纵向中列三点

    def __init__(self, energy, nscout=None):
        self.sc = np.array(self.SCOUT if nscout is None else nscout)
        X = energy[:, self.sc]
        Y = energy
        X1 = np.concatenate([X, np.ones((len(X), 1))], 1)
        self.W = np.linalg.solve(X1.T @ X1 + 1e-3 * np.eye(X1.shape[1]), X1.T @ Y)

    def predict(self, energy_frame):
        """只用侦察区读数 -> 全区能量预测 (n,NRG)。"""
        X1 = np.concatenate([energy_frame[:, self.sc], np.ones((len(energy_frame), 1))], 1)
        return X1 @ self.W

    def select(self, k, energy_frame):
        n = len(energy_frame)
        if k <= len(self.sc):
            return np.tile(self.sc[:k], (n, 1))
        s = np.tile(self.sc, (n, 1))
        pred = self.predict(energy_frame)
        pred[:, self.sc] = -1e9
        rest = np.argsort(-pred, 1)[:, : k - len(self.sc)]
        return np.concatenate([s, rest], 1)


def build(policy, budget, n, rng, ctx):
    """返回 (n,k) 区域索引。ctx 提供 meanE/energy/model 等。"""
    k = budget_k(budget)
    if policy == "uniform":
        return np.tile(sel_uniform(k), (n, 1))
    if policy == "center":
        return np.tile(sel_center(k, ctx["meanE"]), (n, 1))
    if policy == "random":
        return sel_random(k, n, rng)
    if policy == "oracle":
        return sel_oracle(k, ctx["energy"])
    if policy == "fss":
        return np.tile(sel_center(k, ctx["sens"]), (n, 1))
    if policy == "dopt":
        return np.tile(ctx["dopt"], (n, 1))
    if policy == "sal":
        return np.tile(ctx["sal"], (n, 1))
    if policy == "scout":
        return ctx["scout"].select(k, ctx["energy"])
    raise ValueError(policy)

# -*- coding: utf-8 -*-
"""R77-C · 共享多布局 / 多粒度非线性解码器（SetDecoder）。

为什么需要它（R77-C §2.3 与 §4 的前置条件）
----------------------------------------
R77-B 的扰动对照里，MLP 是在**固定布局**上训练的，位置元数据在训练时零方差
⇒ 位置分支是死权重，`known` 与 `unknown` 的损伤逐位相同（Δ=0.0000）。
那种对照无法回答"位置信息有没有用"，也无法作为 IACS 的风险代理。

本模块给出一个**单模型、多布局、多粒度**解码器：

- 输入是 `Slots`：逐槽 `[读数(4 补齐), 坐标(2), 掩码(1), 粒度 one-hot(5)]`；
- 位置以显式坐标编码，训练时布局与逐区粒度都随机 ⇒ 位置分支有梯度；
- 一个模型同时服务 k=1..16、三种低成本粒度，不按布局/预算重训；
- 输出加先验锚定（`out = prior + delta`），与 JAPI 的先验锚定同构。

用途分工（不得混淆）
------------------
- **搜索代理**：给 §3/§4 的布局搜索提供快速设计侧风险估计（不重训）。
- **公平对照**：与 JAPI 在**同一**多布局训练分布下比较扰动损伤。
- **不用于**声称"某粒度下的最优解码性能"——它是通才模型，不是该 (S,q) 的
  匹配解码器；匹配结论一律另用 masked Ridge / 匹配 MLP 复验（§2.3）。
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn

import r77_measure as M
import r77c_common as CM

MAXPER = 4                      # region_mean=1, region_stats=3, sub2x2=4
NFEAT = MAXPER + 2 + 1 + CM.NG
NJ = 14


def pack(bank, layout, gran, rows=None):
    """从特征库拼 Slots 张量（numpy）。`rows` 可选行子集。"""
    reads, rlen, gid = CM.slots_from_bank(bank, layout, gran)
    if rows is not None:
        reads = reads[rows]
    n, K, _ = reads.shape
    coord = np.zeros((K, 2), np.float32)
    for i, r in enumerate(layout):
        c = M.CENTERS[int(r)]
        coord[i] = [c[0] / M.R, c[1] / M.C]
    g1h = np.zeros((K, CM.NG), np.float32)
    for i, g in enumerate(gid):
        g1h[i, int(g)] = 1.0
    mask = np.ones((n, K), np.float32)
    return {"reads": reads, "coord": coord[None].repeat(n, 0),
            "mask": mask, "gran": g1h[None].repeat(n, 0)}


class SetDecoder(nn.Module):
    def __init__(self, d=128, heads=4, blocks=2, dropout=0.0):
        super().__init__()
        self.d = d
        self.enc = nn.Sequential(nn.Linear(NFEAT, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, d * 2, dropout,
                                           batch_first=True, norm_first=True,
                                           activation="gelu")
        self.body = nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, 128), nn.GELU(), nn.Linear(128, NJ * 2))
        self.register_buffer("prior", torch.zeros(NJ * 2))

    def forward(self, batch):
        reads = batch["reads"]
        coord = batch["coord"]
        mask = batch["mask"]
        gran = batch["gran"]
        x = torch.cat([reads, coord, mask.unsqueeze(-1), gran], -1)
        h = self.enc(x)
        pad = mask < 0.5
        h = self.body(h, src_key_padding_mask=pad)
        h = self.norm(h)
        w = mask.unsqueeze(-1)
        mean = (h * w).sum(1) / w.sum(1).clamp(min=1e-6)
        neg = h.masked_fill(pad.unsqueeze(-1), -1e4).max(1).values
        delta = self.head(torch.cat([mean, neg], -1)).reshape(-1, NJ, 2)
        return delta + self.prior.reshape(1, NJ, 2)


def _to_t(batch, dev="cpu"):
    return {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in batch.items()}


def sample_batch(ds, bank, tr_rows, prior, rng, bs, k_choices=(2, 4, 6, 8, 12, 16),
                 p_energy=0.5, gran_w=(0.55, 0.30, 0.15), meanE=None,
                 grans=("region_mean", "sub2x2", "region_stats")):
    """随机 (布局, 逐区粒度) 批次。返回 (batch, gt, vis)。"""
    n = bank["region_mean"].shape[0]
    rows = rng.randint(0, n, size=bs)
    layouts, gran = [], []
    meanE = np.zeros(72) if meanE is None else np.asarray(meanE)
    for _ in range(bs):
        k = int(k_choices[rng.randint(len(k_choices))])
        if rng.rand() < p_energy and meanE.size == 72:
            top = np.argsort(-meanE)[:min(72, k * 3)]
            lay = rng.choice(top, size=min(k, len(top)), replace=False).tolist()
        else:
            lay = rng.choice(np.arange(72), size=k, replace=False).tolist()
        # 一半批次整批同粒度，一半逐区随机（保证"纯粒度"也有样本）
        if rng.rand() < 0.5:
            g = [grans[int(rng.randint(len(grans)))]] * len(lay)
        else:
            g = [grans[int(rng.choice(len(grans), p=gran_w[:len(grans)]))] for _ in lay]
        layouts.append([int(x) for x in lay])
        gran.append(g)

    # 批次内布局长度不一：按最大长度补齐（mask=0）
    K = max(len(x) for x in layouts)
    reads = np.zeros((bs, K, MAXPER), np.float32)
    coord = np.zeros((bs, K, 2), np.float32)
    mask = np.zeros((bs, K), np.float32)
    g1h = np.zeros((bs, K, CM.NG), np.float32)
    for b, (lay, g) in enumerate(zip(layouts, gran)):
        rr, _rl, gid = CM.slots_from_bank(bank, lay, g)
        L = len(lay)
        reads[b, :L] = rr[rows[b]]
        mask[b, :L] = 1.0
        for i, r in enumerate(lay):
            c = M.CENTERS[r]
            coord[b, i] = [c[0] / M.R, c[1] / M.C]
            g1h[b, i, int(gid[i])] = 1.0
    gt = ds.J[tr_rows[rows]] / _DIAG()
    vis = (ds.V[tr_rows[rows]] > 0).astype(np.float32)
    return ({"reads": reads, "coord": coord, "mask": mask, "gran": g1h},
            gt.astype(np.float32), vis)


def _DIAG():
    import r77_train as T
    return T.DIAG


def train_shared(ds, bank, tr_rows, prior, seed=0, epochs=60, bs=128, lr=2e-3,
                 threads=8, dev="cpu", verbose=True):
    torch.set_num_threads(int(threads))
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    net = SetDecoder().to(dev)
    net.prior.copy_(torch.as_tensor((prior / _DIAG()).reshape(-1), dtype=torch.float32))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, epochs * (len(tr_rows) // bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr * 3, total_steps=steps,
                                              pct_start=0.25)
    # 布局采样用的能量序只来自训练折（不得借用测试折）
    mE = prior_energy(ds, tr_rows)
    t0 = time.time()
    hist = []
    step = 0
    for ep in range(epochs):
        net.train()
        run, cnt = 0.0, 0
        for _ in range(len(tr_rows) // bs):
            batch, gt, vis = sample_batch(ds, bank, tr_rows, prior, rng, bs, meanE=mE)
            bt = _to_t(batch, dev)
            g = torch.as_tensor(gt, device=dev)
            v = torch.as_tensor(vis, device=dev).unsqueeze(-1)
            pred = net(bt)
            mse = (((pred - g) ** 2) * v).sum() / v.sum().clamp(min=1.0)
            l1 = ((pred - g).abs() * v).sum() / v.sum().clamp(min=1.0)
            loss = mse + 0.2 * l1
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            if step < steps - 1:
                sch.step()
            step += 1
            run += float(loss.detach())
            cnt += 1
        hist.append(run / max(1, cnt))
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print("    ep %2d loss %.5f (%.0fs)" % (ep, hist[-1], time.time() - t0), flush=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    info = {"epochs": epochs, "bs": bs, "lr": lr, "hist": hist,
            "seconds": round(time.time() - t0, 1),
            "params": int(sum(p.numel() for p in net.parameters()))}
    return net, info


def prior_energy(ds, idx):
    """训练折区域能量序（与 r77_prep.meanE 同定义：标准化对数压力的区均值能量）。"""
    import r77_prep as PR
    return np.asarray(PR.region_energy(ds.P, idx)).reshape(-1)


@torch.no_grad()
def predict(net, bank, layout, gran, rows=None, dev="cpu", bs=2048):
    """固定 (layout, gran) 预测，返回 (n,14,2) 归一化坐标。"""
    b = pack(bank, layout, gran, rows)
    n = b["reads"].shape[0]
    out = []
    for s in range(0, n, bs):
        sl = {k: v[s:s + bs] for k, v in b.items()}
        out.append(net(_to_t(sl, dev)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def predict_slots(net, slots, dev="cpu", bs=2048):
    """直接吃 Slots（含扰动后的读数/掩码/坐标）。"""
    n = slots["reads"].shape[0]
    out = []
    for s in range(0, n, bs):
        sl = {k: np.asarray(v[s:s + bs]) for k, v in slots.items()}
        out.append(net(_to_t(sl, dev)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def save(net, info, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"state": net.state_dict(), "info": info}, path)
    return path


def load(path, dev="cpu"):
    z = torch.load(path, map_location=dev)
    net = SetDecoder().to(dev)
    net.load_state_dict(z["state"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, z["info"]

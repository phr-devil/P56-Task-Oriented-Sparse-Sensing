# -*- coding: utf-8 -*-
"""R26 Branch A：掩码感知时序解码器（torch, CPU）。

三类输出头，对应指令要求的比较：
  mass   质量重建（log1p 空间）
  share  直接份额（softmax，总量由已读补足）
  joint  两者联合（质量 L1 + 份额 L1，权重 lam）

遮蔽纪律
--------
- 训练：标签来自**训练折**的密集真值；输入特征只用「上次观测值 + 年龄 + 先验」，
  与部署时同构（部署时 read 区的值就是本次测量）。
- 部署：`decode(rd, mask, st)` 只接收合法测量；未读区的值由网络给出。
- 年龄由调度决定（相位或自适应），网络从未见过测试折的任何真值。
"""
from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except Exception:                                   # pragma: no cover
    HAS_TORCH = False

NF = 11          # 手工特征数
EMB = 8          # 区嵌入维度


# --------------------------------------------------------------- 特征
def _feats(last, mask, age, prior, sd, tot_last, tot_now):
    """last/mask/age/prior/sd: (nreg,)；返回 (nreg, NF)。"""
    n = last.size
    f = np.zeros((n, NF), np.float32)
    lp = np.log1p(np.maximum(last, 0.0))
    f[:, 0] = lp
    f[:, 1] = mask.astype(np.float32)
    f[:, 2] = np.log1p(age)
    f[:, 3] = prior
    f[:, 4] = sd
    f[:, 5] = np.log1p(max(tot_last, 0.0))
    f[:, 6] = np.log1p(max(tot_now, 0.0))
    d = tot_now - tot_last
    f[:, 7] = np.sign(d) * np.log1p(abs(d))
    f[:, 8] = np.maximum(last, 0.0) / max(tot_last, 1e-9)
    f[:, 9] = np.maximum(last, 0.0) * mask / max(tot_now, 1e-9)
    f[:, 10] = np.where(mask > 0, 0.0, np.minimum(age, 200.0) / 200.0)
    return f


# --------------------------------------------------------------- 网络
if HAS_TORCH:

    class Net(nn.Module):
        def __init__(self, nreg, h=128):
            super().__init__()
            self.emb = nn.Embedding(nreg, EMB)
            self.body = nn.Sequential(
                nn.Linear(NF + EMB, h), nn.GELU(),
                nn.Linear(h, h), nn.GELU(),
            )
            self.head = nn.Linear(h, 2)          # (log1p mass, share logit)

        def forward(self, feat, rid):
            z = torch.cat([feat, self.emb(rid)], dim=-1)
            o = self.head(self.body(z))
            return o[..., 0], o[..., 1]

    def ctx_vec(last, mask, age, nreg):
        """整帧空间上下文：**归一化**份额 + 掩码 + 年龄 + 全局量。

        用份额而非绝对读数，因为跨记录绝对 kPa 不可比（R16：跨记录幅度差 35 倍）。
        """
        l = np.maximum(last, 0.0)
        tl = float(l.sum())
        sh = l / max(tl, 1e-9)
        return np.concatenate([
            sh, mask.astype(np.float32), np.log1p(age) / 5.0,
            [np.log1p(tl), mask.sum() / nreg, float(sh.max())],
        ]).astype(np.float32)

    NC = 3 * 18 + 3      # 上界（EGO/STAG 用 nreg 填充到 18 以内）

    class NetCtx(nn.Module):
        """带整帧上下文的解码器：输出每区的 (log1p mass, share logit)。"""

        def __init__(self, nreg, h=128):
            super().__init__()
            self.nreg = nreg
            self.emb = nn.Embedding(nreg, EMB)
            self.body = nn.Sequential(
                nn.Linear(NF + EMB + 3 * nreg + 3, h), nn.GELU(),
                nn.Linear(h, h), nn.GELU(),
            )
            self.head = nn.Linear(h, 2)

        def forward(self, feat, rid, ctx):
            z = torch.cat([feat, self.emb(rid), ctx], dim=-1)
            o = self.head(self.body(z))
            return o[..., 0], o[..., 1]


# --------------------------------------------------------------- 训练集构造
def build_dataset(seqs, prior, sd, sub, a, b, P_list=(1, 2, 3, 6), seed=0,
                  max_frames=200, rng=None):
    """从训练折的 (密集真值, 原始读数) 构造 (特征, 目标) 样本。

    **关键**：carry 值必须是**部署时能拿到的量**，即 `max(a_r*sum(x[sub_r])+b_r, 0)`，
    不是真值 y_r。否则训练/部署特征错配（实测值有偏、有噪）。

    年龄由相位决定：`age[r] = (t - p_r) mod P`，取 t-age 时刻的同一条读数。
    """
    rng = np.random.default_rng(seed) if rng is None else rng
    FL, FS, FT, FM, FR, FC = [], [], [], [], [], []
    nreg = prior.size
    for Rt, X in seqs:
        y = np.asarray(Rt, float)
        W = y.shape[1]
        if W < 8:
            continue
        M = y.sum(axis=0)
        ok = M > 0
        if ok.sum() < 8:
            continue
        t_idx = np.where(ok)[0]
        if t_idx.size > max_frames:
            t_idx = np.sort(rng.choice(t_idx, max_frames, replace=False))
        tot = y.sum(axis=0)
        # 预先把每区在每帧的「读数」算出来（与部署一致）
        meas = np.zeros((nreg, W), np.float64)
        for r in range(nreg):
            if len(sub[r]) == 0:
                continue
            s = np.asarray(X[np.asarray(sub[r], int), :].sum(axis=0), np.float64)
            meas[r] = np.maximum(a[r] * s + b[r], 0.0)
        for P in P_list:
            ph = np.arange(nreg) % P
            for t in t_idx:
                if t < P:
                    continue
                age = ((t - ph) % P).astype(float)
                src = t - age.astype(int)
                last = meas[np.arange(nreg), src]
                mask = (age == 0).astype(np.float32)
                tl = float(np.maximum(last, 0).sum())
                f = _feats(last, mask, age, prior, sd, tl, tl)
                FL.append(f)
                FS.append(y[:, t])
                FT.append(np.array([float(tot[t])]))
                FM.append(mask)
                FR.append(np.arange(nreg))
                FC.append(ctx_vec(last, mask, age, nreg)[None, :])
    if not FL:
        return None
    return {
        "F": np.concatenate(FL, 0),          # (N*nreg, NF)
        "Y": np.concatenate(FS, 0),          # (N*nreg,)
        "T": np.repeat(np.concatenate(FT, 0), nreg),
        "M": np.concatenate(FM, 0),          # (N*nreg,)
        "R": np.concatenate(FR, 0),          # (N*nreg,)
        "C": np.concatenate(FC, 0),          # (N, 3*nreg+3)
    }


def true_shares(Y, T, nreg):
    """按帧把 (N*nreg,) 的质量恢复成份额。"""
    Y = np.asarray(Y, float).reshape(-1, nreg)
    T = np.asarray(T, float).reshape(-1, nreg)[:, 0]
    return Y, T


# --------------------------------------------------------------- 模型封装
class TemporalMLP:
    """与 `r26_lib.SeqDecoder` 同接口的有状态解码器。"""

    name = "tmlp"
    needs_fit = True

    def __init__(self, prior, sd=None, a=None, b=None, mode="joint", lam=1.0,
                 epochs=30, h=128, lr=3e-3, seed=0, clip=(0.0, None), share_floor=1e-4,
                 use_ctx=False, replace_all=False):
        self.prior = np.asarray(prior, float)
        self.sd = np.zeros_like(self.prior) if sd is None else np.asarray(sd, float)
        self.a, self.b = a, b
        self.nreg = self.prior.size
        self.mode, self.lam = mode, lam
        self.epochs, self.h, self.lr, self.seed = epochs, h, lr, seed
        self.clip, self.share_floor = clip, share_floor
        self.use_ctx = use_ctx
        self.replace_all = replace_all
        self.net = None
        self.reset()

    # ---------------- 生命周期
    def reset(self):
        self.last = self.prior.copy()
        self.last_tot = float(np.maximum(self.prior, 0).sum())
        self.age = np.full(self.nreg, 0.0)
        self.t = 0

    # ---------------- 训练
    def fit_data(self, ds_dict, verbose=False):
        if not HAS_TORCH or ds_dict is None:
            return self
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        F = torch.tensor(ds_dict["F"], dtype=torch.float32)
        Rr = torch.tensor(ds_dict["R"], dtype=torch.long)
        Yt = torch.tensor(ds_dict["Y"], dtype=torch.float32)
        Mt = torch.tensor(ds_dict["M"], dtype=torch.float32)
        Tt = torch.tensor(ds_dict["T"], dtype=torch.float32).reshape(-1)
        Ct = torch.tensor(ds_dict["C"], dtype=torch.float32)
        n = F.shape[0] // self.nreg
        Y3 = Yt.reshape(n, self.nreg)
        T3 = Tt.reshape(n, self.nreg)[:, 0]
        S3 = Y3 / T3[:, None].clamp_min(1e-9)

        net = NetCtx(self.nreg, self.h) if self.use_ctx else Net(self.nreg, self.h)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-4)
        bs = 256
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.epochs):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                sel = (idx[:, None] * self.nreg + torch.arange(self.nreg)[None, :]).reshape(-1)
                f, rid = F[sel], Rr[sel]
                if self.use_ctx:
                    m_pred, sh_logit = net(f, rid, Ct[idx].repeat_interleave(self.nreg, 0))
                else:
                    m_pred, sh_logit = net(f, rid)
                m_pred = m_pred.reshape(-1, self.nreg)
                sh_logit = sh_logit.reshape(-1, self.nreg)
                y = Y3[idx]
                s = S3[idx]
                mask = Mt[sel].reshape(-1, self.nreg)
                # replace_all: 两类都要纠正/预测（全覆盖读数也要去偏）
                # 否则只对未读区算损失（读区的值是精确测量）
                w = torch.ones_like(mask) if self.replace_all else (1.0 - mask)
                lm = (torch.abs(m_pred - torch.log1p(y)) * w).sum() / w.sum().clamp_min(1.0)
                ls = (torch.abs(torch.softmax(sh_logit, -1) - s) * w).sum() / w.sum().clamp_min(1.0)
                if self.mode == "mass":
                    loss = lm
                elif self.mode == "share":
                    loss = ls
                else:
                    loss = lm + self.lam * ls
                opt.zero_grad()
                loss.backward()
                opt.step()
            if verbose and (ep + 1) % 10 == 0:
                print(f"   ep{ep+1} loss={float(loss):.4f}", flush=True)
        self.net = net.eval()
        return self

    def fit(self, seqs, sub, a, b, P_list=(1, 2, 3, 6), seed=0, max_frames=200):
        d = build_dataset(seqs, self.prior, self.sd, sub, a, b,
                          P_list=P_list, seed=seed, max_frames=max_frames)
        return self.fit_data(d)

    # ---------------- 部署
    def _predict(self, last, mask, age, tot_last, tot_now):
        if self.net is None:
            return np.maximum(last, 1e-9)
        f = _feats(last, mask, age, self.prior, self.sd, tot_last, tot_now)
        with torch.no_grad():
            ft = torch.tensor(f)
            rid = torch.arange(self.nreg)
            if self.use_ctx:
                c = torch.tensor(ctx_vec(last, mask, age, self.nreg))[None, :].repeat(self.nreg, 1)
                m, sl = self.net(ft, rid, c)
            else:
                m, sl = self.net(ft, rid)
        m = m.numpy().astype(float)
        sl = sl.numpy().astype(float)
        sh = np.exp(sl - sl.max())
        sh = sh / sh.sum()
        mass = np.maximum(np.expm1(np.clip(m, 0.0, 20.0)), 0.0)
        Sm = float(np.maximum(last, 0)[mask > 0].sum())
        if self.mode == "mass":
            out = mass
        elif self.mode == "share":
            Sr = float(sh[mask > 0].sum())
            Mtot = Sm / max(Sr, 1e-6)
            out = sh * Mtot
        else:                                   # joint：质量定幅、份额定形
            Sr = float(sh[mask > 0].sum())
            Mtot = 0.5 * (mass.sum() + Sm / max(Sr, 1e-6))
            w = mass / max(mass.sum(), 1e-9)
            out = sh * Mtot * 0.5 + w * Mtot * 0.5
        return np.maximum(out, 0.0)

    def decode(self, rd, mask, st=None):
        prev = self.last.copy()
        prev_tot = max(self.last_tot, 1e-9)
        out = prev.copy()
        for r, v in rd.items():
            out[r] = v
        out = np.maximum(out, 0.0)
        mf = np.asarray(mask, float)
        tot_now = float(out.sum())
        pred = self._predict(out, mf, self.age, prev_tot, tot_now)
        if self.replace_all:
            out = np.maximum(pred, 0.0)
        else:
            U = mf == 0
            if U.any():
                out[U] = pred[U]
        lo, hi = self.clip
        out = np.maximum(out, lo)
        if hi is not None:
            out = np.minimum(out, hi)
        self.last = out.copy()
        self.last_tot = float(np.maximum(out, 0).sum())
        self.age += 1.0
        for r in rd:
            self.age[r] = 0.0
        self.t += 1
        return out

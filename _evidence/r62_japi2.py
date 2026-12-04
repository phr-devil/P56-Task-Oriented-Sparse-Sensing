# -*- coding: utf-8 -*-
"""R62 · JAPI-V2：直接观测—结构推断双路径概率感知（v2，可优化版本）

R62 版失败的教训（已写进消融）：若把「对先验的闭式收缩」
    lam = s^2/(s^2+sigma^2)
放在**训练路径**里，且 s 也与 sigma 一起学，模型会在十几轮内把 sigma 推到上界、
把 lam 压到 0.06，输出退化为先验（误差 0.098，与预算无关）。原因是 lam 一变小，
均值路径的梯度就被同时乘小，形成"越不敢预测越学不动"的自锁。
⇒ 本版把可优化的均值路径与概率校准分开：
   · 均值：两路按**精度加权**融合（logit = log precD - log precI + c_j，c_j 逐关节可学修正）
   · sigma：只由 detached 残差的高斯 NLL 学（不进入均值路径，无法反噬）
   · 闭式收缩 lam 作为**推理期校准层**单独评估（同时报 lam=1 与 lam=lam*），
     这样"收缩是否有效、失效边界在哪"变成可测量的结论，而不是训练时的自由参数。

结构：
   Path D 直接观测：在每个关节先验位置按全分辨率采样 5x5 斑块（±10 px，跨区域边界），
                    编码后直接回归坐标偏移与其 sigma。
   Path I 结构推断：72 区域 token 注意力 + 全局结构层 + 运动链（父/祖父）；
                    非根关节用**骨向量角度参数化** y_j = y_parent + l_j*(cos t, sin t)，
                    l_j = lbar_j*exp(dl)，lbar 为训练集骨长中位数。
   远端 refine：DISTAL 关节额外吃 [hI, 斑块特征, 父/自身估计, 父 sigma, cov, dmin]。
   融合：g_j = sigmoid(log precD - log precI + c_j)，y = p0 + g*(yD-p0) + (1-g)*(yI-p0)。
   输出 sigma_comb^2 = 1/(1/sD^2 + 1/sI^2)。

预算阶梯按区域数 k ∈ {1,2,4,10,20,36,72}（真实读出 1.4%–100%）。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
from r55_data import R, C, NJ, joint_err  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
os.makedirs(DEST, exist_ok=True)
DIAG = float(np.hypot(R, C))
JN = ["Head", "Neck", "Thorax", "Waist", "Hip", "LThigh", "LShin",
      "LFoot", "RThigh", "RShin", "RFoot", "LHand", "RHand", "?"]
ORDER = [3, 2, 1, 0, 11, 12, 4, 5, 6, 7, 8, 9, 10, 13]
PARENT = {3: -1, 2: 3, 1: 2, 0: 1, 11: 2, 12: 2, 4: 3, 5: 4, 6: 5, 7: 6,
          8: 4, 9: 8, 10: 9, 13: 3}
GRAND = {3: -1, 2: 3, 1: 3, 0: 2, 11: 3, 12: 3, 4: 3, 5: 3, 6: 4, 7: 5,
         8: 3, 9: 4, 10: 8, 13: 3}
DISTAL = [7, 10, 11, 12]
KS = [1, 2, 4, 10, 20, 36, 72]
BUDGETS = [k / 72.0 for k in KS]
PERM = None
PRAD = 16.0
PG = 5


class Trunk(nn.Module):
    def __init__(self, w=32):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(2, w, 4, 4), nn.GroupNorm(4, w), nn.SiLU(),
            nn.Conv2d(w, w * 2, 3, 2, 1), nn.GroupNorm(8, w * 2), nn.SiLU(),
            nn.Conv2d(w * 2, w * 3, 3, 2, 1), nn.GroupNorm(8, w * 3), nn.SiLU(),
            nn.Conv2d(w * 3, w * 4, 3, 1, 1), nn.GroupNorm(8, w * 4), nn.SiLU())
        self.d = w * 4
        self.g = nn.Sequential(nn.Linear(self.d, 128), nn.SiLU())

    def forward(self, x):
        Fm = self.f(x)
        B, d, h, ww = Fm.shape
        tok = Fm.permute(0, 2, 3, 1).reshape(B, h * ww, d)
        return tok, self.g(tok.mean(1))


def sample_patches(x, cen_px):
    B = x.shape[0]
    off = torch.linspace(-PRAD, PRAD, PG, device=x.device)
    oy, ox = torch.meshgrid(off, off, indexing="ij")
    ox, oy = ox.reshape(-1), oy.reshape(-1)
    px = cen_px[..., 0:1] + ox[None, None]
    py = cen_px[..., 1:2] + oy[None, None]
    gx = 2.0 * (px + 0.5) / C - 1.0
    gy = 2.0 * (py + 0.5) / R - 1.0
    grid = torch.stack([gx, gy], -1).reshape(B, NJ * PG * PG, 1, 2)
    p = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return p.reshape(B, NJ, 2, PG * PG)


class JAPI2(nn.Module):
    def __init__(self, w=32, nexp=3, zlat=8, qdim=96, ablate="none", bone=True,
                 bl=None, patch=True, lam_on=False):
        super().__init__()
        self.ab = ablate
        self.lam_on = lam_on
        self.bone = bone
        self.use_patch = patch
        self.trunk = Trunk(w)
        d = self.trunk.d
        self.eb = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.q = nn.Parameter(torch.randn(NJ, d) * 0.02)
        self.kq = nn.Parameter(torch.zeros(NJ, 1))
        self.jemb = nn.Parameter(torch.randn(NJ, 16) * 0.05)
        self.glob = nn.Sequential(nn.Linear(128 + 32, 128), nn.SiLU(), nn.Linear(128, 2 * NJ))
        nn.init.zeros_(self.glob[-1].weight)
        nn.init.zeros_(self.glob[-1].bias)
        self.qz = nn.Sequential(nn.Linear(128 + 32, 64), nn.SiLU(), nn.Linear(64, 2 * zlat))
        self.fz = nn.Sequential(nn.Linear(zlat, 2 * qdim), nn.SiLU())
        # 直接路径
        self.penc = nn.Sequential(nn.Linear(2 * PG * PG, 96), nn.SiLU(),
                                  nn.Linear(96, 96), nn.SiLU())
        self.dhead = nn.Sequential(nn.Linear(96 + 16 + 4, 128), nn.SiLU(),
                                   nn.Linear(128, 128), nn.SiLU())
        self.dout = nn.Linear(128, 4)
        nn.init.zeros_(self.dout.weight)
        with torch.no_grad():
            self.dout.bias[:2] = 0.0
            self.dout.bias[2:] = 1.0
        # 间接路径
        ind = d + 128 + 32 + 2 + 2 + 2 + 2 + 16 + 5
        self.node = nn.ModuleList([nn.Sequential(nn.Linear(ind, qdim), nn.SiLU(),
                                                 nn.Linear(qdim, qdim), nn.SiLU())
                                   for _ in range(NJ)])
        self.res = nn.ModuleList([nn.Linear(qdim, nexp * 2) for _ in range(NJ)])
        self.ls = nn.ModuleList([nn.Linear(qdim, 2) for _ in range(NJ)])
        self.rt = nn.ModuleList([nn.Linear(qdim, nexp) for _ in range(NJ)])
        self.ln = nn.ModuleList([nn.Linear(qdim, 1) for _ in range(NJ)])
        self.th = nn.ModuleList([nn.Linear(qdim, nexp) for _ in range(NJ)])
        self.lb = nn.Parameter(torch.zeros(NJ, 72))
        self.cj = nn.Parameter(torch.zeros(NJ))          # 精度权重的逐关节修正
        self.sp = nn.Parameter(torch.full((NJ,), -2.20))  # 先验尺度 s_j（softplus）
        self.gmlp = nn.Sequential(nn.Linear(96 + 16 + 4, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.gmlp[-1].weight)
        nn.init.zeros_(self.gmlp[-1].bias)
        for j in range(NJ):
            nn.init.constant_(self.ls[j].bias, -4.6)
            nn.init.zeros_(self.ln[j].weight)
            nn.init.zeros_(self.ln[j].bias)
            nn.init.normal_(self.th[j].weight, std=1e-3)
            nn.init.zeros_(self.th[j].bias)
        if ablate == "moe":
            self.moe_head = nn.Sequential(nn.Linear(128 + 32 + zlat + 96, 192), nn.SiLU(),
                                          nn.Linear(192, 192), nn.SiLU())
            self.moe_out = nn.Linear(192, nexp * 2 * NJ)
            self.moe_ls = nn.Linear(192, 2 * NJ)
            self.moe_rt = nn.Linear(192, nexp)
        self.dref = nn.Sequential(nn.Linear(qdim + 96 + 7, 96), nn.SiLU(), nn.Linear(96, 4))
        nn.init.zeros_(self.dref[-1].weight)
        with torch.no_grad():
            self.dref[-1].bias[2:] = -3.0
        blv = torch.zeros(NJ) if bl is None else torch.from_numpy(np.asarray(bl, np.float32))
        self.register_buffer("bl", blv)
        cen = np.array([[0.5 * (SP.RB[i] + SP.RB[i + 1]), 0.5 * (SP.CB[j] + SP.CB[j + 1])]
                        for i in range(SP.NR) for j in range(SP.NC)], np.float32) / DIAG
        self.register_buffer("cen", torch.from_numpy(cen))
        self.nexp, self.zlat, self.qdim, self.d = nexp, zlat, qdim, d

    def forward(self, x, bvec, rread, prior, samplez=False, z=None):
        tok, g = self.trunk(x)
        B = tok.shape[0]
        e = self.eb(torch.stack([bvec, rread.sum(1) / 72.0], 1))
        mu, lv = self.qz(torch.cat([g, e], 1)).chunk(2, -1)
        if z is None:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training or samplez else mu
        fi = self.fz(z).reshape(B, 2, self.qdim)
        gam, bet = fi[:, 0], fi[:, 1]
        c = self.glob(torch.cat([g, e], 1)).reshape(B, NJ, 2)
        att = torch.einsum("bnd,kd->bkn", tok, self.q) / (self.d ** 0.5)
        att = att + self.lb[None] + self.kq[None, :, 0:1] * rread[:, None, :]
        aw = torch.softmax(att, -1)
        fj = torch.einsum("bkn,bnd->bkd", aw, tok)
        cov = torch.einsum("bkn,bn->bk", aw, rread)
        dp = torch.cdist(prior[None].expand(B, -1, -1), self.cen[None].expand(B, -1, -1))
        big = torch.where(rread[:, None, :] > 0.5, dp, torch.full_like(dp, 9.9))
        dmin = big.min(-1).values
        pj0 = prior[None].expand(B, -1, -1)
        # ---- 直接路径 ----
        pt = sample_patches(x, pj0 * DIAG)
        flat = pt.reshape(B, NJ, -1)
        if not self.use_patch:
            flat = torch.zeros_like(flat)
        en = pt[:, :, 0].mean(-1, keepdim=True)
        hd = self.penc(flat)
        dd = self.dhead(torch.cat([hd, self.jemb[None].expand(B, -1, -1), cov[..., None],
                                   dmin[..., None], bvec[:, None, None].expand(-1, NJ, -1), en], -1))
        do = self.dout(dd)
        yD = pj0 + do[..., :2].clamp(-0.6, 0.6)
        lsD = do[..., 2:].clamp(-8.0, 1.0)
        out = torch.zeros(B, NJ, 2, device=x.device)
        ls = torch.zeros(B, NJ, 2, device=x.device)
        gate = torch.zeros(B, NJ, device=x.device)
        yI_all = torch.zeros(B, NJ, 2, device=x.device)
        lsI_all = torch.zeros(B, NJ, 2, device=x.device)
        if self.ab == "moe":
            hm = self.moe_head(torch.cat([g, e, z, hd.mean(1)], 1))
            r = self.moe_out(hm).reshape(B, self.nexp, NJ, 2)
            rw = torch.softmax(self.moe_rt(hm), -1)
            c2 = (r * rw[:, :, None, None]).sum(1)
            lsv = self.moe_ls(hm).reshape(B, NJ, 2).clamp(-8.0, 1.0)
            self._dbg = (yD, pj0 + c2, lsD, lsv)
            return pj0 + c2, lsv, torch.full((B, NJ), 0.5, device=x.device), (mu, lv), \
                torch.full((B, NJ), 0.5, device=x.device)
        for j in ORDER:
            p, gp = PARENT[j], GRAND[j]
            yp = out[:, p] if p >= 0 and self.ab != "nochain" else torch.zeros(B, 2, device=x.device)
            ygp = out[:, gp] if gp >= 0 and self.ab != "nochain" else torch.zeros(B, 2, device=x.device)
            fjj = g if self.ab == "noattn" else fj[:, j]
            h = torch.cat([fjj, g, e, pj0[:, j], c[:, j], yp, ygp,
                           self.jemb[j][None].expand(B, -1),
                           cov[:, j:j + 1], dmin[:, j:j + 1], bvec[:, None],
                           self.bl[j][None, None].expand(B, 1),
                           torch.ones(B, 1, device=x.device)], 1)
            hI = self.node[j](h)
            hI = hI * (1 + torch.tanh(gam)) + bet
            r = self.res[j](hI).reshape(B, self.nexp, 2)
            rw = torch.softmax(self.rt[j](hI), -1)
            dlt = (r * rw[..., None]).sum(1)
            if self.bone and p >= 0:
                base = yp if self.ab != "nochain" else pj0[:, j]
                Lj = (self.bl[j] * torch.exp(self.ln[j](hI).squeeze(-1).clamp(-1.2, 1.2))
                      ).clamp(1e-3, 1.2)
                theta = (self.th[j](hI) * np.pi * rw).sum(1)
                yI = base + Lj[:, None] * torch.stack([torch.cos(theta), torch.sin(theta)], -1)
            else:
                yI = pj0[:, j] + c[:, j] + dlt.clamp(-0.6, 0.6)
            lsI = self.ls[j](hI).clamp(-8.0, 1.0)
            sigI = torch.exp(0.5 * lsI).mean(-1, keepdim=True)
            if j in DISTAL:
                dr = self.dref(torch.cat([hI, hd[:, j], yp, yI, sigI, cov[:, j:j + 1],
                                          dmin[:, j:j + 1]], -1))
                yI = yI + dr[..., :2].clamp(-0.4, 0.4)
                lsI = (lsI + dr[..., 2:]).clamp(-8.0, 1.0)
            # ---- R61 主干（对先验的闭式收缩）+ 直接路径的精度门控残差修正 ----
            lD = lsD[:, j]
            yD2 = yD[:, j]
            yI_all[:, j] = yI
            lsI_all[:, j] = lsI
            if self.ab == "donly":
                out[:, j] = yD2
                ls[:, j] = lD
                gate[:, j] = 1.0
                continue
            if self.lam_on:
                sj2 = F.softplus(self.sp[j]).clamp(min=0.05) ** 2
                lamI = sj2 / (sj2 + torch.exp(lsI) + 1e-9)
            else:
                lamI = torch.ones_like(lsI)
            base = pj0[:, j] + lamI * (yI - pj0[:, j])
            if self.ab == "ionly":
                gj = torch.zeros(B, 2, device=x.device)
            elif self.ab == "nofusion":
                gj = torch.full((B, 2), 0.5, device=x.device)
            else:
                gz = self.gmlp(torch.cat([hd[:, j], self.jemb[j][None].expand(B, -1),
                                          cov[:, j:j + 1], dmin[:, j:j + 1],
                                          bvec[:, None], en[:, j]], -1))
                gj = torch.sigmoid(-4.0 + gz + self.cj[j]).expand(B, 2)
            out[:, j] = base + gj * (yD2 - base)
            ls[:, j] = torch.log(torch.exp(-lsI) + torch.exp(-lD) + 1e-9)
            gate[:, j] = gj.mean(-1)
        self._dbg = (yD, yI_all, lsD, lsI_all)
        return out, ls, gate, (mu, lv), gate


def build_prior(ds, tr):
    J, V = ds.J, ds.V > 0
    pr = np.stack([J[tr][V[tr][:, j], j].mean(0) if V[tr][:, j].any() else J[tr][:, j].mean(0)
                   for j in range(NJ)]).astype(np.float32)
    return pr / DIAG


def build_prior_scale(ds, tr, pr):
    """先验铺开度 s_j（逐关节逐轴 std），只用训练集。"""
    J = ds.J[tr] / DIAG
    V = ds.V[tr] > 0
    s = np.zeros((NJ, 2), np.float32)
    for j in range(NJ):
        d = J[V[:, j], j] - pr[j]
        s[j] = d.std(0) if len(d) > 8 else 0.1
    return np.maximum(s, 1e-3)


def build_bone(ds, tr):
    J = ds.J[tr] / DIAG
    V = ds.V[tr] > 0
    bl = np.zeros(NJ, np.float32)
    for j, p in PARENT.items():
        if p < 0:
            continue
        ok = V[:, j] & V[:, p]
        bl[j] = float(np.median(np.linalg.norm(J[ok, j] - J[ok, p], axis=-1))) if ok.sum() >= 8 else 0.15
    return bl


RM = None


def init_masks():
    global RM
    if RM is None:
        RM = np.stack([SP.RMASK[k] for k in range(SP.NRG)]).astype(np.float32)


def make_batch(ds, idx, budget, policy, rng, meanE, layout=None):
    init_masks()
    n = len(idx)
    k = max(1, int(round(budget * SP.NRG)))
    if policy == "layout":
        sel = np.tile(np.asarray(layout[:k]), (n, 1))
    elif policy == "center":
        base = SP.sel_center(k, meanE) if layout is None else np.asarray(layout[:k])
        sel = np.tile(base, (n, 1))
    else:
        sel = SP.sel_random(k, n, np.random.RandomState(rng.randint(1 << 30)))
    rr = np.zeros((n, SP.NRG), np.float32)
    np.put_along_axis(rr, sel, 1.0, 1)
    keep = np.take(rr, SP.RID, axis=1)
    x0 = float((0.0 - ds.mu) / ds.sd)
    v = ds.xn[idx] * keep + x0 * (1.0 - keep)
    inp = np.stack([v, np.broadcast_to(keep, v.shape)], 1).astype(np.float32)
    gt = (ds.J[PERM[idx] if PERM is not None else idx] / DIAG).astype(np.float32)
    vis = (ds.V[idx] > 0).astype(np.float32)
    return torch.from_numpy(inp), torch.from_numpy(rr), torch.from_numpy(gt), torch.from_numpy(vis)


def gauss_nll(pred, ls, gt, vis):
    s2 = torch.exp(ls)
    nll = 0.5 * ((pred - gt) ** 2 / s2 + ls + np.log(2 * np.pi))
    return (nll * vis[..., None]).sum() / (2 * vis.sum() + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--kl", type=float, default=1e-3)
    ap.add_argument("--nllw", type=float, default=0.2)
    ap.add_argument("--aux", type=float, default=0.3)
    ap.add_argument("--nllpath", type=float, default=0.2)
    ap.add_argument("--perm", action="store_true")
    ap.add_argument("--bone", type=int, default=0)
    ap.add_argument("--lam", type=int, default=0)
    ap.add_argument("--ablate", default="none",
                    choices=["none", "nochain", "noattn", "moe", "donly", "ionly",
                             "nofusion", "nopatch", "absbone"])
    ap.add_argument("--inner", type=int, default=-1)
    ap.add_argument("--inner-k", type=int, default=4, dest="inner_k")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global PERM
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.RandomState(a.seed)
    tag = a.tag or "v2_f%d_s%d" % (a.fold, a.seed)

    ds = L.Data()
    if a.perm:
        PERM = np.random.RandomState(999).permutation(len(ds.P))
    tr, te = ds.folds(5, 0)[a.fold]
    if a.inner >= 0:
        subs = np.unique(ds.sid[tr])
        perm_i = np.random.RandomState(4321).permutation(len(subs))
        grp = set(subs[perm_i[a.inner::a.inner_k]].tolist())
        m_ = np.array([s in grp for s in ds.sid])
        tr, te = tr[~m_[tr]], tr[m_[tr]]
        print("[inner %d/%d] train %d test %d subj %d" % (a.inner, a.inner_k, len(tr), len(te), len(grp)),
              flush=True)
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    prior_np = build_prior(ds, tr)
    s_np = build_prior_scale(ds, tr, prior_np)
    bl = build_bone(ds, tr)
    dev = torch.device("cuda" if (a.device == "cuda" and torch.cuda.is_available()) else "cpu")
    prior = torch.from_numpy(prior_np).to(dev)
    s_t = torch.from_numpy(s_np).to(dev)
    bone = bool(a.bone) and a.ablate != "absbone"
    net = JAPI2(w=a.width, ablate=a.ablate, bone=bone, bl=bl,
                patch=(a.ablate != "nopatch"), lam_on=bool(a.lam)).to(dev)
    npar = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    spe = max(1, len(tr) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr * 3, total_steps=a.epochs * spe,
                                                pct_start=0.25)
    print("[%s] params %.2fM train %d test %d spe %d ablate=%s bone=%d"
          % (tag, npar / 1e6, len(tr), len(te), spe, a.ablate, int(bone)), flush=True)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        run = 0.0
        perm = rng.permutation(len(tr))
        for st in range(spe):
            idx = tr[perm[st * a.bs:(st + 1) * a.bs]]
            if len(idx) < 8:
                continue
            bud = float(BUDGETS[rng.randint(len(BUDGETS))])
            pol = "center" if rng.rand() < 0.7 else "random"
            x, rr, gt, vis = make_batch(ds, idx, bud, pol, rng, meanE)
            x, rr, gt, vis = x.to(dev), rr.to(dev), gt.to(dev), vis.to(dev)
            pred, ls, gate, (mu, lv), _ = net(x, torch.full((len(idx),), bud, device=dev), rr, prior)
            yD, yI, _, _ = net._dbg
            den = (2 * vis.sum() + 1e-6)
            l1 = ((pred - gt).abs() * vis[..., None]).sum() / den
            aux = ((yD - gt).abs() * vis[..., None]).sum() / den
            _, yI_, lsD_, lsI_ = net._dbg
            nllp = gauss_nll(yD.detach(), lsD_, gt, vis) + gauss_nll(yI_.detach(), lsI_, gt, vis)
            nll = gauss_nll(pred, ls, gt, vis)            # 主 NLL 参与均值（R61 协议）
            kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
            loss = l1 + a.aux * aux + a.nllw * nll + a.nllpath * nllp + a.kl * kl
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            run += float(loss.detach())
        if ep % 5 == 4 or ep == a.epochs - 1:
            print("  ep %2d loss %.4f  %.0fs" % (ep, run / spe, time.time() - t0), flush=True)

    net.eval()
    res = {"tag": tag, "ablate": a.ablate, "bone": int(bone), "device": str(dev), "fold": a.fold,
           "seed": a.seed, "params": int(npar), "inner": a.inner, "epochs": a.epochs,
           "sec_train": time.time() - t0, "budgets": {}}
    preds = {}
    bs = 256
    for bud in BUDGETS:
        allp, alls, allg, allsh, allLD, allLI = [], [], [], [], [], []
        with torch.no_grad():
            for i in range(0, len(te), bs):
                idx = te[i:i + bs]
                x, rr, gt, vis = make_batch(ds, idx, bud, "center", rng, meanE)
                p, lsv, gg, _, _ = net(x.to(dev), torch.full((len(idx),), bud, device=dev),
                                       rr.to(dev), prior)
                lam = (s_t ** 2) / (s_t ** 2 + torch.exp(lsv) + 1e-9)
                sh = prior[None] + lam * (p - prior[None])
                allp.append(p.cpu().numpy())
                allsh.append(sh.cpu().numpy())
                alls.append(lsv.cpu().numpy())
                allg.append(gg.cpu().numpy())
                allLD.append(net._dbg[2].cpu().numpy())
                allLI.append(net._dbg[3].cpu().numpy())
        P_ = np.concatenate(allp).astype(np.float32) * DIAG
        SH_ = np.concatenate(allsh).astype(np.float32) * DIAG
        S_ = np.concatenate(alls).astype(np.float32)
        G_ = np.concatenate(allg).astype(np.float32)
        gt = ds.J[te]
        vis = ds.V[te]
        e = float(np.mean(np.nanmean(joint_err(P_, gt, vis), axis=1)))
        e_sh = float(np.mean(np.nanmean(joint_err(SH_, gt, vis), axis=1)))
        per_j = np.nanmean(joint_err(P_, gt, vis), axis=0)
        sig = np.exp(0.5 * S_).mean(-1) * DIAG
        err = np.linalg.norm(P_ - gt, axis=-1)
        ok = vis > 0
        corr = float(np.corrcoef(sig[ok], err[ok])[0, 1])
        covr = float(np.mean((err[ok] <= 1.96 * sig[ok]).astype(float)))
        k = max(1, int(round(bud * SP.NRG)))
        res["budgets"]["k%d" % k] = {
            "err": e, "err_shrunk": e_sh, "frac": k / 72.0,
            "per_joint": {JN[j]: float(per_j[j]) for j in range(NJ)},
            "sig_err_corr": corr, "cov_95": covr, "gate_mean": float(np.nanmean(G_))}
        preds["k%d" % k] = P_
        preds["h%d" % k] = SH_
        preds["s%d" % k] = S_
        preds["g%d" % k] = G_
        preds["lD%d" % k] = np.concatenate(allLD).astype(np.float32)
        preds["lI%d" % k] = np.concatenate(allLI).astype(np.float32)
        print("  [%s] k=%-3d err %.5f  shrunk %.5f  corr %.3f  cov95 %.3f  gate %.3f"
              % (tag, k, e, e_sh, corr, covr, float(np.nanmean(G_))), flush=True)
    torch.save(net.state_dict(), os.path.join(DEST, "JAPI2_%s.pt" % tag))
    with open(os.path.join(DEST, "JAPI2_%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join(DEST, "pred_%s.npz" % tag), te=te, prior=prior_np,
                        bl=bl, s=s_np, **preds)
    print("saved JAPI2_%s.json" % tag, flush=True)


if __name__ == "__main__":
    main()

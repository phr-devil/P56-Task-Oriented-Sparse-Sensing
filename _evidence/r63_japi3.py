# -*- coding: utf-8 -*-
"""R63 · JAPI-V3：在 R61 已验证主干上加直接观测路径（残差 + 可靠性门控）

本文件以 r61_japi.py 为基底做最小增量：预算阶梯扩到 k∈{1,2,4,10,20,36,72}；
新增局部斑块直接路径、零初始化可靠性门控（起点 g≈0.018，不破坏主干）、
远端 refine，并对直接路径加深监督。

原始设计说明：JAPI：关节特异性自适应后验推断（Joint-Adaptive Posterior Inference）

设计完全由 R61 理论结果驱动：
  · 误差主体是偏差 ||b||，且 K 次采样平均的地板就是 ||b||（S1/S2 已证 1/K 律）；
    故算法必须攻击偏差，而不是靠多次采样。
  · 后验方差有 55% 落在偏差方向（u'Su/trS≈0.55），K 平均只能消掉正交的那 45%，
    所以采样只作不确定性表达，不作主要增益来源。
  · 关节"是否落在已读区域内"使偏差从 0.0988 降到 0.0587（−41%），距离相关仅 |r|≤0.21
    ⇒ 覆盖是阶跃量，必须显式进入路由，而不是靠卷积隐式学到。
  · 逐关节可辨识比 SNR 决定 1/K 律是否成立（SNR<6 的 Waist/Thorax 偏差小、方差大），
    ⇒ 这些关节应偏向"先验收缩"，SNR 大的关节应偏向"系统偏差校正"。

结构（一次前向完成四件事）：
  1) 区域 token 主干：4 级卷积正好落到 12×6=72 区域，与读出掩码同一粒度。
  2) 全局结构层：g + 预算嵌入 -> 粗姿态 c（"全局人体结构"）。
  3) 关节层 + 运动链：按拓扑序（Waist->Thorax->{Neck->Head,LHand,RHand}；
     Waist->Hip->{LThigh->LShin->LFoot, RThigh->RShin->RFoot}）逐关节推断，
     每个关节吃父/祖父预测（长程运动学依赖），腕/踝因此获得链上上下文。
  4) 概率输出 + 先验收缩 + 逐关节 MoE：
     pred_j = prior_j + w_j * (c_j + delta_j - prior_j)
     w_j = sigmoid(gate(coverage, budget, sigma_j))        <- 可学习后验收缩（非后处理）
     sigma_j 异方差；MoE 3 专家按 [预算, 覆盖, g] 路由        <- 预算/观测内容路由
  另加 8 维条件潜变量 z（KL 正则），把"直接姿态后验"与"生成式感知"统一在同一网络：
  同一次前向给出后验均值，采样 z 给出后验分布（多采样平均只作不确定性表达）。

损失：逐关节 2 维高斯 NLL（可见性掩码）+ 0.5*L1 + beta*KL。

协议：全程受试者隔离。折 f 的训练集 = ds.folds(5,0)[f][0]；先验/能量统计只用训练集。
预算条件化：单模型 + 每样本随机预算（policy 随机 center/random），
           另设 --budget-mode indep 训练独立预算模型作容量对照。

产物 r61_out/JAPI_{tag}.json（含逐预算误差、逐关节、校准统计）
      r61_out/JAPI_pred_{tag}.npz（测试集逐帧预测与 sigma，供组合与嵌套协议复用）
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
DEST = os.path.join(HERE, "r61_out")
os.makedirs(DEST, exist_ok=True)
DIAG = float(np.hypot(R, C))
# R77：关节名与拓扑的唯一权威源在 r77_semantics。`JN` 保留为 **R55–R76 旧名**
# （历史产物标签兼容，勿用于新结论）；`JN_OFFICIAL` 才是官方 SLP 名序。
import r77_semantics as SEM  # noqa: E402

JN = list(SEM.LEGACY_NAMES)          # 旧名，仅历史兼容
JN_OFFICIAL = list(SEM.JOINT_NAMES)  # 官方名（R77 起新代码/新图注一律用这个）
# 拓扑序 + 父索引（-1 表示根）。以下为 **R63 冻结的 legacy 固定索引结构**
# （按旧名自洽；按官方名解释时 13 条边仅 7 条解剖相邻，见 R75_ERRATA §5）。
ORDER = list(SEM.LEGACY_ORDER)
PARENT = dict(SEM.LEGACY_PARENT)
GRAND = dict(SEM.LEGACY_GRAND)
DISTAL = list(SEM.LEGACY_DISTAL)     # 冻结口径：不是"双踝+双腕"
DIRJ = list(SEM.LEGACY_DIRJ)         # 冻结口径：不是"腕/踝"
TOPOLOGY_MODES = ("legacy", "anatomical", "independent")


def topology_of(mode):
    """返回 (order, parent, grand, distal, dirj)。legacy 与冻结值逐项相同。"""
    mode = str(mode or "legacy").lower()
    if mode not in TOPOLOGY_MODES:
        raise ValueError("unknown topology mode %r; expected one of %r"
                         % (mode, TOPOLOGY_MODES))
    order, parent, grand = SEM.TOPO[mode]
    if mode == "legacy":
        return list(order), dict(parent), dict(grand), list(SEM.LEGACY_DISTAL), list(SEM.LEGACY_DIRJ)
    # anatomical / independent：远端与骨段监督用官方口径（真远端 = 双踝+双腕）
    return list(order), dict(parent), dict(grand), list(SEM.DISTAL_TRUE), list(SEM.BONE_SUPERVISION)
KS = [1, 2, 4, 10, 20, 36, 72]
BUDGETS = [k / 72.0 for k in KS]
PRAD, PG = 16.0, 5


def sample_patches(x, cen_px):
    """x (B,2,R,C); cen_px (B,NJ,2) 像素(col,row) -> (B,NJ,2,PG*PG) 全分辨率斑块"""
    B = x.shape[0]
    off = torch.linspace(-PRAD, PRAD, PG, device=x.device)
    oy, ox = torch.meshgrid(off, off, indexing="ij")
    ox, oy = ox.reshape(-1), oy.reshape(-1)
    px = cen_px[..., 0:1] + ox[None, None]
    py = cen_px[..., 1:2] + oy[None, None]
    gx = 2.0 * (px + 0.5) / C - 1.0
    gy = 2.0 * (py + 0.5) / R - 1.0
    grid = torch.stack([gx, gy], -1).reshape(B, NJ * PG * PG, 1, 2)
    p = torch.nn.functional.grid_sample(x, grid, mode="bilinear", padding_mode="zeros",
                                        align_corners=False)
    return p.reshape(B, NJ, 2, PG * PG)
PERM = None                  # 泄漏对照：若设置，训练目标按该置换取（打乱标签）


class Trunk(nn.Module):
    """4 级卷积，末层特征图恰为 12x6=72 区域 token。"""

    def __init__(self, w=32):
        super().__init__()
        self.f1 = nn.Sequential(nn.Conv2d(2, w, 4, 4), nn.GroupNorm(4, w), nn.SiLU())
        self.f = nn.Sequential(
            nn.Conv2d(w, w * 2, 3, 2, 1), nn.GroupNorm(8, w * 2), nn.SiLU(),
            nn.Conv2d(w * 2, w * 3, 3, 2, 1), nn.GroupNorm(8, w * 3), nn.SiLU(),
            nn.Conv2d(w * 3, w * 4, 3, 1, 1), nn.GroupNorm(8, w * 4), nn.SiLU())
        self.d = w * 4
        self.g = nn.Sequential(nn.Linear(self.d, 128), nn.SiLU())
        self.proj = nn.Conv2d(w, 16, 1)

    def forward(self, x):
        f1 = self.f1(x)                                   # (B,w,48,21)
        Fm = self.f(f1)
        B, d, h, ww = Fm.shape
        tok = Fm.permute(0, 2, 3, 1).reshape(B, h * ww, d)  # (B,72,d)
        return tok, self.g(tok.mean(1)), self.proj(f1)


class JAPI(nn.Module):
    def __init__(self, w=32, cond=128, nexp=3, zlat=8, qdim=96, ablate="none", rgrid=3,
                 dfreeze=False, topo="legacy"):
        super().__init__()
        self.ab = ablate
        self.dfreeze = bool(dfreeze)
        # R77：拓扑模式。默认 "legacy" ⇒ 与 R63 冻结前向逐位一致。
        self.topo = str(topo or "legacy").lower()
        (_o, _p, _g, _d, _dj) = topology_of(self.topo)
        self.order = list(_o)
        self.parent = dict(_p)
        self.grand = dict(_g)
        self.distal = list(_d)
        self.dirj = list(_dj)
        # independent 必须**结构上**不读父/祖父（不靠 parent 表恰为 -1）
        self.use_chain = (self.topo != "independent")
        self.trunk = Trunk(w)
        d = self.trunk.d
        self.eb = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.q = nn.Parameter(torch.randn(NJ, d) * 0.02)
        self.kq = nn.Parameter(torch.zeros(NJ, 1))
        self.jemb = nn.Parameter(torch.randn(NJ, 16) * 0.05)
        self.glob = nn.Sequential(nn.Linear(128 + 32, 128), nn.SiLU(), nn.Linear(128, 2 * NJ))
        nn.init.zeros_(self.glob[-1].weight); nn.init.zeros_(self.glob[-1].bias)
        # 潜变量
        self.qz = nn.Sequential(nn.Linear(128 + 32, 64), nn.SiLU(), nn.Linear(64, 2 * zlat))
        self.fz = nn.Sequential(nn.Linear(zlat, 2 * qdim), nn.SiLU())
        # 逐关节节点
        ind = d + 128 + 32 + 2 + 2 + 2 + 2 + 16 + 4   # fj,g,e,pj,c,pj_p,pj_g,jemb,(cov,dmin,b,1)
        self.node = nn.ModuleList([nn.Sequential(nn.Linear(ind, qdim), nn.SiLU(),
                                                 nn.Linear(qdim, qdim), nn.SiLU())
                                   for _ in range(NJ)])
        self.res = nn.ModuleList([nn.Linear(qdim, nexp * 2) for _ in range(NJ)])
        self.ls = nn.ModuleList([nn.Linear(qdim, 2) for _ in range(NJ)])
        self.rt = nn.ModuleList([nn.Linear(qdim, nexp) for _ in range(NJ)])
        self.gt = nn.ModuleList([nn.Linear(qdim, 1) for _ in range(NJ)])
        self.lb = nn.Parameter(torch.zeros(NJ, 72))     # 逐关节区域偏置（软掩码，不硬屏蔽）
        self.cj = nn.Parameter(torch.zeros(NJ))         # 逐关节门控偏置
        self.sp = nn.Parameter(torch.full((NJ,), -2.20))  # log 先验尺度 s_j（softplus->0.1）
        for j in range(NJ):
            nn.init.constant_(self.ls[j].bias, -4.6)     # sigma≈0.1（归一化）= 21 px
        if ablate == "moe":
            self.moe_head = nn.Sequential(nn.Linear(128 + 32 + zlat, 192), nn.SiLU(),
                                          nn.Linear(192, 192), nn.SiLU())
            self.moe_out = nn.Linear(192, nexp * 2 * NJ)
            self.moe_ls = nn.Linear(192, 2 * NJ)
            self.moe_rt = nn.Linear(192, nexp)
        # ---- R62 新增：直接观测路径（局部斑块 -> 坐标偏移）与其可靠性门控 ----
        self.penc = nn.Sequential(nn.Linear(2 * PG * PG, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU())
        self.dhead = nn.Sequential(nn.Linear(96 + 16 + 4, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.dout = nn.Linear(128, 2)
        nn.init.zeros_(self.dout.weight); nn.init.zeros_(self.dout.bias)
        self.gmlp = nn.Sequential(nn.Linear(96 + 16 + 4, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.gmlp[-1].weight); nn.init.zeros_(self.gmlp[-1].bias)
        self.dref = nn.Sequential(nn.Linear(qdim + 96 + 4, 96), nn.SiLU(), nn.Linear(96, 2))
        nn.init.zeros_(self.dref[-1].weight); nn.init.zeros_(self.dref[-1].bias)
        # 级联精修：在**第一遍估计的位置**上取 48x21 特征图的高分辨率局部窗口
        self.rconv = nn.Sequential(nn.Conv2d(16, 24, 3, 1, 1), nn.GroupNorm(4, 24), nn.SiLU())
        self.rgrid = int(rgrid)
        npos = self.rgrid * self.rgrid
        self.rhead = nn.Sequential(nn.Linear(24 * npos + 2 + 1 + 16, 128), nn.SiLU(), nn.Linear(128, 2))
        nn.init.zeros_(self.rhead[-1].weight); nn.init.zeros_(self.rhead[-1].bias)
        # ---- R63 新增：骨段方向场监督头（腕/踝/小腿），训练期辅助监督 ----
        self.dh = nn.ModuleList([nn.Linear(qdim, 2) for _ in range(NJ)])
        self.refine = True
        self._dir = None
        self._cov = None
        self.nexp, self.zlat, self.qdim, self.d = nexp, zlat, qdim, d
        # 区域中心（归一化坐标）
        cen = np.array([[0.5 * (SP.RB[i] + SP.RB[i + 1]), 0.5 * (SP.CB[j] + SP.CB[j + 1])]
                        for i in range(SP.NR) for j in range(SP.NC)], np.float32) / DIAG
        self.register_buffer("cen", torch.from_numpy(cen))

    def forward(self, x, bvec, rread, prior, samplez=False, z=None):
        """x (B,2,R,C); bvec (B,); rread (B,72) 读到的区域; prior (14,2) 归一化先验"""
        tok, g, f2 = self.trunk(x)
        B = tok.shape[0]
        e = self.eb(torch.stack([bvec, rread.sum(1) / 72.0], 1))     # (B,32)
        # 潜变量
        mu, lv = self.qz(torch.cat([g, e], 1)).chunk(2, -1)
        if z is None:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training or samplez else mu
        fi = self.fz(z).reshape(B, 2, self.qdim)                    # (B,2,qdim)
        gam, bet = fi[:, 0], fi[:, 1]
        c = self.glob(torch.cat([g, e], 1)).reshape(B, NJ, 2)       # 相对先验的全局偏移
        # 逐关节注意力（软掩码偏置）
        att = torch.einsum("bnd,kd->bkn", tok, self.q) / (self.d ** 0.5)
        att = att + self.lb[None] + self.kq[None, :, 0:1] * rread[:, None, :]
        aw = torch.softmax(att, -1)
        fj = torch.einsum("bkn,bnd->bkd", aw, tok)                  # (B,NJ,d)
        cov = torch.einsum("bkn,bn->bk", aw, rread)                 # 软覆盖率
        self._cov = cov                                             # R64：供覆盖率门控损失使用
        # 先验到最近已读区域的距离（只用先验与读出模式，无标签）
        dp = torch.cdist(prior[None].expand(B, -1, -1), self.cen[None].expand(B, -1, -1))  # (B,NJ,72)
        big = torch.where(rread[:, None, :] > 0.5, dp, torch.full_like(dp, 9.9))
        dmin = big.min(-1).values
        pj_anchor = prior[None].expand(B, -1, -1)
        # R63：`noprior` 真正去均值姿态先验 —— 锚点置零（此前是空操作）
        pj = torch.zeros_like(pj_anchor) if self.ab == "noprior" else pj_anchor
        # 直接路径：始终在先验位置取斑块（与锚点解耦，避免 noprior 把斑块打到图像角落）
        pt = sample_patches(x, pj_anchor * DIAG)
        hd = self.penc(pt.reshape(B, NJ, -1))
        en = pt[:, :, 0].mean(-1, keepdim=True)
        df = self.dhead(torch.cat([hd, self.jemb[None].expand(B, -1, -1), cov[..., None],
                                   dmin[..., None], bvec[:, None, None].expand(-1, NJ, -1), en], -1))
        yD = pj + self.dout(df).clamp(-0.6, 0.6)
        out = torch.zeros(B, NJ, 2, device=x.device)
        ls = torch.zeros(B, NJ, 2, device=x.device)
        wgt = torch.zeros(B, NJ, device=x.device)
        if self.ab == "moe":
            hm = self.moe_head(torch.cat([g, e, z], 1))
            r = self.moe_out(hm).reshape(B, self.nexp, NJ, 2)
            rw = torch.softmax(self.moe_rt(hm), -1)
            c2 = (r * rw[:, :, None, None]).sum(1)
            lsv = self.moe_ls(hm).reshape(B, NJ, 2).clamp(-8.0, 0.0)
            sj = F.softplus(self.sp)[None]
            sig = torch.exp(0.5 * lsv).mean(-1)
            lam = sj ** 2 / (sj ** 2 + sig ** 2 + 1e-9)
            return prior[None] + lam[..., None] * c2, lsv, lam, (mu, lv)
        if self.ab in ("noattn", "plain"):
            fj = g[:, None, :].expand(B, NJ, -1)
        dirs = {}
        for j in self.order:
            p, gp = self.parent[j], self.grand[j]
            noch = (self.ab in ("nochain", "plain")) or (not self.use_chain)
            pj_p = out[:, p] if p >= 0 and not noch else torch.zeros(B, 2, device=x.device)
            pj_g = out[:, gp] if gp >= 0 and not noch else torch.zeros(B, 2, device=x.device)
            if self.ab == "gchain":
                # 预算门控链（R62）：读出率高时抑制链式传递（避免父关节误差传播）
                sc = (1.0 - bvec).clamp(0.0, 1.0)
                pj_p = pj_p * sc[:, None]
                pj_g = pj_g * (sc[:, None] ** 2)
            elif self.ab == "gchain_o":
                # R63：观测驱动的逐关节结构控制。sc_j 只由"该关节在已读区域上的
                # 注意力质量" cov_j 决定（cov 来自读出掩码与注意力，不含预算标量、无标签）。
                # 链强度：父关节用 sc_j，祖父用 sc_j^2（二级传递应更快衰减）。
                sc = (1.0 - cov).clamp(0.0, 1.0)                 # (B,NJ)
                if p >= 0 and not noch:
                    pj_p = pj_p.clone() * sc[:, p:p + 1]
                if gp >= 0 and not noch:
                    pj_g = pj_g.clone() * (sc[:, gp:gp + 1] ** 2)
            h = torch.cat([fj[:, j], g, e, pj[:, j], c[:, j], pj_p, pj_g,
                           self.jemb[j][None].expand(B, -1),
                           cov[:, j:j + 1], dmin[:, j:j + 1], bvec[:, None],
                           torch.zeros(B, 1, device=x.device)], 1)
            h = self.node[j](h)
            h = h * (1 + torch.tanh(gam)) + bet
            # R63：骨段方向场（单位向量），只对腕/踝/小腿
            if j in self.dirj:
                # R64：`dfreeze` 让方向头只读冻结特征（纯探针），不向主干回传梯度
                hin = h.detach() if self.dfreeze else h
                dirs[j] = nn.functional.normalize(self.dh[j](hin), dim=-1, eps=1e-6)
            r = self.res[j](h).reshape(B, self.nexp, 2)
            rw = torch.softmax(self.rt[j](h), -1)
            # plain: 退化为单专家（去掉逐关节 MoE 路由）
            dlt = r[:, 0] if self.ab == "plain" else (r * rw[..., None]).sum(1)
            lsv = self.ls[j](h).clamp(-8.0, 0.0)
            ls[:, j] = lsv
            # 闭式后验收缩：lambda = s^2/(s^2+sigma^2)，s 为逐关节学习的先验尺度
            sj = F.softplus(self.sp[j])
            sig = torch.exp(0.5 * lsv).mean(-1)
            lam = sj ** 2 / (sj ** 2 + sig ** 2 + 1e-9)
            if self.ab in ("nolam", "plain"):
                lam = torch.ones_like(lam)
            base = pj[:, j] + lam[:, None] * (c[:, j] + dlt)
            if self.ab in ("ionly", "plain"):
                gj = torch.zeros(B, 1, device=x.device)
            elif self.ab == "donly":
                # R63：`donly` 真正只用直接观测路径（此前是空操作）
                gj = torch.ones(B, 1, device=x.device)
            else:
                gz = self.gmlp(torch.cat([hd[:, j], self.jemb[j][None].expand(B, -1),
                                          cov[:, j:j + 1], dmin[:, j:j + 1],
                                          bvec[:, None], en[:, j]], -1))
                gj = torch.sigmoid(-4.0 + gz + self.cj[j])
            ycorr = yD[:, j]
            if j in self.distal:
                ycorr = ycorr + self.dref(torch.cat([h, hd[:, j], yD[:, j], pj[:, j]], -1)).clamp(-0.4, 0.4)
            out[:, j] = base + gj * (ycorr - base)
            wgt[:, j] = lam * (1 - gj[:, 0]) + gj[:, 0]
        # ---- 级联精修：pass-1 位置 -> 48x21 图上 rg*rg 邻域（步长 4 px） -> 残差 ----
        if self.refine:
            g2 = self.rconv(f2)                                   # (B,24,48,21)
            H2, W2 = g2.shape[-2:]
            rg = self.rgrid
            half = rg // 2
            offy = torch.arange(-half, half + 1, device=x.device).float() * 4.0
            gy, gx = torch.meshgrid(offy, offy, indexing="ij")
            npos = rg * rg
            base = out * DIAG
            px = (base[..., 0:1] / 4.0) + gx.reshape(-1)[None, None] / 4.0
            py = (base[..., 1:2] / 4.0) + gy.reshape(-1)[None, None] / 4.0
            nx = 2.0 * (px + 0.5) / W2 - 1.0
            ny = 2.0 * (py + 0.5) / H2 - 1.0
            grid = torch.stack([nx, ny], -1).reshape(B, NJ * npos, 1, 2)
            pat = torch.nn.functional.grid_sample(g2, grid, mode="bilinear",
                                                  padding_mode="zeros", align_corners=False)
            pat = pat.reshape(B, 24, NJ, npos).permute(0, 2, 1, 3).reshape(B, NJ, 24 * npos)
            rd = self.rhead(torch.cat([pat, (out - pj) * DIAG,
                                       bvec[:, None, None].expand(-1, NJ, -1),
                                       self.jemb[None].expand(B, -1, -1)], -1))
            out = out + rd.reshape(B, NJ, 2).clamp(-0.15, 0.15) / DIAG
        self._dbg = (yD, out)
        self._dir = (torch.stack([dirs[j] for j in self.dirj], 1)
                     if all(j in dirs for j in self.dirj) else None)
        return out, ls, wgt, (mu, lv)


def build_prior(ds, tr):
    J, V = ds.J, ds.V > 0
    pr = np.stack([J[tr][V[tr][:, j], j].mean(0) if V[tr][:, j].any() else J[tr][:, j].mean(0)
                   for j in range(NJ)]).astype(np.float32)
    return pr / DIAG


RM = None


def init_masks():
    global RM
    if RM is None:
        RM = np.stack([SP.RMASK[k] for k in range(SP.NRG)]).astype(np.float32)


def make_batch(ds, idx, budget, policy, rng, meanE, layout=None):
    """向量化取批：复用缓存的 ds.xn，区域掩码按 72x192x84 查表合成（不再逐样本 Python 循环）。

    layout: 指定读出区域 id 列表时（布局实验用），直接取前 k 个，忽略 policy。
    """
    init_masks()
    n = len(idx)
    k = max(1, int(round(budget * SP.NRG)))
    if layout is not None:
        sel = np.tile(np.asarray(layout[:k], dtype=np.int64), (n, 1))
    elif policy == "center":
        sel = np.tile(SP.sel_center(k, meanE), (n, 1))
    else:
        sel = SP.sel_random(k, n, np.random.RandomState(rng.randint(1 << 30)))
    rr = np.zeros((n, SP.NRG), np.float32)
    np.put_along_axis(rr, sel, 1.0, 1)
    keep = np.take(rr, SP.RID, axis=1)                 # (n,R,C) via 区域 id 查表
    x0 = float((0.0 - ds.mu) / ds.sd)
    v = ds.xn[idx] * keep + x0 * (1.0 - keep)
    inp = np.stack([v, np.broadcast_to(keep, v.shape)], 1).astype(np.float32)
    gt = (ds.J[PERM[idx] if PERM is not None else idx] / DIAG).astype(np.float32)
    vis = (ds.V[idx] > 0).astype(np.float32)
    return torch.from_numpy(inp), torch.from_numpy(rr), torch.from_numpy(gt), torch.from_numpy(vis)


def gauss_nll(pred, ls, gt, vis):
    s2 = torch.exp(ls)
    nll = 0.5 * ((pred - gt) ** 2 / s2 + ls + np.log(2 * np.pi))
    nll = (nll * vis[..., None]).sum() / (2 * vis.sum() + 1e-6)
    l1 = ((pred - gt).abs() * vis[..., None]).sum() / (2 * vis.sum() + 1e-6)
    return nll, l1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--budget-mode", default="cond", choices=["cond", "indep"])
    ap.add_argument("--fixed-budget", type=float, default=0.28)
    ap.add_argument("--kl", type=float, default=1e-3)
    ap.add_argument("--nllw", type=float, default=0.2)
    ap.add_argument("--aux", type=float, default=0.0)
    ap.add_argument("--refine", type=int, default=1)
    ap.add_argument("--rgrid", type=int, default=3)
    ap.add_argument("--perm", action="store_true")
    ap.add_argument("--ablate", default="none",
                    choices=["none", "noprior", "nolam", "nochain", "noattn", "moe",
                             "ionly", "donly", "plain", "gchain", "gchain_o"])
    ap.add_argument("--dirw", type=float, default=0.0,
                    help="R63：骨段方向场监督权重（0=关闭，与 R62 完全一致）")
    ap.add_argument("--dirgate", default="none", choices=["none", "hard", "soft"],
                    help="R64：方向场损失的覆盖率门控 —— none=无条件（R63 行为）；"
                         "hard=1{cov<covstar}；soft=(1-cov)")
    ap.add_argument("--covstar", type=float, default=0.238,
                    help="R64：硬门控临界覆盖率（R63 受控回归的符号翻转点）")
    ap.add_argument("--dirfreeze", action="store_true",
                    help="R64：方向头只读冻结特征（纯探针），不向主干回传梯度")
    ap.add_argument("--inner", type=int, default=-1)
    ap.add_argument("--inner-k", type=int, default=4, dest="inner_k")
    ap.add_argument("--tag", default="")
    ap.add_argument("--steps-per-epoch", type=int, default=0)
    ap.add_argument("--det", action="store_true",
                    help="R65：固定 interop 线程=1 并开启算子确定性阶梯（用于验证并发无关性）")
    a = ap.parse_args()
    global PERM
    torch.set_num_threads(a.threads)
    if a.det:
        # R65-A：把"能固定的都固定"。intra-op 线程由 --threads 决定；interop 线程默认随
        # 机器可用核数变化，可能是跨进程差异的候选来源，显式压到 1。
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.RandomState(a.seed)
    tag = a.tag or "f%d_s%d_%s" % (a.fold, a.seed, a.budget_mode)

    ds = L.Data()
    if a.perm:
        PERM = np.random.RandomState(999).permutation(len(ds.P))
    tr, te = ds.folds(5, 0)[a.fold]
    if a.inner >= 0:
        # 嵌套协议：把外层训练集按受试者再切 inner_k 份，本次只训练其余份、在留出份上出 OOF
        subs = np.unique(ds.sid[tr])
        perm_i = np.random.RandomState(4321).permutation(len(subs))
        grp = set(subs[perm_i[a.inner::a.inner_k]].tolist())
        m_ = np.array([s in grp for s in ds.sid])
        itr, ite = tr[~m_[tr]], tr[m_[tr]]
        tr, te = itr, ite
        print("[inner %d/%d] train %d inner-test %d subj %d"
              % (a.inner, a.inner_k, len(tr), len(te), len(grp)), flush=True)
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    prior_np = build_prior(ds, tr)
    dev = torch.device("cuda" if (a.device == "cuda" and torch.cuda.is_available()) else "cpu")
    prior = torch.from_numpy(prior_np).to(dev)
    net = JAPI(w=a.width, ablate=a.ablate, rgrid=a.rgrid, dfreeze=a.dirfreeze)
    net.refine = bool(a.refine)
    net = net.to(dev)
    npar = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    spe = a.steps_per_epoch or max(1, len(tr) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr * 3, total_steps=a.epochs * spe,
                                                pct_start=0.25)
    print("[%s] params %.2fM  train %d  test %d  spe %d" % (tag, npar / 1e6, len(tr), len(te), spe),
          flush=True)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        run = 0.0
        perm = rng.permutation(len(tr))
        for s in range(spe):
            idx = tr[perm[s * a.bs:(s + 1) * a.bs]]
            if len(idx) < 8:
                continue
            if a.budget_mode == "cond":
                bud = float(BUDGETS[rng.randint(len(BUDGETS))])
            else:
                bud = a.fixed_budget
            pol = "center" if rng.rand() < 0.7 else "random"
            x, rr, gt, vis = make_batch(ds, idx, bud, pol, rng, meanE)
            x, rr, gt, vis = x.to(dev), rr.to(dev), gt.to(dev), vis.to(dev)
            pred, ls, wgt, (mu, lv) = net(x, torch.full((len(idx),), bud, device=dev), rr, prior)
            nll, l1 = gauss_nll(pred, ls, gt, vis)
            kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
            aux = 0.0
            if a.aux > 0 and getattr(net, "_dbg", None) is not None:
                yD_, _ = net._dbg
                aux = ((yD_ - gt).abs() * vis[..., None]).sum() / (2 * vis.sum() + 1e-6)
            loss = l1 + a.aux * aux + a.nllw * nll + a.kl * kl
            if a.dirw > 0 and getattr(net, "_dir", None) is not None:
                # R63 方向场：预测单位骨向量与真值单位骨向量的余弦一致（只对 DIRJ）
                dpred = net._dir                                            # (B,6,2)
                gp_ = torch.stack([gt[:, PARENT[j]] for j in DIRJ], 1)
                gc_ = torch.stack([gt[:, j] for j in DIRJ], 1)
                vm_ = torch.stack([vis[:, j] * vis[:, PARENT[j]] for j in DIRJ], 1)
                # R64：覆盖率门控 —— 只在"该关节几乎没被观测"时施加余弦约束。
                # 依据 R63 §1.1：cov*≈0.238 是结构先验收益的符号翻转点。
                if a.dirgate != "none" and getattr(net, "_cov", None) is not None:
                    cvd = net._cov[:, DIRJ]                                 # (B,6)
                    if a.dirgate == "hard":
                        vm_ = vm_ * (cvd < a.covstar).float()
                    else:
                        vm_ = vm_ * (1.0 - cvd).clamp(0.0, 1.0)
                bv_ = gc_ - gp_
                bu_ = bv_ / (bv_.norm(dim=-1, keepdim=True) + 1e-6)
                # 分母用"同一被门控的掩码"，否则门控会稀释而非取消该约束
                dl = ((1.0 - (dpred * bu_).sum(-1)) * vm_).sum() / (vm_.sum() + 1e-6)
                loss = loss + a.dirw * dl
            opt.zero_grad()
            loss.backward()
            if a.dirfreeze:
                # R64：纯探针控制组必须与主线**逐位可比**。全局 clip_grad_norm_ 会把
                # 方向头的梯度算进总范数，从而改变主干的有效步长（实测导致 ±5% 漂移）。
                # 主线（dirw=0）时 dh 无梯度，等价于"只裁非 dh 参数"；故这里显式分组裁剪。
                g_main = [p for n, p in net.named_parameters() if not n.startswith("dh.")]
                nn.utils.clip_grad_norm_(g_main, 5.0)
                nn.utils.clip_grad_norm_(net.dh.parameters(), 5.0)
            else:
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            run += float(loss)
        print("  ep %2d loss %.4f  %.0fs" % (ep, run / spe, time.time() - t0), flush=True)

    # ---- 评估：四个预算 × center 策略（与 pflow/gen-flow 同协议）----
    net.eval()
    res = {"tag": tag, "ablate": a.ablate, "device": str(dev), "fold": a.fold, "seed": a.seed, "params": int(npar), "inner": a.inner,
           "budget_mode": a.budget_mode, "epochs": a.epochs, "sec_train": time.time() - t0,
           "dirw": a.dirw, "dirgate": a.dirgate, "covstar": a.covstar, "dfreeze": bool(a.dirfreeze),
           "det": bool(a.det),
           "env": {"intra": torch.get_num_threads(),
                   "interop": torch.get_num_interop_threads() if hasattr(torch, "get_num_interop_threads") else -1,
                   "OMP": os.environ.get("OMP_NUM_THREADS"), "MKL": os.environ.get("MKL_NUM_THREADS"),
                   "torch": torch.__version__, "numpy": np.__version__,
                   "py": sys.version.split()[0]},
           "budgets": {}}
    preds = {}
    bs = 256
    for bud in BUDGETS:
        allp, alls = [], []
        with torch.no_grad():
            for i in range(0, len(te), bs):
                idx = te[i:i + bs]
                x, rr, gt, vis = make_batch(ds, idx, bud, "center", rng, meanE)
                p, ls, wg, _ = net(x.to(dev), torch.full((len(idx),), bud, device=dev),
                                   rr.to(dev), prior)
                allp.append(p.detach().cpu().numpy())
                alls.append(ls.detach().cpu().numpy())
        P_ = np.concatenate(allp).astype(np.float32) * DIAG
        S_ = np.concatenate(alls).astype(np.float32)
        gt = ds.J[te]
        vis = ds.V[te]
        e = float(np.mean(np.nanmean(joint_err(P_, gt, vis), axis=1)))
        per_j = np.nanmean(joint_err(P_, gt, vis), axis=0)
        # 校准：预测 sigma 与真实误差的关系
        sig = np.exp(0.5 * S_).mean(-1) * DIAG
        err = np.linalg.norm(P_ - gt, axis=-1)
        ok = vis > 0
        corr = float(np.corrcoef(sig[ok], err[ok])[0, 1])
        # 覆盖率：|e| <= 1.96 sigma
        covr = float(np.mean((err[ok] <= 1.96 * sig[ok]).astype(float)))
        kk = max(1, int(round(bud * SP.NRG)))
        res["budgets"]["k%d" % kk] = {"err": e, "frac": kk / 72.0,
                                      "per_joint": {JN[j]: float(per_j[j]) for j in range(NJ)},
                                      "sig_err_corr": corr, "cov_95": covr}
        preds["k%d" % kk] = P_
        preds["s%d" % kk] = S_
        print("  [%s] k=%-3d err %.5f  sig-corr %.3f  cov95 %.3f" % (tag, kk, e, corr, covr),
              flush=True)
    torch.save(net.state_dict(), os.path.join("r62_out", "JAPI3_%s.pt" % tag))
    with open(os.path.join("r62_out", "JAPI3_%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join("r62_out", "pred_%s.npz" % tag), te=te, prior=prior_np,
                        **{("p" + k): v for k, v in preds.items() if k.startswith("k")},
                        **{("ps" + k[1:]): v for k, v in preds.items() if k.startswith("s")})
    print("saved JAPI3_%s.json" % tag, flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""R55 | 两个成熟先进模型的真实实现（ConvNeXt-Tiny 与 MAE-ViT）

二者都是公开论文架构（Liu et al. CVPR2022；He et al. CVPR2022），
本文件按原论文结构重实现并适配 192x84 单通道压力场 -> 14 关节热图。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NJ = 14
R, C = 192, 84


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        m = torch.empty(x.shape[0], 1, 1, 1, device=x.device).bernoulli_(keep)
        return x / keep * m


def ln_c(x, ln):
    """channel-first -> LayerNorm(最后一维) -> channel-first"""
    return ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class CNXBlock(nn.Module):
    def __init__(self, dim, dp=0.0):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim) * 1e-6)
        self.dp = DropPath(dp)

    def forward(self, x):
        h = self.dw(x).permute(0, 2, 3, 1)
        h = self.pw2(self.act(self.pw1(self.norm(h))))
        h = self.gamma * h
        return x + self.dp(h.permute(0, 3, 1, 2))


class ConvNeXtPose(nn.Module):
    """ConvNeXt-Tiny 主干（stem 4x，48x21）+ 解码头；层归一化对分辨率自适应。"""

    def __init__(self, dims=(64, 128, 256, 384), depths=(3, 3, 9, 3), dp=0.0, nj=NJ, recon=False):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, dims[0], 4, stride=4), nn.GroupNorm(1, dims[0]))
        blocks = []
        for i, (d, dep) in enumerate(zip(dims, depths)):
            if i > 0:
                blocks.append(nn.Sequential(nn.LayerNorm(dims[i - 1], eps=1e-6),
                                            nn.Conv2d(dims[i - 1], d, 3, stride=2, padding=1)))
            blocks.append(nn.Sequential(*[CNXBlock(d, dp) for _ in range(dep)]))
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.head = nn.Sequential(
            nn.Conv2d(dims[-1], 128, 3, padding=1), nn.GELU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, nj, 1))
        # 可选：缺失区压力重建头（训练期辅助任务，推理不用）
        self.recon = None
        if recon:
            self.recon = nn.Sequential(
                nn.Conv2d(dims[-1], 128, 3, padding=1), nn.GELU(),
                nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.GELU(),
                nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.GELU(),
                nn.Conv2d(32, 1, 1))

    def forward(self, x, return_feat=False):
        h = self.stem(x)
        for b in self.blocks:
            if isinstance(b[0], nn.LayerNorm):
                h = b[0](h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                h = b[1](h)
            else:
                h = b(h)
        f = self.norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        hm = self.head(f)
        hm = F.interpolate(hm, size=(R, C), mode="bilinear", align_corners=False)
        if return_feat:
            return hm, f
        return hm


class PatchEmbed(nn.Module):
    def __init__(self, p=12, dim=192):
        super().__init__()
        self.p = p
        self.proj = nn.Conv2d(1, dim, p, stride=p)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, dim, heads, dp=0.0, mlp=4.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.att = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=dp)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp)), nn.GELU(), nn.Linear(int(dim * mlp), dim))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.att(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class MAEViT(nn.Module):
    """MAE (He et al. 2022)：patch 12 -> 16x7=112 token；编码器 6 层，解码器 2 层。"""

    def __init__(self, dim=192, depth=6, heads=6, dec=128, dec_depth=2, p=12):
        super().__init__()
        self.p = p
        self.patch = PatchEmbed(p, dim)
        n = (R // p) * (C // p)
        self.pos = nn.Parameter(torch.zeros(1, n, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.enc2dec = nn.Linear(dim, dec)
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, dec))
        nn.init.trunc_normal_(self.mask_tok, std=0.02)
        self.dec_pos = nn.Parameter(torch.zeros(1, n, dec))
        nn.init.trunc_normal_(self.dec_pos, std=0.02)
        self.dec_blocks = nn.ModuleList([Block(dec, 4) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(dec)
        self.dec_pred = nn.Linear(dec, p * p)
        self.pose_head = nn.Linear(dim, NJ * p * p)

    def encode(self, x, keep_idx=None):
        t = self.patch(x) + self.pos
        if keep_idx is not None:
            bs, n, d = t.shape
            t = torch.gather(t, 1, keep_idx.unsqueeze(-1).expand(-1, -1, d))
        for b in self.blocks:
            t = b(t)
        return self.norm(t)

    def forward_mae(self, x, mask_ratio=0.5):
        bs = x.shape[0]
        t = self.patch(x)
        n = t.shape[1]
        nk = int(n * (1 - mask_ratio))
        ids = torch.rand(bs, n, device=x.device).argsort(1)
        keep, masked = ids[:, :nk], ids[:, nk:]
        enc = self.encode(x, keep)
        dec = self.enc2dec(enc)
        m = self.mask_tok.expand(bs, masked.shape[1], -1)
        full = torch.cat([dec, m], 1)
        order = torch.argsort(torch.cat([keep, masked], 1), 1)
        full = torch.gather(full, 1, order.unsqueeze(-1).expand(-1, -1, full.shape[-1]))
        full = full + self.dec_pos
        for b in self.dec_blocks:
            full = b(full)
        pred = self.dec_pred(self.dec_norm(full))
        xp = F.unfold(x, self.p, stride=self.p).transpose(1, 2)
        return ((pred - xp) ** 2)[:, masked].mean()

    def forward_pose(self, x):
        enc = self.encode(x)
        p = self.pose_head(enc)
        bs, n, _ = p.shape
        H, W = R // self.p, C // self.p
        p = p.reshape(bs, H, W, NJ, self.p, self.p).permute(0, 3, 1, 4, 2, 5)
        return p.reshape(bs, NJ, H * self.p, W * self.p)

    def forward(self, x):
        return self.forward_pose(x)


def count(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


if __name__ == "__main__":
    x = torch.randn(2, 1, R, C)
    a = ConvNeXtPose()
    print("ConvNeXt-Tiny params %.1fM out" % count(a), tuple(a(x).shape))
    b = MAEViT()
    print("MAE-ViT params %.1fM pose" % count(b), tuple(b.forward_pose(x).shape), "mae %.4f" % b.forward_mae(x).item())

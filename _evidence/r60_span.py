# -*- coding: utf-8 -*-
"""R60-A2 | SPAN: 空间对齐的区域条件 + 关节级推断（不重建压力场）

动机（可证伪假设 H-R60-1）
------------------------
现有的概率姿态模型（pflow，全读出 0.0739）把条件压成**全局平均池化**向量，
而热图回归（plain，全读出 0.06126）保留了完整空间分辨率。两者差 0.0126，
若主因是"位置信息被 GAP 抹掉"，则把条件换成**空间对齐的区域 token** 应当
把差距补回来。这是可检验的：SPAN 全读出若接近 0.0612 ⇒ 假设成立。

结构（与 pflow / 场生成都不同）
------------------------------
1. CNN 主干到 (B,64,48,21)，自适应池化到 **12×6 = 72 个区域 token**，
   与 R55 的读出区域网格**同一粒度**——条件与观测在空间上一一对齐；
2. 未读区域不是填 0/x0，而是替换为可学的 `unread` 嵌入（避免"真读到 0"与
   "没读"混淆，这是 mask 族 rho=0.0224 表征代价的候选来源）；
3. 14 个关节 query + 关节先验位置编码，经 Transformer 解码器对 72 token
   做交叉注意力，直接输出关节坐标——**只推断任务量，不重建压力场**；
4. 可选骨长一致性（只在两端可见的样本上约束）。

公平性：数据划分、读出策略、评测口径（joint_err 仅可见关节）与 R55C/R56 完全一致。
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
import r60_core as K  # noqa: E402
from r55_data import C, NJ, R  # noqa: E402

DIAG = float(np.hypot(R, C))


def _dev():
    return torch.device("cpu" if os.environ.get("R60_DEV") == "cpu"
                        else ("cuda" if torch.cuda.is_available() else "cpu"))

NTR, NTC = 12, 6


class RegionEncoder(nn.Module):
    def __init__(self, dim=96, nch=1):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(nch, 24, 4, stride=4), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GroupNorm(4, 48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GroupNorm(4, 64), nn.SiLU())
        self.proj = nn.Linear(64 + 1, dim)          # +1: 该区域被读到的份额

    def forward(self, x, mreg):
        h = self.f(x)                                # (B,64,24,21)
        h = F.adaptive_avg_pool2d(h, (NTR, NTC))     # (B,64,12,6)
        h = h.flatten(2).transpose(1, 2)             # (B,72,64)
        return self.proj(torch.cat([h, mreg], -1))   # (B,72,dim)


class Decoder(nn.Module):
    def __init__(self, dim=96, depth=2, heads=4):
        super().__init__()
        self.q = nn.Parameter(torch.randn(NJ, dim) * 0.02)
        self.pos = nn.Parameter(torch.randn(NJ, dim) * 0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerDecoderLayer(dim, heads, dim * 2, batch_first=True,
                                       dropout=0.1, norm_first=True)
            for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 2)

    def forward(self, tok, key_mask=None):
        b = tok.shape[0]
        q = (self.q + self.pos)[None].expand(b, -1, -1)
        for blk in self.blocks:
            q = blk(q, tok, memory_key_padding_mask=key_mask)
        return self.head(self.norm(q))               # (B,14,2) 归一化坐标


class SPAN(nn.Module):
    def __init__(self, dim=96, depth=2, nbud=0, mask_keys=False):
        super().__init__()
        self.mask_keys = mask_keys
        self.enc = RegionEncoder(dim)
        self.unread = nn.Parameter(torch.zeros(dim))
        self.dec = Decoder(dim, depth)
        self.nbud = nbud
        if nbud:
            self.film = nn.Sequential(nn.Linear(2, dim), nn.SiLU(), nn.Linear(dim, 2 * dim))

    def forward(self, x, mreg, bud=None):
        tok = self.enc(x, mreg)                      # (B,72,dim)
        # 未读区域替换为 unread 嵌入（按区域份额插值，部分覆盖时保留信息）
        w = mreg[:, :, 0:1]
        tok = tok * w + self.unread[None, None] * (1 - w)
        if self.nbud and bud is not None:
            g, b = self.film(bud).chunk(2, -1)
            tok = tok * (1 + g[:, None]) + b[:, None]
        key_mask = (w[..., 0] <= 0.0)                # (B,72) True=该区域完全未读
        all_masked = key_mask.all(1, keepdim=True)
        key_mask = key_mask & ~all_masked            # 全未读时不做 mask（避免 NaN）
        return self.dec(tok, key_mask if self.mask_keys else None)


def region_mask(mask_full, device=None):
    """(B,192,84) 二值掩码 -> (B,72,1) 每区域被读份额。"""
    import torch
    if not torch.is_tensor(mask_full):
        mask_full = torch.as_tensor(mask_full, dtype=torch.float32)
    m = mask_full.float()[:, None]
    out = F.adaptive_avg_pool2d(m, (NTR, NTC)).flatten(2).transpose(1, 2)
    return out if device is None else out.to(device)


def train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cpu" if os.environ.get("R60_DEV") == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu")
    ds, tr, te, x0 = K.prep_fold(a.fold)
    xn, J, V = ds.xn, ds.J, ds.V
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    Lp, sp, cv = K.bone_prior(J, V, tr)
    use_bones = [i for i in range(len(K.BONES)) if cv[i] <= a.cv_max]
    Jn = torch.as_tensor(J / DIAG, device=dev, dtype=torch.float32)

    model = SPAN(a.dim, a.depth, a.nbud, bool(a.mask_keys)).to(dev)
    print("[%s] params %.2fM dim %d depth %d nbud %d bones %d"
          % (a.tag, K.nparams(model) / 1e6, a.dim, a.depth, a.nbud, len(use_bones)),
          flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    nstep = max(1, len(tr) // a.bs) * a.epochs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=nstep,
                                              pct_start=0.15)
    ks = [L.kof(b) for b in L.BUDGETS[:-1]] + [SP.NRG]
    rng = np.random.RandomState(a.seed + 11)
    t0 = time.time()
    for ep in range(a.epochs):
        perm = rng.permutation(tr)
        agg = {"task": 0.0, "bone": 0.0, "n": 0}
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            b = perm[i:i + a.bs]
            if rng.rand() < a.pfull:
                keep = None
            else:
                k = ks[rng.randint(len(ks) - 1)]
                keep = SP.mask_from_regions(SP.sel_random(k, len(b), rng))
            inp = K.make_input(xn[b], keep, x0)
            mreg = region_mask(inp[:, 1], _dev())
            xb = torch.from_numpy(inp[:, :1]).to(dev, non_blocking=True)
            yb = Jn[b]
            vb = torch.as_tensor(V[b], device=dev) > 0
            bud = None
            if a.nbud:
                kk = SP.NRG if keep is None else int(round(keep[0].mean() * SP.NRG))
                bud = torch.as_tensor(K.budget_vec(kk), device=dev)[None].expand(len(b), -1)
            with (torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else __import__("contextlib").nullcontext()):
                pred = model(xb, mreg, bud)
            pf = pred.float()
            l_task = K.task_loss(pf, yb, vb.float())
            loss = a.lam_task * l_task
            l_bone = torch.zeros((), device=dev)
            if a.lam_bone > 0:
                l_bone = K.bone_loss(pf, Lp / DIAG, sp / DIAG, vis=vb,
                                     bones=use_bones).clamp(max=a.bone_clamp)
                loss = loss + a.lam_bone * l_bone
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sch.step()
            agg["task"] += float(l_task); agg["bone"] += float(l_bone); agg["n"] += 1
        if ep % 4 == 0 or ep == a.epochs - 1:
            n = max(1, agg["n"])
            print("  ep %2d task %.6f bone %.4f  %.0fs"
                  % (ep, agg["task"] / n, agg["bone"] / n, time.time() - t0), flush=True)
        torch.save({"model": model.state_dict(), "ep": ep},
                   os.path.join(a.out, "ck.pt.tmp"))
        os.replace(os.path.join(a.out, "ck.pt.tmp"), os.path.join(a.out, "ck.pt"))

    model.eval()

    def pred_fn(inp_np):
        out = []
        with torch.no_grad():
            for i in range(0, len(inp_np), 256):
                sl = slice(i, i + 256)
                mreg = region_mask(inp_np[sl, 1], _dev())
                xb = torch.from_numpy(inp_np[sl, :1]).to(dev)
                bud = None
                if a.nbud:
                    kk = int(round(inp_np[sl, 1].mean() * SP.NRG))
                    bud = torch.as_tensor(K.budget_vec(kk), device=_dev())[None].expand(
                        len(inp_np[sl]), -1)
                with (torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else __import__("contextlib").nullcontext()):
                    p = model(xb, mreg, bud)
                out.append(p.float().cpu().numpy() * DIAG)
        return np.concatenate(out)

    res = {"tag": a.tag, "fold": a.fold, "algo": "SPAN", "seed": a.seed,
           "params": K.nparams(model), "cfg": vars(a).copy(),
           "bones_used": [K.BONE_NAMES[i] for i in use_bones],
           "train_sec": round(time.time() - t0, 1), "budget": {}}
    for b in L.BUDGETS:
        k = L.kof(b)
        if b >= 1.0:
            e, n = K.eval_coords(pred_fn, a.fold, SP.NRG, "full")
            res["budget"]["1.00"] = {"normerr": round(e, 5), "n": n}
            print("  b=1.00 normerr %.5f" % e, flush=True)
            continue
        for pol in ("center", "oracle"):
            e, n = K.eval_coords(pred_fn, a.fold, k, pol)
            res["budget"]["%.2f|%s" % (b, pol)] = {"normerr": round(e, 5), "n": n}
        print("  b=%.2f center %.5f oracle %.5f"
              % (b, res["budget"]["%.2f|center" % b]["normerr"],
                 res["budget"]["%.2f|oracle" % b]["normerr"]), flush=True)
    K.atomic_json(res, os.path.join(a.out, "result.json"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--nbud", type=int, default=0, help=">0 启用预算 FiLM")
    ap.add_argument("--mask_keys", type=int, default=0, help="1=把未读 token 从注意力中屏蔽")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pfull", type=float, default=0.4)
    ap.add_argument("--lam_task", type=float, default=1.0)
    ap.add_argument("--lam_bone", type=float, default=0.02)
    ap.add_argument("--cv_max", type=float, default=0.22)
    ap.add_argument("--bone_clamp", type=float, default=6.0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--wait", type=int, default=3600)
    a = ap.parse_args()
    a.tag = a.tag or ("span_d%d_l%d_b%d_f%d_s%d"
                      % (a.dim, a.depth, a.nbud, a.fold, a.seed))
    a.out = K.run_dir(a.tag)
    if os.environ.get("R60_DEV") != "cpu" and torch.cuda.is_available() and not K.wait_gpu(4000, a.wait):
        print("[skip] gpu not available", flush=True)
        return
    with K.TaskLock(a.tag):
        train(a)


if __name__ == "__main__":
    main()

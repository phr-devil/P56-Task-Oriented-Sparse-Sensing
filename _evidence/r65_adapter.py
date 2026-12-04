# -*- coding: utf-8 -*-
"""R65-B · 参数隔离：冻结 JAPI-V3-I 主干，仅训练一个极低容量残差适配器。

动机（R64 的结构性否定）：
  覆盖率门控方向场在 k=72 上"门控恒为 0"，却造成最大损害（+9.16%）。这证明辅助监督的
  收益与损害**在同一组共享参数上不可分离**——被方向损失塑形的 θ 会被所有预算使用。
  唯一出路是让低预算拥有**自己的参数**：主干完全冻结，只给低预算加一个小残差适配器。

设计约束（可被逐条检验）：
  1. 主干参数、GroupNorm running stats、eval/train 状态全部冻结，不产生梯度、不更新。
  2. 适配器末层零初始化 ⇒ 训练起点与主干预测**逐位相同**（epoch 0 即基线）。
  3. k > --adk 时硬旁路（不做任何浮点加法）⇒ 高预算预测与主干**逐位相同**，可断言 max|Δ|=0。
  4. 等容量对照：plain / dir 两个变体使用**同一个适配器类、同一参数形状**，只有损失不同
     ⇒ 任何差异只能归因于监督，不能归因于容量。
  5. 与"原 JAPI"的比较是**零主干变异**的配对比较（主干就是同一个 checkpoint），
     因此不需要同批次交错，也不受 R64 讨论的跨批次问题影响。

适配器输入（逐关节，17 维，全部来自冻结前向的可见量）：
  [ pred_j(2), pred_j-prior_j(2), pred_p-pred_j(2), cov_j(1), log2 k(1), sigma_j(1), jemb(8) ]
输出：Δ ∈ R^2（归一化单位），零初始化。

产物：r62_out/JAPI3_{tag}.json、pred_{tag}.npz（含 bpk*/pk* 两套，用于旁路断言）。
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
import r55_sparse as SP           # noqa: E402
import r56_lib as L               # noqa: E402
import r63_japi3 as J3            # noqa: E402
from r55_data import NJ, joint_err  # noqa: E402

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out")
JN = J3.JN
PARENT = J3.PARENT
DIRJ = J3.DIRJ
DIAG = J3.DIAG
KS = J3.KS
# 区域中心，坐标序与 ds.J 一致：(短轴=row, 长轴=col)
CEN = torch.tensor([[(SP.RB[r // SP.NC] + SP.RB[r // SP.NC + 1]) / 2.0,
                     (SP.CB[r % SP.NC] + SP.CB[r % SP.NC + 1]) / 2.0]
                    for r in range(SP.NRG)], dtype=torch.float32)
SIG = 0.19          # 归一化单位下的"近邻"尺度（约 2 个区域间距 / DIAG）


class ResAdapter(nn.Module):
    """逐关节共享 MLP + 关节嵌入。末层零初始化 ⇒ 恒等起点。"""

    def __init__(self, d_in=11, hid=32, jemb=8, clamp=0.10):
        super().__init__()
        self.jemb = nn.Parameter(torch.zeros(NJ, jemb))
        nn.init.normal_(self.jemb, std=0.02)
        self.f = nn.Sequential(
            nn.Linear(d_in + jemb, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, 2))
        nn.init.zeros_(self.f[-1].weight)
        nn.init.zeros_(self.f[-1].bias)
        self.clamp = clamp

    def forward(self, pred, prior, cov, ls, klog, rr):
        B, _ = pred.shape[0], pred.shape[1]
        par = torch.zeros_like(pred)
        for j in range(NJ):
            p = PARENT[j]
            if p >= 0:
                par[:, j] = pred[:, p] - pred[:, j]
        # 观测几何：pred*DIAG 与区域中心同处像素坐标系（与 ds.J 一致，序为 row,col）
        dd = torch.cdist((pred * DIAG).reshape(-1, 2), CEN.to(pred.device)).reshape(B, NJ, SP.NRG)
        dd = dd / DIAG                                        # (B,NJ,72) 归一化距离
        rrb = rr[:, None, :]                                  # (B,1,72)
        near = (rrb * torch.exp(-dd ** 2 / (2.0 * SIG ** 2))).sum(-1)              # (B,NJ)
        far = torch.where(rrb > 0, dd, torch.full_like(dd, 9.0)).min(-1).values     # (B,NJ)
        feats = torch.stack([
            pred[..., 0], pred[..., 1],
            pred[..., 0] - prior[None, :, 0], pred[..., 1] - prior[None, :, 1],
            par[..., 0], par[..., 1],
            cov, klog.view(B, 1).expand(B, NJ), ls.mean(-1) if ls.dim() == 3 else ls,
            near, far,
        ], -1)                                              # (B,NJ,11)
        feats = torch.cat([feats, self.jemb[None].expand(B, -1, -1)], -1)
        d = self.f(feats)
        return d.clamp(-self.clamp, self.clamp)


def dir_loss(pred, gt, vis, w=None):
    """R63 同款骨段方向损失，但作用在**修正后**的关节上（不加任何参数）。"""
    tot, cnt = 0.0, 0.0
    for j in DIRJ:
        p = PARENT[j]
        bp = pred[:, j] - pred[:, p]
        bv = gt[:, j] - gt[:, p]
        m = vis[:, j] * vis[:, p]
        if w is not None:
            m = m * w[:, j]
        bu = bv / (bv.norm(dim=-1, keepdim=True) + 1e-6)
        cos = (bp * bu).sum(-1) / (bp.norm(dim=-1) + 1e-6)
        tot = tot + ((1.0 - cos) * m).sum()
        cnt = cnt + m.sum()
    return tot / (cnt + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--hid", type=int, default=32)
    ap.add_argument("--jemb", type=int, default=8)
    ap.add_argument("--adk", type=int, default=4, help="适配器生效的最大 k；k>adk 硬旁路")
    ap.add_argument("--nllw", type=float, default=0.2)
    ap.add_argument("--eucw", type=float, default=0.5,
                    help="欧氏项权重：直接优化被评测的指标（逐关节平均欧氏距离）")
    ap.add_argument("--dirw", type=float, default=0.0, help=">0 时为方向监督变体（容量完全相同）")
    ap.add_argument("--base", default="rep_m", help="冻结主干 tag 前缀：r62_out/JAPI3_{base}_f{fold}.pt")
    ap.add_argument("--steps-per-epoch", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.RandomState(a.seed)
    tag = a.tag or "ad%dd_f%d_s%d" % (a.adk, a.fold, a.seed)

    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    prior_np = J3.build_prior(ds, tr)
    dev = torch.device("cpu")
    prior = torch.from_numpy(prior_np).to(dev)

    # ---------- 冻结主干 ----------
    net = J3.JAPI(w=32, ablate="ionly", rgrid=3, dfreeze=False)
    net.refine = False
    ck = os.path.join(DEST, "JAPI3_%s_f%d.pt" % (a.base, a.fold))
    sd = torch.load(ck, map_location="cpu")
    miss = net.load_state_dict(sd, strict=False)
    net = net.to(dev)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    n_frozen = sum(p.numel() for p in net.parameters())
    stat_before = {k: v.clone() for k, v in net.state_dict().items() if v.dtype.is_floating_point}

    # ---------- 适配器 ----------
    ad = ResAdapter(hid=a.hid, jemb=a.jemb).to(dev)
    n_ad = sum(p.numel() for p in ad.parameters())
    opt = torch.optim.AdamW(ad.parameters(), lr=a.lr, weight_decay=1e-4)
    spe = a.steps_per_epoch or max(1, len(tr) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr * 3,
                                                total_steps=a.epochs * spe, pct_start=0.25)
    print("[%s] frozen %.2fM  adapter %.1fk (%.2f%% of backbone)  train %d test %d spe %d"
          % (tag, n_frozen / 1e6, n_ad / 1e3, 100.0 * n_ad / n_frozen, len(tr), len(te), spe),
          flush=True)
    if getattr(miss, "missing_keys", None):
        print("  [warn] missing:", miss.missing_keys[:6], flush=True)

    LOWK = [k for k in KS if k <= a.adk]
    t0 = time.time()
    for ep in range(a.epochs):
        ad.train()
        run = 0.0
        perm = rng.permutation(len(tr))
        for s in range(spe):
            idx = tr[perm[s * a.bs:(s + 1) * a.bs]]
            if len(idx) < 8:
                continue
            bud = float(LOWK[rng.randint(len(LOWK))]) / 72.0
            pol = "center" if rng.rand() < 0.7 else "random"
            x, rr, gt, vis = J3.make_batch(ds, idx, bud, pol, rng, meanE)
            kk = max(1, int(round(bud * SP.NRG)))
            klog = torch.full((len(idx),), float(np.log2(kk)))
            with torch.no_grad():
                p0, ls, _, _ = net(x, torch.full((len(idx),), bud), rr, prior)
                cov = net._cov.detach()
            delta = ad(p0, prior, cov, ls.detach(), klog, rr)
            pred = p0 + delta
            nll, l1 = J3.gauss_nll(pred, ls, gt, vis)
            euc = (((pred - gt) ** 2).sum(-1).sqrt() * vis).sum() / (vis.sum() + 1e-6)
            loss = l1 + a.nllw * nll + a.eucw * euc
            if a.dirw > 0:
                loss = loss + a.dirw * dir_loss(pred, gt, vis)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(ad.parameters(), 5.0)
            opt.step()
            sched.step()
            run += float(loss.detach())
        print("  ep %2d loss %.4f  %.0fs" % (ep, run / spe, time.time() - t0), flush=True)

    # ---------- 旁路与冻结校验 ----------
    stat_after = net.state_dict()
    drift = max(float((stat_after[k].float() - stat_before[k].float()).abs().max())
                for k in stat_before if k in stat_after)
    print("  [audit] backbone max|Δparam|=%.3e" % drift, flush=True)

    ad.eval()
    net.eval()
    res = {"tag": tag, "kind": "adapter", "fold": a.fold, "seed": a.seed, "adk": a.adk,
           "dirw": a.dirw, "eucw": a.eucw, "base": a.base, "epochs": a.epochs, "sec_train": time.time() - t0,
           "n_frozen": int(n_frozen), "n_adapter": int(n_ad), "hid": a.hid, "jemb": a.jemb,
           "backbone_drift": drift, "env": {"intra": torch.get_num_threads()},
           "budgets": {}}
    preds, bpreds = {}, {}
    bs = 256
    for bud in J3.BUDGETS:
        kk = max(1, int(round(bud * SP.NRG)))
        ap_, bp_ = [], []
        with torch.no_grad():
            for i in range(0, len(te), bs):
                idx = te[i:i + bs]
                x, rr, gt, vis = J3.make_batch(ds, idx, bud, "center", rng, meanE)
                p0, ls, _, _ = net(x, torch.full((len(idx),), bud), rr, prior)
                if kk <= a.adk:
                    cov = net._cov.detach()
                    klog = torch.full((len(idx),), float(np.log2(kk)))
                    out = p0 + ad(p0, prior, cov, ls.detach(), klog, rr)
                else:
                    out = p0                      # 硬旁路：不做任何加法
                ap_.append(out.cpu().numpy())
                bp_.append(p0.cpu().numpy())
        P_ = np.concatenate(ap_).astype(np.float32) * DIAG
        B_ = np.concatenate(bp_).astype(np.float32) * DIAG
        gt = ds.J[te]
        vis = ds.V[te]
        e = float(np.mean(np.nanmean(joint_err(P_, gt, vis), axis=1)))
        eb = float(np.mean(np.nanmean(joint_err(B_, gt, vis), axis=1)))
        per_j = np.nanmean(joint_err(P_, gt, vis), axis=0)
        bypass = float(np.abs(P_ - B_).max())
        res["budgets"]["k%d" % kk] = {
            "err": e, "err_base": eb, "rel_pct": (e / eb - 1.0) * 100.0,
            "bypass_max_abs": bypass, "active": kk <= a.adk,
            "per_joint": {JN[j]: float(per_j[j]) for j in range(NJ)},
            "per_joint_base": {JN[j]: float(np.nanmean(joint_err(B_, gt, vis), axis=0)[j])
                               for j in range(NJ)}}
        preds["k%d" % kk] = P_
        bpreds["k%d" % kk] = B_
        print("  [%s] k=%-3d adapter %.5f  base %.5f  %+.2f%%  bypass|Δ|=%.1e"
              % (tag, kk, e, eb, (e / eb - 1.0) * 100.0, bypass), flush=True)

    torch.save(ad.state_dict(), os.path.join(DEST, "ADAPT_%s.pt" % tag))
    with open(os.path.join(DEST, "JAPI3_%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join(DEST, "pred_%s.npz" % tag), te=te, prior=prior_np,
                        **{("p" + k): v for k, v in preds.items()},
                        **{("bp" + k): v for k, v in bpreds.items()})
    print("saved JAPI3_%s.json" % tag, flush=True)


if __name__ == "__main__":
    main()

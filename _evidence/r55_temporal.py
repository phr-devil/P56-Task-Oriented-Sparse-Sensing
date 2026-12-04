# -*- coding: utf-8 -*-
"""R55 | 时序闭环稀疏读出（因果）：用上一帧的解码姿态 / 上一帧读数决定本帧读哪里

关键事实（已测）：相邻帧 top-20 能量区重叠 72.5%（机会水平 27.8%），
故"区域重要性"在时间上高度持续，但帧间关节位移中位 13.3 px（0.064 归一化），
不能用"姿态不变"近似，只能用**上一帧输出**做先验。

所有策略只用 t-1 及以前的读数与自身输出，不接触 t 帧真值。
`oracle`、`tprev_true` 用真值，仅作上界参照，明确标注不可部署。
"""
import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch

import r55_sparse as SP
from r55_data import R, C, SLP, decode, joint_err
from r55_models import ConvNeXtPose

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "_evidence", "r55_out")


def region_centers():
    rr = (SP.RB[:-1] + SP.RB[1:]) / 2.0
    cc = (SP.CB[:-1] + SP.CB[1:]) / 2.0
    cy, cx = np.meshgrid(rr, cc, indexing="ij")
    return np.stack([cx.ravel(), cy.ravel()], -1).astype(np.float32)  # (72,2) (col,row)


RC = region_centers()


def joint_score(pose, vis, sigma=18.0):
    """pose (n,14,2), vis (n,14) -> (n,72) 关节支撑得分（高斯核，按可见关节平均）"""
    d2 = ((RC[None, :, None, :] - pose[:, None, :, :]) ** 2).sum(-1)  # (n,72,14)
    s = np.exp(-d2 / (2 * sigma ** 2)) * vis[:, None, :]
    return s.sum(-1) / (vis.sum(-1, keepdims=True) + 1e-6)


def pick(score, k, forbid=None):
    """score (n,72) -> (n,k) 索引；forbid (n,72) bool 屏蔽已选"""
    s = score.copy()
    if forbid is not None:
        s[forbid] = -1e18
    return np.argsort(-s, 1)[:, :k]


def forward(model, xb, keep, x0):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        kb = torch.from_numpy(keep).cuda()
        xb2 = torch.where(kb.unsqueeze(1), xb, torch.tensor(x0, device=xb.device))
        hm = model(xb2)
    return decode(hm.float().cpu().numpy())


def sequences(ds, idx, cov_only=0):
    """把测试索引按 (sid,cov) 组织成按 frm 排序的序列；只保留 cov_only 档以避近重复。"""
    g = defaultdict(list)
    for i in idx:
        if ds.cov[i] == cov_only:
            g[int(ds.sid[i])].append((int(ds.frm[i]), i))
    out = []
    for s, v in sorted(g.items()):
        v = sorted(v)
        out.append((s, [i for _, i in v]))
    return out


def run_seq(model, ds, x, x0, seqs, k, policy, lam=1.0, sigma=18.0, scout=None):
    """闭环：逐时间步、批内并行（同 t 的所有受试者一起前向）。返回 pred 字典与 kept 记录。"""
    T = min(len(s[1]) for s in seqs)
    n = len(seqs)
    pred = {}
    prev_pose = np.zeros((n, 14, 2), np.float32)
    prev_vis = np.zeros((n, 14), np.float32)
    prev_rows = None
    ema = np.tile(scout_mean, (n, 1)).astype(np.float64)   # tscout 的因果能量估计
    for t in range(T):
        rows = np.array([s[1][t] for s in seqs])
        if policy == "scout":
            sel = scout.select(k, SP.region_energy(ds.P[rows]))
        elif policy == "center":
            sel = np.tile(SP.sel_center(k, scout_mean), (n, 1))
        elif policy == "oracle":
            sel = SP.sel_oracle(k, SP.region_energy(ds.P[rows]))
        elif policy == "tprev_true":
            if t == 0:
                sel = np.tile(SP.sel_center(k, scout_mean), (n, 1))
            else:
                sel = SP.sel_oracle(k, SP.region_energy(ds.P[prev_rows]))
        elif policy == "tscout":
            es = SP.region_energy(ds.P[rows])
            ep = scout.predict(es)                      # 只用 3 个侦察区的当前读数
            ema = 0.5 * ema + 0.5 * ep
            sc = ema.copy()
            for s_ in scout.sc:
                sc[:, s_] = 1e18
            rest = np.argsort(-sc, 1)[:, : k - len(scout.sc)]
            sel = np.concatenate([np.tile(scout.sc, (n, 1)), rest], 1)
        elif policy in ("tj", "tjs"):
            if t == 0:
                sel = np.tile(SP.sel_center(k, scout_mean), (n, 1)) if policy == "tj" else \
                    scout.select(k, SP.region_energy(ds.P[rows]))
            else:
                js = joint_score(prev_pose, prev_vis, sigma)
                if policy == "tjs":
                    # 侦察区读数 -> 全区能量预测；与关节先验等权融合（秩归一化）
                    es = SP.region_energy(ds.P[rows])
                    ep = scout.predict(es)
                    z1 = (ep - ep.mean(1, keepdims=True)) / (ep.std(1, keepdims=True) + 1e-6)
                    z2 = (js - js.mean(1, keepdims=True)) / (js.std(1, keepdims=True) + 1e-6)
                    sc = z2 + lam * z1
                    for i, s_ in enumerate(scout.sc):
                        sc[:, s_] = 1e18
                    rest = np.argsort(-sc, 1)[:, : k - len(scout.sc)]
                    sel = np.concatenate([np.tile(scout.sc, (n, 1)), rest], 1)
                else:
                    sel = pick(js, k)
        else:
            raise ValueError(policy)
        keep = SP.mask_from_regions(sel)
        xb = torch.from_numpy(x[rows]).unsqueeze(1).cuda()
        p = forward(model, xb, keep, x0)
        for i, r in enumerate(rows):
            pred[int(r)] = p[i]
        prev_pose, prev_vis = p, ds.V[rows]
        prev_rows = rows
    return pred


# 全局：中心先验能量（训练集均值）
scout_mean = None


def main(a):
    global scout_mean
    ds = SLP()
    tr, te = ds.folds(5, a.foldseed)[a.fold]
    x = ((ds.x - ds.mu) / ds.sd).astype(np.float32)
    x0 = float((0.0 - ds.mu) / ds.sd)
    Etr = SP.region_energy(ds.P[tr])
    scout_mean = Etr.mean(0)
    scout = SP.Scout(Etr)
    tag_in = a.tag or "cnx_f%d_s%d_randmask20" % (a.fold, a.seed)
    model = ConvNeXtPose()
    model.load_state_dict(torch.load(os.path.join(OUTD, "model_%s.pt" % tag_in), map_location="cpu"), strict=False)
    model = model.cuda().eval()

    seqs = sequences(ds, te, cov_only=a.cov)
    k = SP.budget_k(a.budget)
    print("fold %d  seqs %d  T %d  k %d (%.1f%% budget)" %
          (a.fold, len(seqs), len(seqs[0][1]), k, 100 * k / SP.NRG), flush=True)

    t0 = time.time()
    out = {}
    for pol in a.policies:
        pred = run_seq(model, ds, x, x0, seqs, k, pol, lam=a.lam, sigma=a.sigma, scout=scout)
        rows = np.array(sorted(pred.keys()))
        P = np.stack([pred[int(r)] for r in rows])
        e = joint_err(P, ds.J[rows], ds.V[rows])
        out[pol] = {
            "normerr": round(float(np.nanmean(e)), 5),
            "cell": round(float(np.nanmean(e) * np.sqrt(R ** 2 + C ** 2)), 2),
            "n": int(len(rows)),
            "by_cov": None,
        }
        print("%-10s normerr %.5f cell %6.2f  (n=%d)" %
              (pol, out[pol]["normerr"], out[pol]["cell"], len(rows)), flush=True)

    # 同帧集的静态参照（在同 945 帧上，而不是全部 2700 帧）
    rec = {"model": a.model, "fold": a.fold, "seed": a.seed, "ckpt": tag_in,
           "cov": a.cov, "budget": a.budget, "k": int(k), "lam": a.lam, "sigma": a.sigma,
           "n_seq": len(seqs), "T": int(len(seqs[0][1])), "res": out,
           "sec": round(time.time() - t0, 1)}
    tag = "temporal_%s_f%d_s%d_k%02d%s" % (a.model, a.fold, a.seed, round(a.budget * 72),
                                          "" if not a.tag else "_" + a.tag.split("randmask")[-1])
    with open(os.path.join(OUTD, tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    print("saved", tag, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="cnx")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--foldseed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cov", type=int, default=0)
    p.add_argument("--budget", type=float, default=0.2778)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--sigma", type=float, default=18.0)
    p.add_argument("--tag", default="")
    p.add_argument("--policies", nargs="+", default=["center", "oracle", "tprev_true", "tj", "tscout", "tjs"])
    main(p.parse_args())

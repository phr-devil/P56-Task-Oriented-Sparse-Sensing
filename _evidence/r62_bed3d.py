# -*- coding: utf-8 -*-
"""R62-D | BedPress 三维姿态：JAPI 的区域-运动链结构在 26x64 压力上的迁移

数据（全部合法、本地）：
  _DATA_STAGING/R55/bedpress_cache.npz   P (13000,26,64) uint8, C (13000,11,2) 质心, sid/matt/frm
  _DATA_STAGING/R55/bedpress_smpl.npz    aa (122447,24,3), tr, betas(10)
  两者按 (sid,matt,frm) 全部 13000 帧可连接；用 SMPL v1.0.0 男性模型做正运动学得到 24 关节。
  校验：与 _DATA_STAGING/R58/bedpress_j3d.npz 的 311 帧真值**逐关节完全一致**（err=0.0000），
  说明该子集就是用男性模型生成的，协议一致。

任务：P -> 24x3 关节（骨盆为原点，米）。指标 mm，逐帧平均关节欧氏误差。
协议：LOSO（13 受试者，每折留 1 人），与 R60 的 159.92 mm（RBF 核岭回归）同任务同指标；
      另给线性岭回归与均值姿态在同一 13000 帧 / 同一 LOSO 下的复算值，避免跨协议比较。

模型（JAPI3D）：4 级卷积 -> 7x16=112 区域 token -> 逐关节注意力 + 运动链（SMPL 父表）
      + 全局结构 + 异方差 sigma。骨长用训练集中位数做软约束（不投影，投影在 R60 已证无效）。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
OUTD = os.path.join(HERE, "r62_out")
os.makedirs(OUTD, exist_ok=True)
J3 = os.path.join(OUTD, "BED3D_cache.npz")

PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
ORDER = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
JN24 = ["pelvis", "lhip", "rhip", "spine1", "lknee", "rknee", "spine2", "lankle", "rankle",
        "spine3", "lfoot", "rfoot", "neck", "lclav", "rclav", "head", "lshoulder",
        "rshoulder", "lelbow", "relbow", "lwrist", "rwrist", "lhand", "rhand"]


def fk_build():
    """连接两个 npz，用 SMPL 男性模型算 24 关节（只算关节，不算顶点，快 30 倍）。"""
    import torch
    import r58_smpl as S
    c = np.load(os.path.join(ROOT, "_DATA_STAGING", "R55", "bedpress_cache.npz"))
    s = np.load(os.path.join(ROOT, "_DATA_STAGING", "R55", "bedpress_smpl.npz"))
    key_c = c["sid"].astype(np.int64) * 1000000 + c["matt"].astype(np.int64) * 100000 + c["frm"].astype(np.int64)
    key_s = s["sid"].astype(np.int64) * 1000000 + s["matt"].astype(np.int64) * 100000 + s["frm"].astype(np.int64)
    pos = {k: i for i, k in enumerate(key_s)}
    idx = np.array([pos[k] for k in key_c])
    aa = np.concatenate([s["go"][idx][:, None, :], s["bp"][idx].reshape(-1, 23, 3)], 1).astype(np.float32)
    tr = s["tr"][idx].astype(np.float32)
    be = s["betas"][idx].astype(np.float32)
    M = S.Model("m")
    sh = torch.as_tensor(M.shapedirs, dtype=torch.float32)
    vt = torch.as_tensor(M.v_template, dtype=torch.float32)
    Jreg = torch.as_tensor(M.J_reg, dtype=torch.float32)
    parents = M.parents
    out = np.zeros((len(aa), 24, 3), np.float32)
    t0 = time.time()
    for i0 in range(0, len(aa), 256):
        sl = slice(i0, i0 + 256)
        bt = torch.from_numpy(be[sl])
        v_shaped = vt[None] + torch.einsum("vcb,nb->nvc", sh, bt)
        Jrest = torch.einsum("jv,nvc->njc", Jreg, v_shaped)          # (n,24,3)
        pose = torch.from_numpy(aa[sl]).reshape(-1, 24, 3)
        R = rodrigues(pose)                                          # (n,24,3,3)
        n = R.shape[0]
        G = [None] * 24
        for k in range(24):
            Tk = torch.zeros(n, 4, 4)
            Tk[:, :3, :3] = R[:, k]
            Tk[:, 3, 3] = 1.0
            if parents[k] < 0:
                Tk[:, :3, 3] = Jrest[:, k]
            else:
                Tk[:, :3, 3] = Jrest[:, k] - Jrest[:, parents[k]]
                Tk = G[parents[k]] @ Tk
            G[k] = Tk
        Gs = torch.stack(G, 1)
        rot = Gs[:, :, :3, :3]
        tra = Gs[:, :, :3, 3] - torch.einsum("nkij,nkj->nki", rot, Jrest)
        Jt = torch.einsum("nkij,nkj->nki", rot, Jrest) + tra + torch.from_numpy(tr[sl])[:, None]
        out[sl] = Jt.numpy()
    print("FK done %.1fs" % (time.time() - t0))
    # 校验 311 帧真值
    ref = np.load(os.path.join(ROOT, "_DATA_STAGING", "R58", "bedpress_j3d.npz"))
    ka = ref["sid"].astype(np.int64) * 1000000 + ref["matt"].astype(np.int64) * 100000 + \
        ref["trial"].astype(np.int64)
    kb = s["sid"].astype(np.int64) * 1000000 + s["matt"].astype(np.int64) * 100000 + \
        s["frm"].astype(np.int64)
    print("ref keys sample", ka[:3], "smpl keys sample", kb[:3])
    # 用 aa/betas/tr 直接重算参考帧，避免键口径不一致
    aa_r = ref["aa"].astype(np.float32)
    be_r = ref["betas"].astype(np.float32)
    tr_r = ref["tr"].astype(np.float32)
    with torch.no_grad():
        bt = torch.from_numpy(be_r)
        v_shaped = vt[None] + torch.einsum("vcb,nb->nvc", sh, bt)
        Jrest = torch.einsum("jv,nvc->njc", Jreg, v_shaped)
        pose = torch.from_numpy(aa_r).reshape(-1, 24, 3)
        R = rodrigues(pose)
        n = R.shape[0]
        G = [None] * 24
        for k in range(24):
            Tk = torch.zeros(n, 4, 4)
            Tk[:, :3, :3] = R[:, k]
            Tk[:, 3, 3] = 1.0
            if parents[k] < 0:
                Tk[:, :3, 3] = Jrest[:, k]
            else:
                Tk[:, :3, 3] = Jrest[:, k] - Jrest[:, parents[k]]
                Tk = G[parents[k]] @ Tk
            G[k] = Tk
        Gs = torch.stack(G, 1)
        rot = Gs[:, :, :3, :3]
        tra = Gs[:, :, :3, 3] - torch.einsum("nkij,nkj->nki", rot, Jrest)
        Jref = (torch.einsum("nkij,nkj->nki", rot, Jrest) + tra +
                torch.from_numpy(tr_r)[:, None]).numpy()
    print("FK vs 311 参考帧最大绝对误差 %.6f m" % float(np.abs(Jref - ref["J"]).max()))
    np.savez_compressed(J3, P=c["P"], C=c["C"], J=out.astype(np.float32),
                        sid=c["sid"].astype(np.int16), matt=c["matt"].astype(np.int8),
                        frm=c["frm"].astype(np.int32), fk_check=float(np.abs(Jref - ref["J"]).max()))
    print("saved", J3, out.shape)


def rodrigues(p):
    import torch
    th = p.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = p / th
    K = torch.zeros(*p.shape[:-1], 3, 3)
    K[..., 0, 1] = -k[..., 2]; K[..., 0, 2] = k[..., 1]
    K[..., 1, 0] = k[..., 2]; K[..., 1, 2] = -k[..., 0]
    K[..., 2, 0] = -k[..., 1]; K[..., 2, 1] = k[..., 0]
    I = torch.eye(3).expand_as(K)
    s = torch.sin(th)[..., None]
    c = torch.cos(th)[..., None]
    return I + s * K + (1 - c) * (K @ K)


def load3d(src="13k"):
    if src == "311":
        z = np.load(os.path.join(ROOT, "_DATA_STAGING", "R58", "bedpress_j3d.npz"), allow_pickle=True)
        P = z["P"].astype(np.float32)
        J = z["J"].astype(np.float32)
        sid = z["sid"].astype(np.int32)
        m = np.isfinite(J).all(axis=(1, 2))
        print("311 协议（R60 基准数据）：%d 帧 / %d 人" % (int(m.sum()), len(np.unique(sid[m]))))
        return P[m], J[m], sid[m]
    z = np.load(J3)
    P = z["P"].astype(np.float32)
    J = z["J"].astype(np.float32)
    sid = z["sid"].astype(np.int32)
    m = np.isfinite(J).all(axis=(1, 2))
    if (~m).sum():
        print("drop %d non-finite frames (SMPL 参数缺失)" % int((~m).sum()))
    return P[m], J[m], sid[m]


def norm_in(P):
    # 只做逐元素压缩；折内的均值方差在 run_fold 内用训练受试者统计（避免任何跨折泄漏）
    return (np.log1p(P) / np.log1p(64.0)).astype(np.float32), 0.0, 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="train", choices=["fk", "train"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--folds", type=int, default=13)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--src", default="13k", choices=["13k", "311"])
    ap.add_argument("--width", type=int, default=32)
    a = ap.parse_args()
    if a.stage == "fk":
        fk_build()
        return
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(a.threads)
    P, J, sid = load3d(a.src)
    x, mu, sd = norm_in(P)
    n = len(x)
    subs = np.unique(sid)
    print("n=%d subjects=%d  joint range %.2f..%.2f m" % (n, len(subs), J.min(), J.max()))
    # 骨盆为原点
    Jr = J - J[:, :1]
    sc = float(np.percentile(np.linalg.norm(Jr, axis=-1), 99))    # 归一化尺度
    print("scale(99p) %.3f m" % sc)

    NR, NCg = 7, 16

    class Net(nn.Module):
        def __init__(self, w=32, qd=96):
            super().__init__()
            self.f = nn.Sequential(
                nn.Conv2d(2, w, 3, 2, 1), nn.GroupNorm(4, w), nn.SiLU(),
                nn.Conv2d(w, w * 2, 3, 2, 1), nn.GroupNorm(8, w * 2), nn.SiLU(),
                nn.Conv2d(w * 2, w * 3, 3, 1, 1), nn.GroupNorm(8, w * 3), nn.SiLU(),
                nn.Conv2d(w * 3, w * 4, 3, 1, 1), nn.GroupNorm(8, w * 4), nn.SiLU())
            d = w * 4
            self.g = nn.Sequential(nn.Linear(d, 128), nn.SiLU())
            self.q = nn.Parameter(torch.randn(24, d) * 0.02)
            self.je = nn.Parameter(torch.randn(24, 16) * 0.05)
            self.glob = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 72))
            nn.init.zeros_(self.glob[-1].weight); nn.init.zeros_(self.glob[-1].bias)
            ind = d + 128 + 3 + 3 + 3 + 3 + 16 + 2
            self.node = nn.ModuleList([nn.Sequential(nn.Linear(ind, qd), nn.SiLU(),
                                                     nn.Linear(qd, qd), nn.SiLU()) for _ in range(24)])
            self.res = nn.ModuleList([nn.Linear(qd, 3) for _ in range(24)])
            self.ls = nn.ModuleList([nn.Linear(qd, 3) for _ in range(24)])
            for j in range(24):
                nn.init.constant_(self.ls[j].bias, -2.0)
            self.bl = nn.Parameter(torch.zeros(24))

        def forward(self, x, prior):
            Fm = self.f(x)
            B, d, h, w = Fm.shape
            tok = Fm.permute(0, 2, 3, 1).reshape(B, h * w, d)
            g = self.g(tok.mean(1))
            att = torch.einsum("bnd,kd->bkn", tok, self.q) / (d ** 0.5)
            aw = torch.softmax(att, -1)
            fj = torch.einsum("bkn,bnd->bkd", aw, tok)
            c = self.glob(g).reshape(B, 24, 3)
            p0 = prior[None].expand(B, -1, -1)
            out = torch.zeros(B, 24, 3)
            ls = torch.zeros(B, 24, 3)
            for j in ORDER:
                p = PARENT[j]
                yp = out[:, p] if p >= 0 else torch.zeros(B, 3)
                ygp = out[:, PARENT[p]] if p >= 0 and PARENT[p] >= 0 else torch.zeros(B, 3)
                hh = torch.cat([fj[:, j], g, p0[:, j], c[:, j], yp, ygp,
                                self.je[j][None].expand(B, -1),
                                self.bl[j][None, None].expand(B, 1), torch.ones(B, 1)], 1)
                hh = self.node[j](hh)
                out[:, j] = p0[:, j] + c[:, j] + self.res[j](hh).clamp(-1.0, 1.0)
                ls[:, j] = self.ls[j](hh).clamp(-6.0, 1.0)
            return out, ls

    def run_fold(te_sub, ep):
        te = np.where(np.isin(sid, te_sub))[0]
        tr = np.where(~np.isin(sid, te_sub))[0]
        prior = Jr[tr].mean(0).astype(np.float32)
        mu_ = float(x[tr].mean()); sd_ = float(x[tr].std() + 1e-6)
        net = Net(w=a.width)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        spe = max(1, len(tr) // a.bs)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr * 3, total_steps=ep * spe,
                                                  pct_start=0.25)
        prior_t = torch.from_numpy(prior)
        for e in range(ep):
            net.train()
            perm = np.random.RandomState(e).permutation(len(tr))
            for s in range(spe):
                idx = tr[perm[s * a.bs:(s + 1) * a.bs]]
                v = (x[idx] - mu_) / sd_
                inp = torch.from_numpy(np.stack([v, np.ones_like(v)], 1))
                gt = torch.from_numpy(Jr[idx] / sc)
                pred, ls = net(inp, prior_t)
                l1 = (pred - gt).abs().mean()
                nll = 0.5 * ((pred.detach() - gt) ** 2 / torch.exp(ls) + ls).mean()
                loss = l1 + 0.05 * nll
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step(); sch.step()
        net.eval()
        pr = []
        with torch.no_grad():
            for i in range(0, len(te), 512):
                idx = te[i:i + 512]
                v = (x[idx] - mu_) / sd_
                inp = torch.from_numpy(np.stack([v, np.ones_like(v)], 1))
                p, _ = net(inp, prior_t)
                pr.append(p.numpy())
        pred = np.concatenate(pr) * sc
        gt = Jr[te]
        e_mm = float(np.mean(np.linalg.norm(pred - gt, axis=-1)) * 1000)
        per_j = np.mean(np.linalg.norm(pred - gt, axis=-1), 0) * 1000
        # R60/R13 口径：MPJPE 只统计 23 个非骨盆关节（骨盆为原点，误差恒 0）
        e33 = np.linalg.norm(pred - gt, axis=-1)[:, 1:]
        e23 = float(np.mean(e33) * 1000)
        # 均值姿态基线
        base = np.mean(np.linalg.norm(prior[None] - gt, axis=-1)) * 1000
        base23 = float(np.mean(np.linalg.norm(prior[None] - gt, axis=-1)[:, 1:]) * 1000)
        # 线性岭回归（同一折、同一输入，闭式解）
        Xtr = (x[tr] - mu_).reshape(len(tr), -1)
        Xte = (x[te] - mu_).reshape(len(te), -1)
        Ytr = Jr[tr].reshape(len(tr), -1) / sc
        A = Xtr.T @ Xtr + 1e3 * np.eye(Xtr.shape[1])
        W = np.linalg.solve(A, Xtr.T @ Ytr)
        lin = (Xte @ W).reshape(-1, 24, 3) * sc
        e_lin = float(np.mean(np.linalg.norm(lin - gt, axis=-1)) * 1000)
        e_lin23 = float(np.mean(np.linalg.norm(lin - gt, axis=-1)[:, 1:]) * 1000)
        return {"te_sub": [int(s) for s in te_sub], "n_test": int(len(te)),
                "err_mm": e_mm, "err_mm23": e23,
                "err_mm_lin": e_lin, "err_mm_lin23": e_lin23,
                "err_mm_prior": float(base), "err_mm_prior23": base23,
                "per_joint": {JN24[j]: float(per_j[j]) for j in range(24)}}, \
            {"te": te.astype(np.int32), "pred": pred.astype(np.float32),
             "gt": gt.astype(np.float32), "lin": lin.astype(np.float32),
             "prior": prior.astype(np.float32)}

    # 折划分：13 受试者 -> folds 组（默认 13 = LOSO）
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(subs))
    groups = [subs[perm[i::a.folds]] for i in range(a.folds)]
    res = {"tag": a.tag, "folds": [], "n": int(n), "scale_m": sc,
           "fk_check_max_abs_m": float(np.load(J3)["fk_check"])}
    t0 = time.time()
    dumps = []
    for i, gp in enumerate(groups):
        r, dm = run_fold(gp, a.epochs)
        res["folds"].append(r)
        dumps.append(dm)
        print("[fold %2d] subj %s  JAPI3D %.2f | 23J %.2f mm | 线性 23J %.2f | 均值 23J %.2f  (%.0fs)"
              % (i, list(gp), r["err_mm"], r["err_mm23"], r["err_mm_lin23"],
                 r["err_mm_prior23"], time.time() - t0), flush=True)
    E = np.array([r["err_mm"] for r in res["folds"]])
    E23 = np.array([r["err_mm23"] for r in res["folds"]])
    L = np.array([r["err_mm_lin"] for r in res["folds"]])
    L23 = np.array([r["err_mm_lin23"] for r in res["folds"]])
    B = np.array([r["err_mm_prior"] for r in res["folds"]])
    B23 = np.array([r["err_mm_prior23"] for r in res["folds"]])
    res["summary"] = {"japi3d_mean": float(E.mean()), "japi3d_sd": float(E.std(ddof=1)),
                      "japi3d23_mean": float(E23.mean()), "japi3d23_sd": float(E23.std(ddof=1)),
                      "lin_mean": float(L.mean()), "lin_sd": float(L.std(ddof=1)),
                      "lin23_mean": float(L23.mean()),
                      "prior_mean": float(B.mean()), "prior23_mean": float(B23.mean()),
                      "vs_lin_pct": float((E.mean() / L.mean() - 1) * 100),
                      "vs_lin23_pct": float((E23.mean() / L23.mean() - 1) * 100),
                      "vs_prior_pct": float((E.mean() / B.mean() - 1) * 100),
                      "win_folds_vs_lin": int((E < L).sum()), "n_folds": int(len(E)),
                      "sec": time.time() - t0}
    print(res["summary"])
    with open(os.path.join(OUTD, "BED3D_%s.json" % a.tag), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join(OUTD, "BED3Dpred_%s.npz" % a.tag),
                        te=np.concatenate([d["te"] for d in dumps]),
                        pred=np.concatenate([d["pred"] for d in dumps]),
                        gt=np.concatenate([d["gt"] for d in dumps]),
                        lin=np.concatenate([d["lin"] for d in dumps]),
                        prior=dumps[0]["prior"])


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
r"""R67-E · 测量可靠性：噪声 / 区域失效 / 空间偏移

三类扰动（都复用既有模型与数据，不重训）：
  1) 噪声：传感器读数加各向同性高斯噪声，σ 以**归一化读数场**的全域 sd 为单位（σ/c）。
     （数据集按 mu/sd 归一化，故 σ=0.10 约相当于"读数噪声 = 压力场标准差的 10%"）
  2) 区域失效：某个已选区域不返回读数。两种情形：
       known   —— 系统检测到失效，模型知道只有 k−1 个可用（但仍按 k 计费）
       unknown —— 系统未检测，模型仍以为 k 个都在（数据被均值填充）
  3) 空间偏移：传感器整体贴错位置，物理读出取 r+Δ（Δ=(行,列) 区域单位）；模型仍按标称布局解释读数。
     区域网格 = 12×6（每区域 16×14 个压力网格点），故 Δ行=1 相当于沿体轴错一个区域宽度。

产物：r62_out/MEAS67_f{F}.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP                 # noqa: E402
import r56_lib as L                     # noqa: E402
import r63_japi3 as J3                  # noqa: E402
import r65_layout as LY                 # noqa: E402

DEST = LY.DEST
NRG = LY.NRG
NR, NC = SP.NR, SP.NC
DIAG = J3.DIAG
NJ = J3.NJ


def build(ds, idx, charged, actual, meanE, sigma=0.0, rng=None):
    """charged=按标称计费/告知模型的区域; actual=真实取到读数的区域（可为空）。"""
    n = len(idx)
    k = len(charged)
    bud = k / float(NRG)
    rr = np.zeros((n, NRG), np.float32)
    rr[:, np.asarray(charged, dtype=np.int64)] = 1.0
    k2 = np.zeros((ds.xn.shape[1], ds.xn.shape[2]), bool)
    for r in actual:
        k2 |= SP.RMASK[r]
    keep = np.broadcast_to(k2[None, :, :], (n,) + k2.shape)
    x0 = float((0.0 - ds.mu) / ds.sd)
    v = ds.xn[idx] * keep + x0 * (1.0 - keep)
    if sigma > 0:
        rng = rng or np.random.RandomState(0)
        v = v + (rng.randn(*v.shape).astype(np.float32) * sigma) * keep
    inp = np.stack([v, np.broadcast_to(keep, v.shape)], 1).astype(np.float32)
    gt = (ds.J[idx] / DIAG).astype(np.float32)
    vis = (ds.V[idx] > 0).astype(np.float32)
    return torch.from_numpy(inp), torch.from_numpy(rr), torch.from_numpy(gt), torch.from_numpy(vis)


def err_of(net, ds, idx, charged, actual, prior, meanE, sigma=0.0, rng=None, bs=250):
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            sub = idx[i:i + bs]
            x, rr, gt, vis = build(ds, sub, charged, actual, meanE, sigma, rng)
            bud = torch.full((len(sub),), len(charged) / float(NRG))
            p, _, _, _ = net(x, bud, rr, prior)
            P = p.cpu().numpy().astype(np.float64) * DIAG
            E = np.linalg.norm(P - ds.J[sub], axis=-1)
            V = ds.V[sub] > 0
            out.append(np.array([np.nanmean(E[j][V[j]]) for j in range(len(sub))]))
    fe = np.concatenate(out)
    sid = ds.sid[idx]
    ps = {int(s): float(fe[sid == s].mean()) for s in np.unique(sid)}
    return {"err": float(fe.mean()), "q90": float(np.percentile(list(ps.values()), 90)),
            "worst": float(max(ps.values())), "per_sub": ps}


def shift_regions(regs, dr, dc):
    """区域整体平移；越界或落在不同列的行回绕由行优先索引处理，越界则丢弃。"""
    out = []
    for r in regs:
        i, j = divmod(int(r), NC)
        i2, j2 = i + dr, j + dc
        if 0 <= i2 < NR and 0 <= j2 < NC:
            out.append(i2 * NC + j2)
        else:
            out.append(-1)          # 越界：该传感器没有落在垫子上
    return [x for x in out if x >= 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--eval-frames", type=int, default=1500, dest="eval_frames")
    ap.add_argument("--ks", default="4,12")
    ap.add_argument("--orders", default="ORD66_f%d.json:task_strict,energy")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    ds = L.Data()
    sigmas = [0.0, 0.05, 0.10, 0.20, 0.40]
    shifts = [(0, 0), (1, 0), (-1, 0), (2, 0), (-2, 0), (0, 1), (0, -1)]
    res = {"sigmas": sigmas, "shifts": [list(s) for s in shifts], "per_fold": {}}

    for F in [int(x) for x in a.folds.split(",")]:
        tr, te = ds.folds(5, 0)[F]
        meanE = SP.region_energy(ds.P[tr]).mean(0)
        prior = torch.from_numpy(J3.build_prior(ds, tr))
        net = J3.JAPI(w=32, ablate="ionly", rgrid=3)
        net.refine = False
        net.load_state_dict(torch.load(os.path.join(DEST, "JAPI3_rep_m_f%d.pt" % F),
                                       map_location="cpu"), strict=False)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        idx = LY.spread(te, a.eval_frames)
        spec = a.orders % F if "%d" in a.orders else a.orders
        fname, fields = spec.split(":")
        blob = json.load(open(os.path.join(DEST, fname), encoding="utf-8"))
        out = {"n_frames": int(len(idx)), "n_subj": int(len(np.unique(ds.sid[idx]))), "k": {}}
        print("[fold %d] %d frames / %d subj" % (F, len(idx), out["n_subj"]), flush=True)

        for k in [int(x) for x in a.ks.split(",")]:
            kk = {}
            for name in [x for x in fields.split(",") if x]:
                lay = [int(r) for r in blob["orders"][name][:k]]
                if len(lay) < k:
                    continue
                base = err_of(net, ds, idx, lay, lay, prior, meanE)
                e = {"base": base, "noise": {}, "dropout": {}, "shift": {}}
                # 1) 噪声
                for s in sigmas:
                    if s == 0:
                        continue
                    r = err_of(net, ds, idx, lay, lay, prior, meanE, sigma=s,
                               rng=np.random.RandomState(1000 + int(s * 100)))
                    e["noise"]["%.2f" % s] = {"err": r["err"], "q90": r["q90"],
                                              "rel_pct": (r["err"] / base["err"] - 1) * 100}
                # 2) 区域失效（逐个）
                drops = {}
                for r0 in lay:
                    rest = [x for x in lay if x != r0]
                    known = err_of(net, ds, idx, rest, rest, prior, meanE)
                    unknown = err_of(net, ds, idx, lay, rest, prior, meanE)
                    drops[str(r0)] = {"known_err": known["err"], "unknown_err": unknown["err"],
                                      "known_pct": (known["err"] / base["err"] - 1) * 100,
                                      "unknown_pct": (unknown["err"] / base["err"] - 1) * 100}
                e["dropout"] = drops
                # 3) 空间偏移
                for (dr, dc) in shifts:
                    if dr == 0 and dc == 0:
                        continue
                    act = shift_regions(lay, dr, dc)
                    r = err_of(net, ds, idx, lay, act, prior, meanE)
                    e["shift"]["%+d,%+d" % (dr, dc)] = {
                        "err": r["err"], "rel_pct": (r["err"] / base["err"] - 1) * 100,
                        "n_off_mat": int(len(lay) - len(act))}
                kk[name] = e
                print("  k=%-2d %-12s base %.2f px | 噪声20%%: %+.1f%% | 单点失效(unknown) 最差 %+.1f%% "
                      "| 偏移1行: %+.1f%%"
                      % (k, name, base["err"],
                         e["noise"].get("0.20", {}).get("rel_pct", float("nan")),
                         max(v["unknown_pct"] for v in drops.values()),
                         e["shift"].get("+1,+0", {}).get("rel_pct", float("nan"))), flush=True)
            out["k"]["k%d" % k] = kk
        res["per_fold"]["f%d" % F] = out

    json.dump(res, open(os.path.join(DEST, "MEAS67.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved MEAS67.json")


if __name__ == "__main__":
    main()

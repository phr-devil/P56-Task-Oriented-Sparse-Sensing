# -*- coding: utf-8 -*-
"""R32 | SLP 缓存构建（零拟合）

产物 runs/r32/slp_cache.npz：
  P   uint8  (N,192,84)    原始压力计数（kPa 标定另存 PMcali 标量，暂不使用）
  J   float16(N,14,2)      关节在**压力栅格坐标**（col∈[0,84), row∈[0,192)）
  V   uint8  (N,14)        可视野（joints_gt 第三通道）
  sid int16  (N,)          受试者编号
  cov uint8  (N,)          0=uncover 1=cover1 2=cover2
  frm uint8  (N,)          帧号 0..44
  site uint8 (N,)          0=danaLab 1=simLab
坐标变换：align_PTr_RGB.npy 把 RGB 像素映射到压力栅格（已在 R32 前置检查中数值确认：
x_p∈[0,84], y_p∈[0,192]）。逐受试者一份，故拍摄摆放差异被显式计入。
"""
import io
import json
import os
import numpy as np
import scipy.io as sio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLP = r"D:/Research-Datasets/SLP/v2022"
OUT = os.path.join(ROOT, "runs", "r32")
os.makedirs(OUT, exist_ok=True)
R, C = 192, 84


def one(site, sid):
    base = os.path.join(SLP, site, sid)
    T = np.load(os.path.join(base, "align_PTr_RGB.npy"))
    j = sio.loadmat(os.path.join(base, "joints_gt_RGB.mat"))["joints_gt"]      # 3x14x45
    n = j.shape[2]
    xy = np.concatenate([j[:2].astype(np.float64), np.ones((1, j.shape[1], n))], 0)  # 3x14x45
    q = np.einsum("ij,jkn->ikn", T, xy)
    col = q[0] / np.maximum(q[2], 1e-9)
    row = q[1] / np.maximum(q[2], 1e-9)
    J = np.stack([col, row], -1).transpose(1, 0, 2).astype(np.float16)         # 45x14x2
    # joints_gt 第三通道语义 = 1 表示被遮挡（SLP README: <x,y,if_occluded>）
    inb = (col >= 0) & (col < C) & (row >= 0) & (row < R)
    V = ((j[2] < 0.5) & inb).transpose(1, 0).astype(np.uint8)                  # 45x14
    J = np.where(V[..., None] > 0, J, 0.0).astype(np.float16)
    Ps, covs, frs = [], [], []
    for ci, cov in enumerate(["uncover", "cover1", "cover2"]):
        d = os.path.join(base, "PMarray", cov)
        fs = sorted(os.listdir(d))[:n]
        for fi, f in enumerate(fs):
            Ps.append(np.load(os.path.join(d, f)).astype(np.uint8))
            covs.append(ci)
            frs.append(fi)
    P = np.stack(Ps)                                                           # 3n x192x84
    JJ = np.concatenate([J] * 3, 0)                                            # 3n x14x2
    VV = np.concatenate([V] * 3, 0)
    return P, JJ, VV, np.array(covs, np.uint8), np.array(frs, np.uint8)


def main():
    P, J, V, S, Cv, F, St = [], [], [], [], [], [], []
    for site, tag in [("danaLab", 0), ("simLab", 1)]:
        subs = sorted([s for s in os.listdir(os.path.join(SLP, site)) if s.isdigit()])
        subs = [s for s in subs if os.path.isdir(os.path.join(SLP, site, s, "PMarray"))]
        if not subs:
            print("no PMarray under %s -> skipped (site has no pressure array)" % site, flush=True)
            continue
        for k, sid in enumerate(subs):
            try:
                p, j, v, cv, fr = one(site, sid)
            except Exception as exc:
                print("SKIP", site, sid, exc, flush=True)
                continue
            P.append(p); J.append(j); V.append(v); Cv.append(cv); F.append(fr)
            S.append(np.full(len(p), int(sid), np.int16))
            St.append(np.full(len(p), tag, np.uint8))
            print("[%s %d/%d] %s %d frames" % (site, k + 1, len(subs), sid, len(p)), flush=True)
    out = dict(P=np.concatenate(P), J=np.concatenate(J), V=np.concatenate(V),
               sid=np.concatenate(S), cov=np.concatenate(Cv), frm=np.concatenate(F),
               site=np.concatenate(St))
    np.savez_compressed(os.path.join(OUT, "slp_cache.npz"), **out)
    meta = {"n": int(len(out["P"])), "shape": [R, C],
            "subjects_dana": int(len(np.unique(out["sid"][out["site"] == 0]))),
            "subjects_sim": int(len(np.unique(out["sid"][out["site"] == 1]))),
            "frames_per_subject_per_cover": 45,
            "zero_frac": float((out["P"] == 0).mean()),
            "vis_frac": float(out["V"].mean()),
            "joint_range_col": [float(np.nanmin(out["J"][..., 0])), float(np.nanmax(out["J"][..., 0]))],
            "joint_range_row": [float(np.nanmin(out["J"][..., 1])), float(np.nanmax(out["J"][..., 1]))]}
    with io.open(os.path.join(OUT, "cache_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

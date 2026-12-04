# -*- coding: utf-8 -*-
r"""R68 · 扰动探针（共用库）

一个 Probe 变体：在**固定帧集**上，对任意 (charged 布局, 扰动) 组合计算逐帧误差，
并把逐帧误差落盘以便受试者级配对自助与断点续跑。

扰动定义（与 R67-E 兼容，语义一致）：
  None                 —— 标称：charged=actual=layout
  ("shift", dr, dc)    —— 物理读出取 r+(dr,dc)，模型仍按标称布局解释（charged=layout, actual=平移后）
  ("noise", sigma)     —— 读数加高斯噪声，σ 以归一化读数场为单位；仅加在 keep 像素上
  ("drop", r, "unknown") —— 区域 r 不返回读数但系统未检出（charged=layout, actual=layout\{r}）
  ("drop", r, "known")   —— 已检出（charged=actual=layout\{r}，仍按 k 计费）

缓存：npz，键 = "<layout>|<pert>"，tag 前缀隔离不同帧集。
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP          # noqa: E402
import r56_lib as L              # noqa: E402
import r63_japi3 as J3           # noqa: E402
import r65_layout as LY          # noqa: E402

DEST = LY.DEST
NRG = LY.NRG
NR, NC = SP.NR, SP.NC
DIAG = J3.DIAG
NJ = J3.NJ


def shift_set(regs, dr, dc):
    out = []
    for r in regs:
        i, j = divmod(int(r), NC)
        i2, j2 = i + dr, j + dc
        if 0 <= i2 < NR and 0 <= j2 < NC:
            out.append(i2 * NC + j2)
    return out


def resolve(layout, pert):
    """返回 (charged, actual, sigma)。"""
    lay = [int(r) for r in layout]
    if pert is None:
        return lay, list(lay), 0.0
    kind = pert[0]
    if kind == "shift":
        return lay, shift_set(lay, int(pert[1]), int(pert[2])), 0.0
    if kind == "noise":
        return lay, list(lay), float(pert[1])
    if kind == "drop":
        r0, mode = int(pert[1]), pert[2]
        rest = [r for r in lay if r != r0]
        if mode == "known":
            return rest, rest, 0.0
        return lay, rest, 0.0
    raise ValueError("pert %r" % (pert,))


def pkey(pert):
    if pert is None:
        return "nom"
    if pert[0] == "shift":
        return "sh%+d_%+d" % (int(pert[1]), int(pert[2]))
    if pert[0] == "noise":
        return "nz%.2f" % float(pert[1])
    if pert[0] == "drop":
        return "dp%d_%s" % (int(pert[1]), pert[2])
    raise ValueError(pert)


class PertProbe:
    def __init__(self, net, ds, idx, prior, cache_path=None, tag="ev", bs=192):
        self.net, self.ds, self.idx, self.prior = net, ds, idx, prior
        self.bs, self.tag = bs, tag
        self.cache, self.calls = {}, 0
        self.vis = ds.V[idx] > 0
        self.full = self.vis.all(1)
        self.gt = ds.J[idx]
        self.sid = ds.sid[idx]
        self.usid = np.unique(self.sid)
        self.pos = {int(s): i for i, s in enumerate(self.usid)}
        self.path = cache_path
        self.disk = {}
        if cache_path and os.path.exists(cache_path):
            z = np.load(cache_path, allow_pickle=True)
            for key in z.files:
                if key.startswith(tag + "|"):
                    self.disk[key[len(tag) + 1:]] = z[key].astype(np.float64)
            print("  [cache] %s 命中 %d 项" % (tag, len(self.disk)), flush=True)

    # ---------------------------------------------------------------- 核心
    def _key(self, layout, pert):
        return ",".join(str(int(x)) for x in layout) + "|" + pkey(pert)

    def frame_err(self, layout, pert=None):
        key = self._key(layout, pert)
        if key in self.cache:
            return self.cache[key]
        if key in self.disk:
            self.cache[key] = self.disk[key]
            return self.cache[key]
        charged, actual, sigma = resolve(layout, pert)
        n = len(self.idx)
        rr = np.zeros((n, NRG), np.float32)
        if charged:
            rr[:, np.asarray(charged, dtype=np.int64)] = 1.0
        k2 = np.zeros((self.ds.xn.shape[1], self.ds.xn.shape[2]), bool)
        for r in actual:
            k2 |= SP.RMASK[r]
        keep = np.broadcast_to(k2[None], (n,) + k2.shape)
        x0 = float((0.0 - self.ds.mu) / self.ds.sd)
        v = self.ds.xn[self.idx] * keep + x0 * (1.0 - keep)
        if sigma > 0:
            rng = np.random.RandomState(7000 + int(round(sigma * 1000)))
            v = v + (rng.randn(*v.shape).astype(np.float32) * sigma) * keep
        bud = len(charged) / float(NRG)
        out = []
        with torch.no_grad():
            for i in range(0, n, self.bs):
                sl = slice(i, i + self.bs)
                m = len(self.idx[sl])
                inp = torch.from_numpy(
                    np.stack([v[sl], np.broadcast_to(keep[sl], v[sl].shape)], 1).astype(np.float32))
                p, _, _, _ = self.net(inp, torch.full((m,), bud),
                                      torch.from_numpy(rr[sl]), self.prior)
                P = p.cpu().numpy().astype(np.float64) * DIAG
                E = np.linalg.norm(P - self.gt[sl], axis=-1)
                V = self.vis[sl]
                out.append(np.array([np.nanmean(E[j][V[j]]) if V[j].any() else np.nan
                                     for j in range(m)]))
        fe = np.concatenate(out)
        self.calls += 1
        self.cache[key] = fe
        return fe

    def stats(self, layout, pert=None):
        fe = self.frame_err(layout, pert)
        ps = np.full(len(self.usid), np.nan)
        for s in self.usid:
            m = self.sid == s
            ps[self.pos[int(s)]] = np.nanmean(fe[m])
        ok = ~np.isnan(ps)
        return {"err": float(np.nanmean(fe)), "q90": float(np.percentile(ps[ok], 90)),
                "worst": float(np.nanmax(ps)), "med": float(np.percentile(ps[ok], 50)),
                "per_sub": ps}

    def flush(self):
        if not self.path:
            return
        z = {}
        for k, v in self.cache.items():
            z[self.tag + "|" + k] = np.asarray(v, np.float32)
        tmp = self.path + ".tmp.npz"
        np.savez_compressed(tmp, **z)
        os.replace(tmp, self.path)
        print("  [cache] 写入 %d 项 -> %s" % (len(z), os.path.basename(self.path)), flush=True)


# ---------------------------------------------------------------- 模型装载
def load(fold, threads=3, base="rep_m"):
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(0)
    np.random.seed(0)
    ds = L.Data()
    tr, te = ds.folds(5, 0)[fold]
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    prior = torch.from_numpy(J3.build_prior(ds, tr))
    net = J3.JAPI(w=32, ablate="ionly", rgrid=3)
    net.refine = False
    net.load_state_dict(torch.load(os.path.join(DEST, "JAPI3_%s_f%d.pt" % (base, fold)),
                                   map_location="cpu"), strict=False)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return ds, tr, te, net, prior, meanE


def subject_means(fe, sid, usid):
    return np.array([np.nanmean(np.asarray(fe, float)[np.asarray(sid) == s]) for s in usid])


def boot_ci(d, n=4000, seed=7, alpha=0.05):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 100 * alpha / 2)), \
        float(np.percentile(m, 100 * (1 - alpha / 2)))


def tost(d, margin, n=4000, seed=7, alpha=0.05):
    """两单侧检验：H0: |Δ| ≥ margin。返回 (Δ, 下界, 上界, 是否在 ±margin 内等价)。"""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    lo = float(np.percentile(m, 100 * alpha))
    hi = float(np.percentile(m, 100 * (1 - alpha)))
    return float(d.mean()), lo, hi, bool(lo > -margin and hi < margin)


# ---------------------------------------------------------------- R69 追加
def mdd(d, m=1, alpha=0.05, power=0.8):
    """最小可检测差：MDD = (z_{1-alpha/(2m)} + z_power) * se。

    se 由**同一批配对差**的 sd/sqrt(n) 估计（受试者级配对），m = 同一判定族里的比较数。
    返回 dict(se, mdd, mdd_m1)。
    """
    import numpy as _np
    from statistics import NormalDist
    d = _np.asarray(d, float)
    d = d[~_np.isnan(d)]
    se = float(_np.std(d, ddof=1) / _np.sqrt(len(d))) if len(d) > 1 else float("nan")
    z_a = NormalDist().inv_cdf(1.0 - alpha / (2.0 * m))
    z_p = NormalDist().inv_cdf(power)
    return {"n": int(len(d)), "se": se, "mdd": float((z_a + z_p) * se),
            "mdd_m1": float((NormalDist().inv_cdf(1.0 - alpha / 2.0) + z_p) * se)}

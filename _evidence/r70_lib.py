# -*- coding: utf-8 -*-
r"""R70 · 共用库：扩展扰动（子集偏移）+ 双端探针 + 严格协议工具。

与 R69 的关系：`Side70` 是 `r69_lib.Side` 的**逐位等价**拷贝，只在 `resolve/pkey`
上增加一种新扰动 `("sshift", subset, dr, dc)`——只移动**指定子集**的区域，其余不动。
目的：测量"布局内条件损伤"，即 Δ(L → L 只移 S)。

为什么不能直接用 `("shift",dr,dc)`：它移动**整个**布局（共模位移）。
两者的差正是 R69 §3.7 发现的 1.4–2.1× 不可加性来源。
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r55_sparse as SP          # noqa: E402
import r56_lib as L              # noqa: E402
import r63_japi3 as J3           # noqa: E402
import r65_layout as LY          # noqa: E402
import r68_lib as B              # noqa: E402
import r69_lib as K              # noqa: E402

DEST = K.DEST
NRG, NR, NC = K.NRG, K.NR, K.NC
DIAG, NJ = J3.DIAG, J3.NJ


# ---------------------------------------------------------------- 扰动
def resolve70(layout, pert):
    """返回 (charged, actual, sigma)。原语一律委托给 r68_lib，保证与 R69 逐位一致。"""
    if pert is not None and pert[0] == "sshift":
        _, subset, dr, dc = pert
        lay = [int(r) for r in layout]
        sub = set(int(r) for r in subset)
        actual = []
        for r in lay:
            if r in sub:
                i, j = divmod(r, NC)
                i2, j2 = i + int(dr), j + int(dc)
                if 0 <= i2 < NR and 0 <= j2 < NC:
                    actual.append(i2 * NC + j2)
            else:
                actual.append(r)
        return lay, actual, 0.0
    return B.resolve(layout, pert)


def pkey70(pert):
    if pert is not None and pert[0] == "sshift":
        _, sub, dr, dc = pert
        return "ss%s_%+d_%+d" % ("-".join(str(int(x)) for x in sorted(sub)), int(dr), int(dc))
    return B.pkey(pert)


# ---------------------------------------------------------------- 探针
class Side70(K.Side):
    """与 r69_lib.Side 同构；只换 resolve/pkey。"""

    def _key(self, layout, pert):
        return ",".join(str(int(x)) for x in layout) + "|" + pkey70(pert)

    def frame_err(self, layout, pert=None):
        key = self._key(layout, pert)
        if key in self.cache:
            return self.cache[key]
        if key in self.disk:
            self.cache[key] = self.disk[key]
            return self.cache[key]
        charged, actual, sigma = resolve70(layout, pert)
        keep_mask = np.zeros((self.ds.xn.shape[1], self.ds.xn.shape[2]), bool)
        for r in actual:
            keep_mask |= SP.RMASK[r]
        x0 = float((0.0 - self.ds.mu) / self.ds.sd)
        out = []
        with torch.no_grad():
            for p in self.parts:
                idx = p["idx"]
                n = len(idx)
                rr = np.zeros((n, NRG), np.float32)
                if charged:
                    rr[:, np.asarray(charged, dtype=np.int64)] = 1.0
                keep = np.broadcast_to(keep_mask[None], (n,) + keep_mask.shape)
                v = self.ds.xn[idx] * keep + x0 * (1.0 - keep)
                if sigma > 0:
                    rng = np.random.RandomState(7000 + int(round(sigma * 1000)))
                    v = v + (rng.randn(*v.shape).astype(np.float32) * sigma) * keep
                bud = len(charged) / float(NRG)
                gt = self.ds.J[idx]
                vis = self.ds.V[idx] > 0
                for i in range(0, n, self.bs):
                    sl = slice(i, i + self.bs)
                    m = len(idx[sl])
                    inp = torch.from_numpy(
                        np.stack([v[sl], np.broadcast_to(keep[sl], v[sl].shape)], 1).astype(np.float32))
                    pr, _, _, _ = p["net"](inp, torch.full((m,), bud),
                                           torch.from_numpy(rr[sl]), p["prior"])
                    P = pr.cpu().numpy().astype(np.float64) * DIAG
                    E = np.linalg.norm(P - gt[sl], axis=-1)
                    V = vis[sl]
                    out.append(np.array([np.nanmean(E[j][V[j]]) if V[j].any() else np.nan
                                         for j in range(m)]))
        fe = np.concatenate(out)
        self.calls += 1
        self.cache[key] = fe
        return fe


def make_sides70(F, threads=3, test_frames=2000, inner_frames=400, tag=None):
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(0)
    np.random.seed(0)
    ds = L.Data()
    tr, te = ds.folds(5, 0)[F]
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    dspecs = [("JAPI3_sn_f%di%d.pt" % (F, j), ite, itr)
              for j, (itr, ite) in enumerate(K.inner_groups(ds, F))]
    tspecs = [("JAPI3_rep_m_f%d.pt" % F, te, tr)]
    sfx = tag or ""
    dp = os.path.join(DEST, "D70_f%d%s.npz" % (F, sfx))
    tp = os.path.join(DEST, "T70_f%d%s.npz" % (F, sfx))
    dside = Side70(ds, dspecs, inner_frames, dp, tag="d%d" % inner_frames)
    tside = Side70(ds, tspecs, test_frames, tp, tag="t%d" % test_frames)
    meta = {"n_design_frames": int(len(dside.idx)), "n_design_subj": int(len(dside.usid)),
            "n_test_frames": int(len(tside.idx)), "n_test_subj": int(len(tside.usid)),
            "meanE": meanE, "tr": tr, "te": te}
    return ds, tr, te, dside, tside, meta


# ---------------------------------------------------------------- 条件集
def conds_for(lay, multi=True, seed=0):
    """返回 [(pkey, pert, kind, meta)]。kind ∈ nom/whole/single/subset/structured。"""
    lay = [int(r) for r in lay]
    k = len(lay)
    out = [("nom", None, "nom", {})]
    for dr, tag in ((-1, "up"), (1, "dn")):
        out.append((pkey70(("shift", dr, 0)), ("shift", dr, 0), "whole",
                    {"dir": tag, "S": lay}))
    for r in lay:
        for dr, tag in ((-1, "up"), (1, "dn")):
            i, j = divmod(r, 6)
            if not (0 <= i + dr < 12):
                continue
            out.append((pkey70(("sshift", [r], dr, 0)), ("sshift", [r], dr, 0), "single",
                        {"dir": tag, "S": [r]}))
    if not multi:
        return out
    rng = np.random.default_rng(1000 + seed)
    rows = np.array([divmod(r, 6)[0] for r in lay])
    order = [lay[i] for i in np.argsort(rows)]
    ms = sorted(set([2, 3, k // 2, max(2, k - 1)]))
    for m in ms:
        if m >= k:
            continue
        for dr, tag in ((-1, "up"), (1, "dn")):
            for d in range(2):
                S = sorted(rng.permutation(lay)[:m].tolist())
                out.append((pkey70(("sshift", S, dr, 0)), ("sshift", S, dr, 0), "subset",
                            {"dir": tag, "S": S, "m": m, "draw": d}))
    for dr, tag in ((-1, "up"), (1, "dn")):
        alt = [order[i] for i in range(0, len(order), 2)]
        out.append((pkey70(("sshift", alt, dr, 0)), ("sshift", alt, dr, 0), "structured",
                    {"dir": tag, "S": alt, "kind": "alt"}))
        blk = order[:max(2, len(order) // 2)]
        out.append((pkey70(("sshift", blk, dr, 0)), ("sshift", blk, dr, 0), "structured",
                    {"dir": tag, "S": blk, "kind": "blk"}))
    return out


def blk_of(side, lay, conds):
    out = {}
    for key, pert, kind, meta in conds:
        st = side.stats(lay, pert)
        out[key] = {"err": st["err"], "q90": st["q90"], "worst": st["worst"],
                    "per_sub": [None if np.isnan(v) else round(float(v), 5)
                                for v in st["per_sub"]],
                    "kind": kind, "dir": meta.get("dir"), "S": meta.get("S"),
                    "m": meta.get("m")}
    return out

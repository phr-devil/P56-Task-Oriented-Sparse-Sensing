# -*- coding: utf-8 -*-
r"""R69 · 共用库：无泄漏候选集 + 双端探针（严格嵌套设计侧 / 留出折评估侧）。

设计侧（design）：inner-k=4 的模型 sn_f{F}i{j}，帧 = 内层留出组 j。
  ⇒ 该模型没见过 te_F，也没见过组 j ⇒ 对 "为 fold F 选布局" 这个决策是合法的样本外估计。
评估侧（test）：本折模型 M_F，帧 = te_F 抽样。
  ⇒ 只用于最终读数，绝不参与选择。

扰动定义沿用 R68（r68_lib.resolve/pkey）：
  None / ("shift",dr,dc) / ("noise",sig) / ("drop",r,"known"|"unknown")
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r55_sparse as SP            # noqa: E402
import r56_lib as L                 # noqa: E402
import r63_japi3 as J3              # noqa: E402
import r65_layout as LY             # noqa: E402
import r68_lib as B                 # noqa: E402

DEST = LY.DEST
NRG, NR, NC = LY.NRG, B.NR, B.NC
DIAG = J3.DIAG
NJ = J3.NJ
INNER_K, INNER_SEED = 4, 4321

# 主条件：标称 + 四个单位偏移 + 一档噪声
CONDS = [None, ("shift", 1, 0), ("shift", -1, 0), ("shift", 0, 1), ("shift", 0, -1), ("noise", 0.20)]
# 未见条件（只在被选中的少数布局上评估，用于"未知方向/强度"验证）
CONDS_UNSEEN = [("shift", 1, 1), ("shift", -1, -1), ("shift", 2, 0), ("shift", -2, 0),
                ("shift", 0, 2), ("noise", 0.30)]


# ---------------------------------------------------------------- 候选集
def load_orders(F):
    o = {}
    a = json.load(open(os.path.join(DEST, "ORD67_f%d.json" % F), encoding="utf-8"))["orders"]
    for nm in ("task_plain", "task_lcb", "task_seeded_lcb"):
        o[nm] = [int(x) for x in a[nm]]
    b = json.load(open(os.path.join(DEST, "ORD66_f%d.json" % F), encoding="utf-8"))["orders"]
    for nm in ("energy", "task_strict", "task_p16", "riskw", "minimax"):
        if nm in b and b[nm]:
            o[nm] = [int(x) for x in b[nm]]
    return o


def patches(S):
    S = set(int(x) for x in S)
    seen, n = set(), 0
    for r in S:
        if r in seen:
            continue
        n += 1
        st = [r]
        while st:
            c = st.pop()
            if c in seen:
                continue
            seen.add(c)
            i, j = divmod(c, NC)
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                i2, j2 = i + di, j + dj
                if 0 <= i2 < NR and 0 <= j2 < NC and i2 * NC + j2 in S:
                    st.append(i2 * NC + j2)
    return n


def build_cand(F, k, meanE, n_swap1, n_swap2, seed=0):
    """折 F 的**训练侧**候选集：基线与锚只来自 fold F 的 OOF 序列与折内压力场。

    不读取任何 te_F 的评估结果 ⇒ 成员资格与留出折标签无关。
    """
    ords = load_orders(F)
    U = sorted(set(int(x) for seq in ords.values() for x in seq[:12])
               | set(int(x) for x in np.argsort(-meanE)[:10]))
    out, seen = [], set()

    def add(lay, src):
        lay = [int(x) for x in lay]
        key = tuple(sorted(lay))
        if len(key) < k or len(set(lay)) < k or key in seen:
            return
        seen.add(key)
        out.append({"layout": lay, "src": src})

    base = {}
    for nm, seq in ords.items():
        if len(seq) < k:
            continue
        lay = [int(x) for x in seq[:k]]
        if len(set(lay)) == k:
            base[nm] = lay
            add(lay, "base/" + nm)
    anchors = [base["energy"], base.get("task_strict") or base["energy"]]
    if "task_plain" in base:
        anchors.append(base["task_plain"])
    if "task_p16" in base:
        anchors.append(base["task_p16"])

    rng = np.random.default_rng(1000 + 10 * F + k + seed)
    # 1-swap：从 (锚, 位置, 区域) 三元组均匀抽样，尽量覆盖不同锚
    pairs = [(a, lay, i, c) for a in range(len(anchors)) for i in range(k)
             for lay in [anchors[a]] for c in U if c not in lay]
    if len(pairs) > n_swap1:
        idx = rng.choice(len(pairs), size=n_swap1, replace=False)
        pairs = [pairs[i] for i in idx]
    for _, lay, i, c in pairs:
        l2 = list(lay)
        l2[i] = int(c)
        add(l2, "swap1")
    # 2-swap：从 energy 锚出发
    n2 = 0
    for _ in range(n_swap2 * 8):
        if n2 >= n_swap2:
            break
        l2 = list(base["energy"])
        for _ in range(2):
            i = int(rng.integers(0, k))
            pool = [x for x in U if x not in l2]
            if not pool:
                break
            l2[i] = int(rng.choice(pool))
        before = len(out)
        add(l2, "swap2")
        if len(out) > before:
            n2 += 1
    return {"universe": U, "cand": out, "base": base}


# ---------------------------------------------------------------- 双端探针
def inner_groups(ds, fold):
    tr, _ = ds.folds(5, 0)[fold]
    subs = np.unique(ds.sid[tr])
    perm = np.random.RandomState(INNER_SEED).permutation(len(subs))
    out = []
    for j in range(INNER_K):
        grp = set(subs[perm[j::INNER_K]].tolist())
        m = np.array([s in grp for s in ds.sid])
        out.append((tr[~m[tr]], tr[m[tr]]))
    return out


class Side:
    """一端（design/test）的多个模型拼接。"""

    def __init__(self, ds, specs, frames_per_part, cache_path, tag, bs=192):
        self.ds, self.bs, self.tag = ds, bs, tag
        self.parts, self.cache, self.disk, self.calls = [], {}, {}, 0
        idxs = []
        for fname, idx, trm in specs:
            if frames_per_part and len(idx) > frames_per_part:
                idx = LY.spread(idx, frames_per_part)
            net = J3.JAPI(w=32, ablate="ionly", rgrid=3)
            net.refine = False
            net.load_state_dict(torch.load(os.path.join(DEST, fname), map_location="cpu"),
                                strict=False)
            net.eval()
            for p in net.parameters():
                p.requires_grad_(False)
            self.parts.append({"net": net, "idx": idx,
                               "prior": torch.from_numpy(J3.build_prior(ds, trm)),
                               "src": fname})
            idxs.append(idx)
        allidx = np.concatenate(idxs)
        self.idx = allidx
        self.sid = ds.sid[allidx]
        self.gt = ds.J[allidx]
        self.vis = ds.V[allidx] > 0
        self.usid = np.unique(self.sid)
        self.pos = {int(s): i for i, s in enumerate(self.usid)}
        self.path = cache_path
        if cache_path and os.path.exists(cache_path):
            z = np.load(cache_path, allow_pickle=True)
            for key in z.files:
                if key.startswith(tag + "|"):
                    self.disk[key[len(tag) + 1:]] = z[key].astype(np.float64)
            print("    [cache] %s 命中 %d 项" % (tag, len(self.disk)), flush=True)

    def _key(self, layout, pert):
        return ",".join(str(int(x)) for x in layout) + "|" + B.pkey(pert)

    def frame_err(self, layout, pert=None):
        key = self._key(layout, pert)
        if key in self.cache:
            return self.cache[key]
        if key in self.disk:
            self.cache[key] = self.disk[key]
            return self.cache[key]
        charged, actual, sigma = B.resolve(layout, pert)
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

    def stats(self, layout, pert=None):
        fe = self.frame_err(layout, pert)
        ps = np.full(len(self.usid), np.nan)
        for s in self.usid:
            m = self.sid == s
            ps[self.pos[int(s)]] = np.nanmean(fe[m])
        ok = ~np.isnan(ps)
        return {"err": float(np.nanmean(fe)), "q90": float(np.percentile(ps[ok], 90)),
                "worst": float(np.nanmax(ps)), "per_sub": ps}

    def flush(self):
        if not self.path:
            return
        z = {self.tag + "|" + k: np.asarray(v, np.float32) for k, v in self.cache.items()}
        for k, v in self.disk.items():
            kk = self.tag + "|" + k
            if kk not in z:
                z[kk] = np.asarray(v, np.float32)
        tmp = self.path + ".tmp.npz"
        np.savez_compressed(tmp, **z)
        os.replace(tmp, self.path)
        print("    [cache] 写入 %d 项" % len(z), flush=True)


def make_sides(F, threads=3, test_frames=2000, inner_frames=500):
    """返回 (design_side, test_side, meta)。design=严格嵌套，test=本折模型。"""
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
              for j, (itr, ite) in enumerate(inner_groups(ds, F))]
    tspecs = [("JAPI3_rep_m_f%d.pt" % F, te, tr)]
    dp = os.path.join(DEST, "D69_f%d.npz" % F)
    tp = os.path.join(DEST, "T69_f%d.npz" % F)
    dside = Side(ds, dspecs, inner_frames, dp, tag="d%d" % inner_frames)
    tside = Side(ds, tspecs, test_frames, tp, tag="t%d" % test_frames)
    meta = {"n_design_frames": int(len(dside.idx)), "n_design_subj": int(len(dside.usid)),
            "n_test_frames": int(len(tside.idx)), "n_test_subj": int(len(tside.usid)),
            "meanE": meanE}
    return ds, tr, te, dside, tside, meta

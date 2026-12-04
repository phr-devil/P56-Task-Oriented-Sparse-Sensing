# -*- coding: utf-8 -*-
r"""R71 · 共用库：四类扰动原语 + 确定性共同子集。

R70 的两处口径需要在本轮修正：

1. **子集必须是确定性规则，不是逐候选随机抽样**。R70 的 `PART70`/`PART2` 用
   `default_rng(500+F*31+k+ci)`（含候选号 ci）逐个候选抽子集，因此"移哪些区"
   在候选之间是随机的 —— §2.3 已证明 m<=6 时两次子集抽样的 ρ 只有 0.09-0.15，
   即**子集差异本身就是一个与候选无关的噪声源**。本轮改为由布局结构确定的规则
   （`alt`/`blk`/`tail`），对所有候选是同一个**规则**，子集噪声被消掉。

2. **"移动"不等于"失效"**。真实贴片脱落是**丢失读数**，不是把区搬到隔壁。
   R70 的 `sshift` 只覆盖"移动"；本轮补 `dropm`（整子集丢失）与 `mshift`
   （逐区独立位移，可构造零均值纯形变）。

四类扰动（任务 2 要求严格区分）：
  W  whole    `("shift", dr, dc)`     整布局同向位移 —— 共模，相对几何不变
  P  partial  `("sshift", S, dr, dc)` S 内同向位移  —— 差模，相对几何被破坏
  Z  zeromean `("mshift", pairs)`     逐区独立位移，净位移 = 0 —— 纯形变
  F  failure  `("dropm", S, mode)`    子集区丢失读数 —— 真实传感器/贴片失效
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r70_lib as X              # noqa: E402  复用 Side70 / make_sides70

DEST = X.DEST
NRG, NR, NC = X.NRG, X.NR, X.NC


# ---------------------------------------------------------------- 原语
def resolve71(layout, pert):
    """返回 (charged, actual, sigma, audit)。audit 记录越界丢弃数（R70 规则 25 的纪律）。"""
    lay = [int(r) for r in layout]
    if pert is None:
        return lay, list(lay), 0.0, {"dropped": 0, "kind": "nom"}

    kind = pert[0]
    if kind == "mshift":
        pairs = pert[1]
        d = {int(r): (int(dr), int(dc)) for r, dr, dc in pairs}
        actual, dropped = [], 0
        for r in lay:
            if r in d:
                i, j = divmod(r, NC)
                dr, dc = d[r]
                i2, j2 = i + dr, j + dc
                if 0 <= i2 < NR and 0 <= j2 < NC:
                    actual.append(i2 * NC + j2)
                else:
                    dropped += 1
            else:
                actual.append(r)
        return lay, actual, 0.0, {"dropped": dropped, "kind": "zeromean"}

    if kind == "dropm":
        S = set(int(r) for r in pert[1])
        mode = pert[2] if len(pert) > 2 else "hidden"
        rest = [r for r in lay if r not in S]
        charged = rest if mode == "known" else lay
        return charged, rest, 0.0, {"dropped": 0, "kind": "failure", "mode": mode}

    charged, actual, sigma = X.resolve70(layout, pert)
    return charged, actual, sigma, {"dropped": 0, "kind": kind}


def pkey71(pert):
    if pert is None:
        return "nom"
    kind = pert[0]
    if kind == "mshift":
        pairs = sorted((int(r), int(dr), int(dc)) for r, dr, dc in pert[1])
        tag = str(pert[2]) if len(pert) > 2 else "zm"
        return tag + "-".join("%d%+d%+d" % p for p in pairs)
    if kind == "dropm":
        S = sorted(int(r) for r in pert[1])
        mode = pert[2] if len(pert) > 2 else "hidden"
        return "dm%s_%s" % ("-".join(str(x) for x in S), mode)
    return X.pkey70(pert)


class Side71(X.Side70):
    """`frame_err` 是 `Side70.frame_err` 的逐行拷贝，只把原语换成 `resolve71`。

    故意不用 monkey-patch：R70 已证明"隐式替换"会让缓存键与实现脱钩（规则 26）。
    拷贝的代价是代码重复，收益是"看得见的等价"。
    """

    def __init__(self, *a, **kw):
        super(Side71, self).__init__(*a, **kw)
        self.audit = {}

    def _key(self, layout, pert):
        return ",".join(str(int(x)) for x in layout) + "|" + pkey71(pert)

    def frame_err(self, layout, pert=None):
        import torch
        import r55_sparse as SP

        key = self._key(layout, pert)
        if key in self.cache:
            return self.cache[key]
        if key in self.disk:
            self.cache[key] = self.disk[key]
            return self.cache[key]

        charged, actual, sigma, audit = resolve71(layout, pert)
        self.audit[key] = audit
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
                    P = pr.cpu().numpy().astype(np.float64) * X.DIAG
                    E = np.linalg.norm(P - gt[sl], axis=-1)
                    V = vis[sl]
                    out.append(np.array([np.nanmean(E[j][V[j]]) if V[j].any() else np.nan
                                         for j in range(m)]))
        fe = np.concatenate(out)
        self.calls += 1
        self.cache[key] = fe
        return fe

    def drop_audit(self):
        return dict(self.audit)


def make_sides71(F, threads=3, test_frames=2000, inner_frames=400, tag=None):
    """与 make_sides70 同构，只是返回 Side71。"""
    import torch
    import r56_lib as L
    import r55_sparse as SP
    import r69_lib as K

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
    dside = Side71(ds, dspecs, inner_frames, dp, tag="d%d" % inner_frames)
    tside = Side71(ds, tspecs, test_frames, tp, tag="t%d" % test_frames)
    meta = {"n_design_frames": int(len(dside.idx)), "n_design_subj": int(len(dside.usid)),
            "n_test_frames": int(len(tside.idx)), "n_test_subj": int(len(tside.usid)),
            "meanE": meanE, "tr": tr, "te": te}
    return ds, tr, te, dside, tside, meta


# ---------------------------------------------------------------- 确定性共同子集
def ordered(lay):
    """按行优先（自上而下）排序后的区号序列。所有规则都在这个序上定义，
    因此对每个候选是同一个**规则**，而不是同一次随机抽样。"""
    return [int(lay[i]) for i in np.argsort([divmod(int(r), NC)[0] for r in lay], kind="stable")]


def subset_rule(lay, rule="alt", frac=0.5):
    """rule ∈ alt(交替) / blk(前段) / tail(后段) / col(偶列优先)。

    返回按行序稳定、大小 = ceil(k*frac)（k<=2 时取 1）。
    """
    o = ordered(lay)
    k = len(o)
    m = max(1, int(np.ceil(k * frac))) if k > 1 else 1
    if rule == "alt":
        S = [o[i] for i in range(0, k, 2)][:m]
    elif rule == "blk":
        S = o[:m]
    elif rule == "tail":
        S = o[-m:]
    elif rule == "col":
        ev = [r for r in o if divmod(r, NC)[1] % 2 == 0]
        od = [r for r in o if divmod(r, NC)[1] % 2 == 1]
        S = (ev + od)[:m]
    else:
        raise ValueError(rule)
    return sorted(int(x) for x in S)


def zero_mean_pairs(lay, rule="alt", frac=0.5):
    """在 S 内构造净位移为 0 的逐区位移：上下**等数**配对。

    与 partial 的区别：partial 是 S 内**全同向**（净平移 non-zero，布局被整体推动一段），
    zeromean 是 S 内**正负抵消**（净平移 = 0，只有形变）。物理上对应随机装配误差，
    而不是系统性滑移。

    只取内部行（1..NR-2）的区，避免边界越界被静默丢弃（R70 规则 25）。
    """
    S = subset_rule(lay, rule, frac)
    mv = [r for r in S if 1 <= divmod(int(r), NC)[0] <= NR - 2]
    m = len(mv) - (len(mv) % 2)
    if m < 2:
        return []
    h = m // 2
    up, dn = mv[:h], mv[h:2 * h]
    return [(r, -1, 0) for r in up] + [(r, 1, 0) for r in dn]


def valid_zeromean(lay, rule="alt", frac=0.5):
    """越界审计：返回 (pairs, n_dropped)。R70 规则 25：越界是丢区，必须显式计数。"""
    pairs = zero_mean_pairs(lay, rule, frac)
    bad = 0
    for r, dr, dc in pairs:
        i, j = divmod(int(r), NC)
        if not (0 <= i + dr < NR and 0 <= j + dc < NC):
            bad += 1
    return pairs, bad


# ---------------------------------------------------------------- 工件加载
import json as _json  # noqa: E402


def jl(p):
    with open(p, encoding="utf-8") as f:
        return _json.load(f)


def load_fin(F, dest=None):
    """读 FIN71 并把「越界丢区」的条件置为缺失。

    R70 规则 25：`shift`/`mshift` 越界是**静默丢区**，不是位移。若某条件在计算时
    丢弃过区，它的损伤被系统性低估，不能与干净条件并列 → 一律置 None（剔除）。
    """
    d = jl(os.path.join(dest or DEST, "FIN71_f%d.json" % F))
    bad = set(k for k, v in d.get("audit", {}).get("test", {}).items()
              if v.get("dropped", 0) > 0)
    n_bad = 0
    for r in d["rows"]:
        pre = ",".join(str(int(x)) for x in r["layout"]) + "|"
        for key in list(r["T"]):
            if pre + key in bad:
                r["T"][key]["err"] = None
                r["T"][key]["per_sub"] = [None] * len(r["T"][key]["per_sub"])
                r["T"][key]["flag"] = "dropped>0"
                n_bad += 1
    d["n_dropped_conds"] = n_bad
    return d


def load_pert(F, dest=None):
    d = jl(os.path.join(dest or DEST, "PERT71_f%d.json" % F))
    return d

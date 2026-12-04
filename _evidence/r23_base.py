"""R23B：同窗、同预算（18 点/帧）下的强基线判别（R23-3）。

全部变体共用：W = n−120、LOSO 22 折、训练侧选点与调参、M4a/M2/M3、受试者配对。
读预算由 r23_lib.run() 硬约束（超预算抛错，逐帧计数随结果返回）。

基线谱系（忠实度如实标注，见 FIDELITY）：
  r1_affine        每区 1 点 + 逐区仿射 = R21F/R22 的参照（无记忆）
  ridge_t          同 18 点，跨区全矩阵岭回归（R19 B3 家族），仅当前帧
  ridge_hist       同 18 点 + 1/2 阶滞后 + EWMA（历史强基线；只增加记忆，不增加读数）
  grid_ridge_t     空间格点 18 点 + 学习型线性重建（ACTS/LACS 的"均匀设计+学习重建"骨架）
  grid_ridge_hist  同上 + 历史
  static_b9        9 区×2 点，按先验 b 选，固定（= R22 自锁端点）
  static_bsigma9   9 区×2 点，按 b+0.5σ 选，固定（UCB 首帧布局的静态版）
  static_q90_9     9 区×2 点，按训练侧 q90 选，固定（R22 `_tail`，已对上 R22 的 0.1502）
  dyn_ucb9         R22 的 UCB（每帧重选）
  sigma_age9       静态 σ × 老化项（TARA 的 w=1 特例）
  rr_regions9      9 区在 18 区上循环（无信息轮询，同 18 点）
  rand_regions9    每帧随机 9 区（纯探索，3 seed 平均）
  acts_proxy       空间格点均匀采样 + 齐性插补 + 比率校准（弱化代理）
  lacs_proxy       粗到细：6 区各 1 点 → 前 2 区的 6 个空间中心点（近似基线）

FIDELITY 说明哪些是忠实复现、哪些是代理，避免把弱化代理称作原算法。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r23_lib as L          # noqa: E402

LANES = (1e-4, 1e-3, 1e-2, 1e-1)


# ------------------------------------------------------------------ 岭回归
def ewma(x, alpha):
    from scipy.signal import lfilter
    return lfilter([alpha], [1.0, -(1.0 - alpha)], x, axis=1)


def build_feats(x, lags, alpha):
    W = x.shape[1]
    if lags == 0:
        return x
    blocks = [x[:, lags:]]
    for lg in range(1, lags + 1):
        blocks.append(x[:, lags - lg: W - lg])
    blocks.append(ewma(x, alpha)[:, lags:])
    return np.vstack(blocks)


def subj_moments(X, Rt, nodes, lags, alpha):
    Phi = build_feats(X[nodes, :].astype(np.float64), lags, alpha).T
    Y = Rt[:, lags:].T
    return Phi.T @ Phi, Phi.T @ Y, Phi.sum(0), Y.sum(0), Phi.shape[0]


def ridge_fit(G, C, sphi, sy, n, lam):
    mphi = sphi / n
    my = sy / n
    Gc = G - n * np.outer(mphi, mphi)
    Cc = C - n * np.outer(mphi, my)
    return np.linalg.solve(Gc + lam * np.eye(G.shape[0]), Cc), mphi, my


def ridge_predict(X, nodes, lags, alpha, Wc, mphi, my):
    Phi = build_feats(X[nodes, :].astype(np.float64), lags, alpha).T
    return Phi @ Wc + my, lags


def ridge_variant(recs, nodes, lags, alpha, ns, s, prior):
    """内层 2 折选 λ（只用训练受试者）→ 全训练重拟合 → 测试受试者评分。"""
    per_sub = {}
    for t in range(ns):
        if t == s:
            continue
        d = L.subject_data()[t]
        acc = None
        for jj, X in sorted(d.items()):
            g = subj_moments(X, L.mass_data()[t][jj], nodes, lags, alpha)
            if acc is None:
                acc = list(g)
            else:
                acc[0] = acc[0] + g[0]; acc[1] = acc[1] + g[1]
                acc[2] = acc[2] + g[2]; acc[3] = acc[3] + g[3]; acc[4] += g[4]
        per_sub[t] = acc
    keys = sorted(per_sub)
    half = [keys[0::2], keys[1::2]]

    def merge(sel):
        G = sum(per_sub[t][0] for t in sel)
        C = sum(per_sub[t][1] for t in sel)
        sp = sum(per_sub[t][2] for t in sel)
        sy = sum(per_sub[t][3] for t in sel)
        n = sum(per_sub[t][4] for t in sel)
        return G, C, sp, sy, n

    best = None
    for lam_rel in LANES:
        sc = []
        for i in range(2):
            fitk, evk = half[1 - i], half[i]
            G, C, sp, sy, n = merge(fitk)
            mphi = sp / n
            lam = lam_rel * float(np.trace(G - n * np.outer(mphi, mphi)) / G.shape[0])
            Wc, mphi, my = ridge_fit(G, C, sp, sy, n, lam)
            Rt_by, Rh_by = {}, {}
            for t in evk:
                for jj, X in sorted(L.subject_data()[t].items()):
                    Rt = L.mass_data()[t][jj]
                    pred, lg = ridge_predict(X, nodes, lags, alpha, Wc, mphi, my)
                    Rh = np.repeat(prior[:, None], Rt.shape[1], axis=1)
                    Rh[:, lg:] = np.maximum(pred.T, 0.0)
                    Rt_by[t * 100 + jj] = Rt; Rh_by[t * 100 + jj] = Rh
            sc.append(L._score(Rt_by, Rh_by)["M4a"])
        v = float(np.nanmean(sc))
        if best is None or v < best[1]:
            best = (lam_rel, v)
    G, C, sp, sy, n = merge(keys)
    mphi = sp / n
    lam = best[0] * float(np.trace(G - n * np.outer(mphi, mphi)) / G.shape[0])
    Wc, mphi, my = ridge_fit(G, C, sp, sy, n, lam)
    Rt_by, Rh_by = {}, {}
    for j, Rt, X in recs:
        pred, lg = ridge_predict(X, nodes, lags, alpha, Wc, mphi, my)
        Rh = np.repeat(prior[:, None], Rt.shape[1], axis=1)
        Rh[:, lg:] = np.maximum(pred.T, 0.0)
        Rt_by[j] = Rt; Rh_by[j] = Rh
    res = L._score(Rt_by, Rh_by)
    res["lam_rel"] = best[0]
    res["max_nodes_per_frame"] = len(nodes)
    return res


# ------------------------------------------------------------------ 空间格点
def lattice_nodes(rc, k=18):
    """在 29×25 网格上取 k 个近似均匀的格点（3 行 × 6 列 → 18）。"""
    rmin, rmax = rc[:, 0].min(), rc[:, 0].max()
    cmin, cmax = rc[:, 1].min(), rc[:, 1].max()
    nr = 3
    nc = int(np.ceil(k / nr))
    tg = [(r, c) for r in np.linspace(rmin, rmax, nr) for c in np.linspace(cmin, cmax, nc)]
    sel, used = [], set()
    for (tr, tc) in tg:
        d = (rc[:, 0] - tr) ** 2 + (rc[:, 1] - tc) ** 2
        for k in np.argsort(d):
            if int(k) not in used:
                sel.append(int(k)); used.add(int(k)); break
    return np.array(sorted(sel))


# ------------------------------------------------------------------ ACTS 代理
class ActsProxy(L.Plan):
    """空间格点均匀采样 + 齐性插补（区内取样均值外推）+ 训练侧比率校准。

    与 ACTS 的共同点：均匀空间子采样 + 从稀疏读数重建整场。
    差异（必须声明）：无学习型过完备字典、无稀疏恢复、无速率控制回路 ⇒ 弱化代理。
    """

    def __init__(self, sample, Wmat, ncell, scale, prior):
        self.sample, self.Wm, self.ncell, self.scale, self.prior = sample, Wmat, ncell, scale, prior

    def init(self, W):
        return {"Rh": np.repeat(self.prior[:, None], W, axis=1)}

    def select(self, st, t):
        return [(-1, self.sample)]

    def update(self, st, t, nodes, obs):
        st["Rh"][:, t] = np.maximum(self.scale * (self.ncell * (self.Wm @ obs)), 0.0)

    def decode(self, st, t):
        return st["Rh"][:, t]


def acts_setup(tot, region_pos, rc, prior):
    reg, loc = L.loc_in_region()
    sample = lattice_nodes(rc, 18)
    ts = rc[sample]
    assign = np.argmin(((rc[:, None, :] - ts[None, :, :]) ** 2).sum(-1), axis=1)
    cnt = np.zeros(18, dtype=float)
    for p in range(rc.shape[0]):
        cnt[reg[p]] += 1
    hit = np.zeros((18, sample.size))
    for p in range(rc.shape[0]):
        hit[reg[p], assign[p]] += 1
    Wm = np.zeros((18, sample.size))
    for r in range(18):
        s_ = hit[r].sum()
        Wm[r] = hit[r] / s_ if s_ > 0 else np.full(sample.size, 1.0 / sample.size)
    N = tot["N"]
    mean_x = np.array([tot["Sx"][reg[p]][loc[p]] / N for p in sample])
    interp_mean = cnt * (Wm @ mean_x)
    y_mean = tot["Sy"] / N
    scale = np.where(interp_mean > 1e-9, y_mean / np.maximum(interp_mean, 1e-9), 0.0)
    return sample, Wm, cnt, scale


# ------------------------------------------------------------------ LACS 代理
class LacsProxy(L.Plan):
    """粗到细：先读 6 个先验最大的区各 1 点；再按解码值取前 2 区，各读 6 个空间中心点。

    与 LACS/ReLACS 的共同点：固定预算下的顺序选择 + 快速搜索后局部细化。
    差异：采样规则手写而非学习；重建是逐区仿射而非稀疏重建网络 ⇒ 近似基线。
    """

    def __init__(self, s1_regions, top1, center, a1, b1, a6, b6, prior):
        self.s1r, self.top1, self.center = s1_regions, top1, center
        self.a1, self.b1, self.a6, self.b6, self.prior = a1, b1, a6, b6, prior

    def init(self, W):
        return {"Rh": np.repeat(self.prior[:, None], W, axis=1), "top2": [], "s1": {}}

    def select(self, st, t):
        return [(int(r), self.top1[int(r)]) for r in self.s1r]

    def update(self, st, t, nodes, obs):
        val = {int(r): float(o) for (r, _a), o in zip(nodes, obs)}
        tmp = {r: max(self.a1[r] * v + self.b1[r], 0.0) for r, v in val.items()}
        st["top2"] = sorted(tmp, key=lambda r: -tmp[r])[:2]
        st["s1"] = val

    def select2(self, st, t):
        return [(int(r), self.center[int(r)]) for r in st["top2"]]

    def update2(self, st, t, nodes2, obs2):
        Rh = st["Rh"]
        for r, v in st["s1"].items():
            if r in st["top2"]:
                continue
            Rh[r, t] = max(self.a1[r] * v + self.b1[r], 0.0)
        for (r, _a), o in zip(nodes2, obs2):
            s = float(np.sum(o))
            Rh[int(r), t] = max(self.a6[int(r)] * s + self.b6[int(r)], 0.0)

    def decode(self, st, t):
        return st["Rh"][:, t]


def run_two_stage(recs, inner, budget=18, tag=""):
    Rt_by, Rh_by = {}, {}
    mx = 0
    for j, Rt, X in recs:
        W = Rt.shape[1]
        st = inner.init(W)
        Rh = st["Rh"]
        for t in range(W):
            n1 = inner.select(st, t)
            a1 = np.concatenate([np.asarray(v, int) for _r, v in n1])
            inner.update(st, t, n1, X[a1, t].astype(np.float64))
            n2 = inner.select2(st, t)
            a2 = (np.concatenate([np.asarray(v, int) for _r, v in n2])
                  if n2 else np.zeros(0, int))
            if a1.size + a2.size > budget:
                raise RuntimeError(f"{tag}: {a1.size}+{a2.size} > {budget}")
            mx = max(mx, a1.size + a2.size)
            inner.update2(st, t, n2, X[a2, t].astype(np.float64) if a2.size else np.zeros(0))
            Rh[:, t] = inner.decode(st, t)
        Rt_by[j] = Rt; Rh_by[j] = Rh
    res = L._score(Rt_by, Rh_by)
    res["max_nodes_per_frame"] = mx
    return res


# ------------------------------------------------------------------ 主流程
def main() -> int:
    t0 = time.time()
    act, region_pos, ns, na, rc = L.geom()
    _ = L.mass_data()
    print(f"[0] 读库+区域质量 {time.time()-t0:.0f}s", flush=True)
    stats = [L.accum_subject(s, act, region_pos) for s in range(ns)]
    print(f"[1] 充分统计量 {time.time()-t0:.0f}s", flush=True)

    rows = {}

    def rec(name, val):
        rows.setdefault(name, []).append(val)

    NF = int(os.environ.get("R23_FOLDS", ns))
    for s in range(min(ns, NF)):
        tot = L.merge([stats[t] for t in range(ns) if t != s])
        recs = L.recs_cached(s, region_pos)
        h, sd = L.region_stats(tot)
        n1 = L.top_nodes(tot, region_pos, 1)
        n2 = L.top_nodes(tot, region_pos, 2)
        a1, b1 = L.fit_affine_subset(tot, region_pos, n1)
        a2, b2 = L.fit_affine_subset(tot, region_pos, n2)
        pr1 = b1.copy()          # k=1 解码器的截距（region1 族的先验）
        pr9 = b2.copy()          # k=2 解码器的截距（9 区族的先验，与 R22 逐字一致）
        top1 = np.array([n1[r][0] for r in range(18)])

        # 0) 无记忆参照
        rec("r1_affine", L.run(recs, L.AllRegions(n1, a1, b1), tag="r1"))

        # 1) 岭回归族（同 18 点，同预算；历史不额外读数）
        lat = lattice_nodes(rc, 18)
        rec("ridge_t", ridge_variant(recs, top1, 0, 0.3, ns, s, pr1))
        rec("ridge_hist", ridge_variant(recs, top1, 2, 0.3, ns, s, pr1))
        rec("grid_ridge_t", ridge_variant(recs, lat, 0, 0.3, ns, s, pr1))
        rec("grid_ridge_hist", ridge_variant(recs, lat, 2, 0.3, ns, s, pr1))

        # 2) 静态 9 区×2 点（三种选法）
        for tag, idx in (("static_b9", np.argsort(-pr9)),
                         ("static_bsigma9", np.argsort(-(pr9 + 0.5 * sd))),
                         ("static_q90_9", np.argsort(-L.tail_weights(tot, region_pos, 0.90)))):
            sub9 = {int(r): n2[r] for r in idx[:9]}
            aa, bb = L.fit_affine_subset(tot, region_pos, sub9)
            rec(tag, L.run(recs, L.StaticRegion(sub9, aa, bb), tag=tag))

        # 3) 动态
        rec("dyn_ucb9", L.run(recs, L.FocusDynamic(n2, a2, b2, 9, sd, pr9,
                                                   mode="ucb", beta=0.5, memory=False), tag="ucb9"))
        rec("sigma_age9", L.run(recs, L.FocusDynamic(n2, a2, b2, 9, sd, pr9,
                                                     mode="sigma", age_tau=60.0, memory=False),
                                tag="sigma_age9"))
        rec("rr_regions9", L.run(recs, L.FocusDynamic(n2, a2, b2, 9, sd, pr9,
                                                      mode="rrall"), tag="rr9"))
        for seed in (11, 23, 37):
            rec("rand_regions9", L.run(recs, L.FocusDynamic(n2, a2, b2, 9, sd, pr9,
                                                            mode="rand",
                                                            rng=np.random.default_rng(seed)), tag="rand9"))

        # 4) ACTS / LACS 代理
        sample, Wm, ncell, scale = acts_setup(tot, region_pos, rc, pr1)
        rec("acts_proxy", L.run(recs, ActsProxy(sample, Wm, ncell, scale, pr1), tag="acts"))

        s1r = np.argsort(-pr1)[:6]
        center = {}
        for r, idx_r in enumerate(region_pos):
            cells = rc[idx_r]
            ctr = cells.mean(0)
            order = np.argsort(((cells - ctr) ** 2).sum(1))
            center[r] = np.asarray(idx_r)[order[:6]]
        ac, bc = L.fit_affine_subset(tot, region_pos, {r: center[r] for r in range(18)})
        rec("lacs_proxy", run_two_stage(recs, LacsProxy(s1r, n1, center, a1, b1, ac, bc, pr1),
                                        tag="lacs"))

        print(f"  [fold {s:2d}] r1={rows['r1_affine'][-1]['M4a']:.4f} "
              f"rt={rows['ridge_t'][-1]['M4a']:.4f} rh={rows['ridge_hist'][-1]['M4a']:.4f} "
              f"gt={rows['grid_ridge_t'][-1]['M4a']:.4f} "
              f"sB={rows['static_b9'][-1]['M4a']:.4f} sBs={rows['static_bsigma9'][-1]['M4a']:.4f} "
              f"ucb={rows['dyn_ucb9'][-1]['M4a']:.4f} acts={rows['acts_proxy'][-1]['M4a']:.4f} "
              f"{time.time()-t0:.0f}s", flush=True)

    agg = {}
    NFu = len(rows["r1_affine"])
    for name, lst in rows.items():
        keys = ("M4a", "M2", "M3")
        if name == "rand_regions9":
            d = {}
            for k in keys:
                v = np.array([r[k] for r in lst], float).reshape(NFu, -1).mean(1)
                d[k] = float(np.nanmean(v))
            d["per_fold"] = np.array([r["M4a"] for r in lst], float).reshape(NFu, -1).mean(1).tolist()
        else:
            d = {k: float(np.nanmean([r[k] for r in lst])) for k in keys}
            d["per_fold"] = [float(r["M4a"]) for r in lst]
        d["se"] = (float(np.std(d["per_fold"], ddof=1) / np.sqrt(len(d["per_fold"])))
                   if NFu > 1 else float("nan"))
        d["max_nodes_per_frame"] = int(max(r.get("max_nodes_per_frame", 18) for r in lst))
        if "lam_rel" in lst[0]:
            d["lam_rel_mean"] = float(np.mean([r["lam_rel"] for r in lst]))
        agg[name] = d

    bf = np.asarray(agg["r1_affine"]["per_fold"], float)

    def paired(name):
        v = np.asarray(agg[name]["per_fold"], float)
        dd = bf - v
        t = float(dd.mean() / (dd.std(ddof=1) / np.sqrt(dd.size))) if dd.size > 1 else float("nan")
        return {"delta_vs_r1": float(dd.mean()), "t": t,
                "win_folds": int((dd > 0).sum()), "n": int(dd.size),
                "rel_vs_r1": float(dd.mean() / bf.mean())}

    for name in agg:
        agg[name]["paired"] = paired(name)

    order = sorted(agg, key=lambda k: agg[k]["M4a"])
    print("\n" + f"{'variant':18s} {'M4a':>7s} {'SE':>6s} {'M2':>7s} {'M3':>7s} "
          f"{'Δvs r1':>8s} {'rel':>7s} {'t':>7s} {'win':>5s} {'nodes':>6s}")
    print("-" * 100)
    for k in order:
        a = agg[k]; p = a["paired"]
        print(f"{k:18s} {a['M4a']:7.4f} {a['se']:6.4f} {a['M2']:7.4f} {a['M3']:7.4f} "
              f"{p['delta_vs_r1']:+8.4f} {100*p['rel_vs_r1']:+6.1f}% {p['t']:7.2f} "
              f"{p['win_folds']:5d} {a['max_nodes_per_frame']:6d}")

    FIDELITY = {
        "r1_affine": "REFERENCE（R21F/R22 静态参照，无记忆）",
        "ridge_t": "FAITHFUL（跨区全矩阵岭回归，R19 B3 家族；仅当前帧）",
        "ridge_hist": "FAITHFUL（同 18 点 + 滞后 + EWMA；只增加记忆，不增加读数）",
        "grid_ridge_t": "FAITHFUL（空间均匀 18 点 + 学习型线性重建 = ACTS/LACS 骨架，缺字典/深度重建）",
        "grid_ridge_hist": "FAITHFUL（同上 + 历史）",
        "static_b9": "FAITHFUL（R22 自锁端点）",
        "static_bsigma9": "FAITHFUL（UCB 首帧布局的静态版）",
        "static_q90_9": "FAITHFUL（R22 `_tail`）",
        "dyn_ucb9": "FAITHFUL（R22 逐字复现）",
        "sigma_age9": "NEW（σ×老化，TARA 的 w=1 特例）",
        "rr_regions9": "FAITHFUL（无信息轮询，同 18 点）",
        "rand_regions9": "FAITHFUL（纯随机探索，3 seed 平均）",
        "acts_proxy": "WEAKER_PROXY（均匀空间子采样+齐性插补+比率校准；缺学习字典与稀疏恢复，不作原算法）",
        "lacs_proxy": "APPROXIMATE_PROXY（粗到细+中心细化；采样规则手写、重建为逐区仿射，不作原算法）",
    }
    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "budget": "P（物理节点，每帧恒 ≤18 个 sensel）", "window": "W = n−120",
           "cv": "LOSO 22", "folds": NFu, "variants": agg, "fidelity": FIDELITY,
           "lanes": list(LANES), "runtime_s": round(time.time() - t0, 1)}
    Path(HERE / "R23B_BASE.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\n[done] {time.time()-t0:.0f}s -> R23B_BASE.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

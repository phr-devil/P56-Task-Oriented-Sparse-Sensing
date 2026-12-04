"""R22 / R22A：MDE-R21-1（区域聚焦读点分配）+ 预算模型分离 + 精确误差分解。

背景（R21 结论）：
  R21F 显示"逐区一个固定代表点"这一约束本身贡献了约一半误差（0.1534 → 0.0760），
  但那个 50.4% **不是**严格分解、也**不是**理论上限：peak_lag1 要在 361 点上取 argmax
  才能决定读哪 18 个，与 K=18 物理节点预算冲突。R22 换成可交付口径。

三种预算模型（R22 核心方法学区分，全文不混用）：
  P（物理节点）：至多 K 个 sensel 被连接/可读，读一个点花一个节点。
  R（读出通道）：至多 K 个通道，每通道可对任意节点子集模拟求和。
  C（通信）：至多 K 路/帧传输量。
  ⇒ R 模型下 18 通道 = 18 区精确和 ⇒ M4a ≡ 0，问题退化。
    故**所有性能结论必须在 P 下陈述**。脚本 0 段把这个恒等式打印出来。

族 A（区域聚焦）：每帧读 18 点；活跃区集合 A（|A| = m），每区 18/m 点。m=18 退化为 region1。
族 B（邻域扩展）在 D1 上不可实现：已检验 19×19 行主序假设，18 个区在该网格下**均不连通**
  （连通分量 1–8 个），故 sensel 索引与空间位置无可用对应；区内"分散"只能由数据二阶矩定义。

严格因果：帧 t 的 A(t) 只能由**已读到的**帧 t−1 读数决定。非活跃区在 t−1 未被读，其得分未知，
于是候选得分 = {活跃区：当帧解码值} ∪ {非活跃区：训练侧先验 b_r}。
估计器对未读区一律取 b_r（两族同规则，避免"记忆"优势混入聚焦效应），
另设 ``_mem`` 变体用最后已知读数估计，作为记忆增益的附加报告。

判据（R21 预声明，原样沿用）：
  F1 最优 m 的 M4a ≥ base（region1+仿射）→ 终止
  F2 相对改善 < 5% → 终止
  F3 与"随机分配同预算 18 点"差距 < 3% → 退化为平凡结论
  F4 仅 m=18 最优 → 与 R21B 有效区数矛盾，复查 R21B

只读；不写 56-data；不改生产代码。
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "p_b"))

import exp_core as EC          # noqa: E402
import protocol as P           # noqa: E402
import r19_a0 as A0            # noqa: E402

DMAX = 120
MIN_WIN = 60
BIN_EDGES = np.linspace(-3.0, 3.0, 61)
NBIN = BIN_EDGES.size - 1


def q_region(tot, q=0.90):
    """训练侧经验分位数（按 log10(1+mass) 直方图合并，跨受试者可精确相加）。"""
    out = np.zeros(18)
    for r in range(18):
        c = tot["H"][r]
        if c.sum() <= 0:
            continue
        cs = np.cumsum(c) / c.sum()
        i = int(np.searchsorted(cs, q))
        i = min(i, NBIN - 1)
        out[r] = 10.0 ** (0.5 * (BIN_EDGES[i] + BIN_EDGES[i + 1])) - 1.0
    return out
K = int(P.K_BUDGET)            # 18


# ------------------------------------------------------------------ 充分统计量
def accum_subject(s, act, region_pos):
    st = {"Sx": [None] * 18, "Sxy": [None] * 18, "Sxx": [None] * 18,
          "Sy": np.zeros(18), "Syy": np.zeros(18), "N": 0.0,
          "H": np.zeros((18, NBIN))}
    for j, xa, _ in EC.iter_subject(s, act):
        n = xa.shape[1]
        W = n - DMAX
        if W < MIN_WIN:
            continue
        Rt = P.region_mass(xa, region_pos)[:, :W]
        X = np.maximum(xa, 0.0).astype(np.float64)[:, :W]
        st["N"] += W
        lg = np.log10(1.0 + Rt)
        for r in range(18):
            c_, _e = np.histogram(lg[r], bins=BIN_EDGES)
            st["H"][r] += c_
        st["Sy"] += Rt.sum(axis=1)
        st["Syy"] += (Rt * Rt).sum(axis=1)
        for r, idx in enumerate(region_pos):
            Xr = X[idx, :]
            c = Xr.sum(axis=1)
            xy = Xr @ Rt[r]
            G = Xr @ Xr.T
            if st["Sxx"][r] is None:
                st["Sx"][r], st["Sxy"][r], st["Sxx"][r] = c, xy, G
            else:
                st["Sx"][r] += c; st["Sxy"][r] += xy; st["Sxx"][r] += G
    return st


def merge(stats):
    out = {"Sx": [None] * 18, "Sxy": [None] * 18, "Sxx": [None] * 18,
           "Sy": np.zeros(18), "Syy": np.zeros(18), "N": 0.0,
           "H": np.zeros((18, NBIN))}
    for st in stats:
        out["N"] += st["N"]; out["Sy"] += st["Sy"]; out["Syy"] += st["Syy"]
        out["H"] += st["H"]
        for r in range(18):
            if st["Sxx"][r] is None:
                continue
            if out["Sxx"][r] is None:
                out["Sx"][r] = st["Sx"][r].copy()
                out["Sxy"][r] = st["Sxy"][r].copy()
                out["Sxx"][r] = st["Sxx"][r].copy()
            else:
                out["Sx"][r] += st["Sx"][r]
                out["Sxy"][r] += st["Sxy"][r]
                out["Sxx"][r] += st["Sxx"][r]
    return out


def fit_affine(tot, region_pos, k, nodes=None):
    """每区 y_r ≈ a_r·(k 个节点的和) + b_r，训练侧最小二乘（含截距）。"""
    N = tot["N"]
    a = np.zeros(18); b = np.zeros(18); pick = []
    for r, idx in enumerate(region_pos):
        if tot["Sxx"][r] is None:
            pick.append(np.zeros(1, int)); continue
        m = len(idx)
        kk = min(k, m)
        if nodes is None:
            order = np.argsort(-tot["Sx"][r])[:kk]
        else:
            order = np.asarray(nodes[r], dtype=int)[:kk]
        pick.append(order)
        sff = tot["Sxx"][r][np.ix_(order, order)].sum()
        sf = tot["Sx"][r][order].sum()
        sfy = tot["Sxy"][r][order].sum()
        sy = tot["Sy"][r]
        M = np.array([[sff, sf], [sf, N]], dtype=np.float64)
        v = np.array([sfy, sy], dtype=np.float64)
        try:
            sol = np.linalg.solve(M, v)
            a[r], b[r] = float(sol[0]), float(sol[1])
        except np.linalg.LinAlgError:
            a[r], b[r] = 0.0, float(sy / max(N, 1.0))
    return a, b, pick


# ------------------------------------------------------------------ 评价
def eval_policy(recs, a, b, pick, region_pos, m, mode, memory=False, mask=None,
                sd=None, beta=0.0):
    """mode: 'static' | 'dyn' | 'rand'（rand 由调用方传 mask）/ 'all'（region1 基线）

    严格顺序因果：每帧只使用 A(t−1) 中被读到的区域得分；非活跃区用先验 b_r 参与排序。
    """
    if sd is None:
        sd = np.zeros(18)
    Rt_by, Rh_by = {}, {}
    L_all, csT, csH = [], [], []
    cov_num = ali_num = cov_den = 0.0
    for j, Rt, X in recs:
        W = Rt.shape[1]
        F = np.empty((18, W))
        for r, idx in enumerate(region_pos):
            F[r] = X[idx[pick[r]], :].sum(axis=0)
        Rh = np.repeat(b[:, None], W, axis=1).copy()
        Msk = np.zeros((18, W), dtype=bool)
        last = b.copy()                      # 最后已知得分（初始=先验）
        lastread = np.zeros(18, dtype=bool)
        if mode == "static":
            if mask is not None:
                A0m = np.asarray(mask, dtype=bool).copy()
            else:
                A0m = np.zeros(18, dtype=bool)
                A0m[np.argsort(-b)[:m]] = True
            Msk[:] = A0m[:, None]
            Rh = np.where(A0m[:, None], np.maximum(a[:, None] * F + b[:, None], 0.0),
                          b[:, None])
        elif mode == "rand":
            A0m = np.asarray(mask, dtype=bool).copy()
            Msk[:] = A0m[:, None]
            Rh = np.where(A0m[:, None], np.maximum(a[:, None] * F + b[:, None], 0.0),
                          b[:, None])
        elif mode == "all":
            Msk[:] = True
            Rh = np.maximum(a[:, None] * F + b[:, None], 0.0)
        elif mode == "rr":          # 轮转探索：m−1 个聚焦 + 1 个轮询
            ptr = 0
            for t in range(W):
                cand = np.where(lastread, last, b)
                A = np.zeros(18, dtype=bool)
                A[np.argsort(-cand)[:max(m - 1, 1)]] = True
                A[ptr % 18] = True
                ptr += 1
        else:  # dyn (beta>0 时用乐观先验做 UCB 式探索)
            for t in range(W):
                cand = np.where(lastread, last, b + beta * sd)
                A = np.zeros(18, dtype=bool)
                A[np.argsort(-cand)[:m]] = True
                Msk[:, t] = A
                sc = a * F[:, t] + b
                Rh[A, t] = np.maximum(sc[A], 0.0)
                last[A] = sc[A]; lastread[A] = True
                if not memory:                # 丢出活跃集即遗忘
                    drop = lastread & ~A
                    last[drop] = b[drop]; lastread[drop] = False
        Rt_by[j] = Rt; Rh_by[j] = Rh
        cs_t, cs_h, ok = A0._cs(Rt, Rh)
        if cs_t.shape[1]:
            csT.append(cs_t); csH.append(cs_h)
            L = np.abs(cs_h - cs_t)
            L_all.append(L)
            Mv = Msk[:, ok]
            cov_num += float(np.where(~Mv, cs_t, 0.0).sum())
            ali_num += float(np.where(Mv, L, 0.0).sum())
            cov_den += float(Mv.size)
    if not Rt_by:
        return None
    out = A0.m4a_of(Rt_by, Rh_by)
    lp = np.hstack(L_all) if L_all else np.zeros((18, 1))
    m3 = float("nan")
    if csT:
        CT = np.hstack(csT); CH = np.hstack(csH)
        miss = P.key_miss(CT, CH, np.ones(18, dtype=bool))
        m3 = float(P.equal_weight_mean(miss))
    m2 = float(lp.mean())
    cv = cov_num / max(cov_den, 1.0)
    al = ali_num / max(cov_den, 1.0)
    return {"M4a": out["M4a"], "M2": m2, "M3": m3,
            "per_region": [float(v) for v in out["per_region"]],
            "cov_term": cv, "ali_term": al,
            "imp_term": m2 - cv - al}


def main() -> int:
    t0 = time.time()
    act, region_pos, ns, na = EC.load_geom()

    print("=" * 78)
    print("[0] 预算模型恒等式")
    print("  R 模型（18 读出通道，每通道 = 一个区全部节点之和）⇒ 区质量精确")
    print("     ⇒ M4a = M2 = M3 = 0。问题在 R 下退化，性能结论只能在 P 下陈述。")
    print("=" * 78, flush=True)

    print("[1] 累积充分统计量 ...", flush=True)
    stats = [accum_subject(s, act, region_pos) for s in range(ns)]
    print(f"    {time.time()-t0:.0f}s", flush=True)

    rows = {}
    for s in range(ns):
        tr = [t for t in range(ns) if t != s]
        tot = merge([stats[t] for t in tr])
        recs = []
        for j, xa, _ in EC.iter_subject(s, act):
            W = xa.shape[1] - DMAX
            if W < MIN_WIN:
                continue
            recs.append((j, P.region_mass(xa, region_pos)[:, :W],
                         np.maximum(xa, 0.0).astype(np.float64)[:, :W]))
        if not recs:
            continue
        h = tot["Sy"] / max(tot["N"], 1.0)
        sd_r = np.sqrt(np.maximum(tot["Syy"] / max(tot["N"], 1.0) - h * h, 0.0))

        def rec(name, val):
            rows.setdefault(name, []).append(val)

        a1, b1, p1 = fit_affine(tot, region_pos, 1)
        # 基线
        rec("base_region1_raw", eval_policy(recs, np.ones(18), np.zeros(18), p1,
                                            region_pos, 18, "all"))
        rec("base_region1_affine", eval_policy(recs, a1, b1, p1, region_pos, 18, "all"))

        for k in (1, 2, 3, 6):
            m = 18 // k
            a, b, pick = fit_affine(tot, region_pos, k)
            rec(f"A_stat_m{m}", eval_policy(recs, a, b, pick, region_pos, m, "static"))
            # tail 排序：按区质量的 q90 而不是均值选活跃区（检验排序准则是否重要）
            tq = q_region(tot, 0.90)
            msk_t = np.zeros(18, dtype=bool); msk_t[np.argsort(-tq)[:m]] = True
            rec(f"A_stat_m{m}_tail", eval_policy(recs, a, b, pick, region_pos, m,
                                                 "static", mask=msk_t))
            rec(f"A_dyn_m{m}", eval_policy(recs, a, b, pick, region_pos, m, "dyn"))
            rec(f"A_dyn_m{m}_mem", eval_policy(recs, a, b, pick, region_pos, m,
                                               "dyn", memory=True))
            for beta in (0.5, 1.0, 2.0):
                rec(f"A_dyn_m{m}_ucb{beta}", eval_policy(recs, a, b, pick, region_pos,
                                                         m, "dyn", sd=sd_r, beta=beta))
            if m >= 3:
                rec(f"A_dyn_m{m}_rr", eval_policy(recs, a, b, pick, region_pos,
                                                  m, "rr", sd=sd_r))
            for seed in (7, 19, 31):
                sub = np.zeros(18, dtype=bool)
                sub[np.random.default_rng(seed + 1000 * k).choice(18, m, replace=False)] = True
                rec(f"A_rand_m{m}", eval_policy(recs, a, b, pick, region_pos,
                                                m, "rand", mask=sub))
        print(f"  [fold {s:2d}] r1af={rows['base_region1_affine'][-1]['M4a']:.4f} "
              f"dyn6={rows['A_dyn_m6'][-1]['M4a']:.4f} "
              f"dyn3={rows['A_dyn_m3'][-1]['M4a']:.4f} "
              f"stat6={rows['A_stat_m6'][-1]['M4a']:.4f} {time.time()-t0:.0f}s", flush=True)

    agg = {}
    for name, lst in rows.items():
        if lst and lst[0] is None:
            continue
        if name.startswith("A_rand_"):
            m = name.split("_")[-1]
            foldM = np.array([r["M4a"] for r in lst], float).reshape(-1, 3).mean(axis=1)
            agg[name] = {"M4a": float(foldM.mean()),
                         "se": float(foldM.std(ddof=1) / np.sqrt(foldM.size)),
                         "per_fold": foldM.tolist()}
            for key in ("M2", "M3", "cov_term", "ali_term", "imp_term"):
                v = np.array([r[key] for r in lst], float).reshape(-1, 3).mean(axis=1)
                agg[name][key] = float(np.nanmean(v))
        else:
            d = {}
            for key in ("M4a", "M2", "M3", "cov_term", "ali_term", "imp_term"):
                v = np.array([r[key] for r in lst], float)
                d[key] = float(np.nanmean(v))
            fold = np.array([r["M4a"] for r in lst], float)
            d["se"] = float(fold.std(ddof=1) / np.sqrt(fold.size))
            d["per_fold"] = fold.tolist()
            d["per_region"] = [float(np.nanmean([r["per_region"][i] for r in lst]))
                               for i in range(18)]
            agg[name] = d

    base = agg["base_region1_affine"]["M4a"]
    bf = np.asarray(agg["base_region1_affine"]["per_fold"], float)

    def paired(name):
        v = np.asarray(agg[name]["per_fold"], float)
        d = bf - v
        t = float(d.mean() / (d.std(ddof=1) / np.sqrt(d.size)))
        return {"delta": float(d.mean()), "t": t,
                "win_folds": int((d > 0).sum()), "n": int(d.size)}

    def crit_of(best, m):
        rnd = agg[f"A_rand_m{m}"]["M4a"]
        rel = (base - agg[best]["M4a"]) / base
        c = {"best_variant": best, "best_M4a": agg[best]["M4a"], "m": m,
             "reference": base,
             "F1_beats_reference": bool(agg[best]["M4a"] < base),
             "F2_rel_gain_ge_5pct": bool(rel >= 0.05),
             "F3_gap_vs_random_ge_3pct": bool((rnd - agg[best]["M4a"]) / rnd >= 0.03),
             "F4_best_is_not_m18": bool(m != 18),
             "rel_gain": float(rel), "random_M4a": rnd,
             "gap_vs_random": float((rnd - agg[best]["M4a"]) / rnd),
             "paired_vs_reference": paired(best)}
        c["ALL_PASS"] = bool(c["F1_beats_reference"] and c["F2_rel_gain_ge_5pct"]
                             and c["F3_gap_vs_random_ge_3pct"] and c["F4_best_is_not_m18"])
        return c

    tier0 = {k: v for k, v in agg.items() if re.fullmatch(r"A_dyn_m\d+", k)}
    b0 = min(tier0, key=lambda x: tier0[x]["M4a"])
    tiers = {
        "T0_literal_greedy": crit_of(b0, int(b0.split("_")[-1][1:])),
        "T1_tail_ranked_static": crit_of("A_stat_m9_tail", 9),
        "T2_ucb_explore_m9": crit_of("A_dyn_m9_ucb0.5", 9),
    }
    # 超参敏感性：β 网格与 m 网格全为正 ⇒ 结论不依赖单点选择（含选择偏差的自述）
    grid = {f"m{m}_b{bb}": agg.get(f"A_dyn_m{m}_ucb{bb}", {}).get("M4a")
            for m in (3, 6, 9) for bb in (0.5, 1.0, 2.0)}
    gv = [v for v in grid.values() if v is not None]
    # T3：交叉验证式选择（fold s 的 (m,β) 只由其余 21 折决定 ⇒ 不使用 fold s 的信息）
    cands = [k for k in agg if re.fullmatch(r"A_dyn_m\d+_ucb[\d.]+", k)] + ["A_stat_m9_tail"]
    mat = np.vstack([np.asarray(agg[c]["per_fold"], float) for c in cands])
    sel = np.zeros(mat.shape[1]); picks = []
    for i in range(mat.shape[1]):
        mask = np.ones(mat.shape[1], bool); mask[i] = False
        j = int(np.argmin(mat[:, mask].mean(axis=1)))
        sel[i] = mat[j, i]; picks.append(cands[j])
    dt = bf - sel
    tiers["T3_cv_selected"] = {
        "M4a": float(sel.mean()),
        "se": float(sel.std(ddof=1) / np.sqrt(sel.size)),
        "rel_gain": float((base - sel.mean()) / base),
        "paired": {"delta": float(dt.mean()),
                   "t": float(dt.mean() / (dt.std(ddof=1) / np.sqrt(dt.size))),
                   "win_folds": int((dt > 0).sum()), "n": int(dt.size)},
        "picked_counts": {c: picks.count(c) for c in set(picks)},
        "note": "候选集 {" + ", ".join(cands) + "}；选择只用在其余折上的均值"}
    tiers["T2_grid_mean_M4a"] = float(np.mean(gv))
    tiers["T2_grid_all_below_reference"] = bool(all(v < base for v in gv))
    tiers["T2_grid"] = grid
    crit = tiers

    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "budget_model": "P（物理节点，18 个 sensel）",
           "window": f"W = n - {DMAX}", "cv": "LOSO 22", "K": K,
           "anchors": {"R21F_static_mean_ref": 0.15337049976301337,
                       "reg18_B3_ref": 0.1446},
           "variants": agg, "criteria": crit}
    Path(HERE / "R22A_MDE.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    hdr = (f"{'variant':22s} {'M4a':>7s} {'SE':>6s} {'M2':>7s} {'M3':>7s} "
           f"{'cov':>7s} {'ali':>7s} {'imp':>7s} {'rel':>7s}")
    print("\n" + hdr); print("-" * len(hdr))
    for name in sorted(agg):
        r = agg[name]
        print(f"{name:22s} {r['M4a']:7.4f} {r['se']:6.4f} {r['M2']:7.4f} {r['M3']:7.4f} "
              f"{r['cov_term']:7.4f} {r['ali_term']:7.4f} {r['imp_term']:+7.4f} "
              f"{(base-r['M4a'])/base*100:+6.1f}%")
    print("\n判据:", json.dumps(crit, ensure_ascii=False, indent=1))
    print(f"\n[T2 网格均值] M4a={crit['T2_grid_mean_M4a']:.4f} "
          f"(全部低于 reference: {crit['T2_grid_all_below_reference']})")
    print(f"[done] {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

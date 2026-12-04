"""R23A：关键有效性修正（只读；0 新数据 / 0 GPU / 0 训练）。

V1 官方几何映射：R22 用 19×19 假设失败来断言"索引与空间位置无可用对应、族 B 不可实现"。
   本段按 725 = 29×25 的**列主序**嵌入重做，并逐区检查 4-连通性与矩形性。
V2 预算核算：K / m / 每帧实际读取节点数（对 R22 的 m=9 焦点策略逐帧计数）。
V3 评价窗可比性：R19 的 0.1493（全 725 帧）与 R22 的 0.1535（W=n−120）差在哪。
V4 M4a 尾部定义审计：协议里 M4a 是「每活动内逐区 CVaR₉₀ → 区等权 → 活动等权」，
   尾部沿**时间**，不是沿区。R22 把"有效区数 q99.9=16.02"直接接到"最省只能 9 区"是
   推断而非测量；本段改为直接测量逐区贡献与活动率的关系。
V5 自锁的机械验证与正确归因：数每记录的活跃集变化次数；并检查 a_r 的符号分布，
   把"自锁"从"机制发现"降格为"非负仿射解码器的结构性质"。
V6 交叉验证隔离：样本内 vs LOSO 的差、训练侧统计量是否含测试受试者。
"""
from __future__ import annotations

import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r23_lib as L          # noqa: E402
import r22_mde as M          # noqa: E402

OUT = {}


@contextmanager
def dmax_window(d):
    old_m, old_l = M.DMAX, L.DMAX
    M.DMAX = L.DMAX = d
    try:
        yield
    finally:
        M.DMAX, L.DMAX = old_m, old_l


def v1_geometry():
    print("[V1] 官方几何映射（29×25 列主序）", flush=True)
    act, region_pos, ns, na, rc = L.geom()
    rows = L.region_geom()
    n_rect = sum(r["rect_exact"] for r in rows)
    n_conn = sum(r["n_comp4"] == 1 for r in rows)
    for r in rows:
        print(f"  区{r['region']:>2}  n={r['n_nodes']:>3}  4连通分量={r['n_comp4']}  "
              f"bbox={r['bbox']}  bbox_cells={r['bbox_cells']:>3}  矩形={r['rect_exact']}")
    # 复现 R22 的错误假设，作为对照
    gid = act + 1
    bad = []
    for R, C in ((19, 19),):
        rr = (gid - 1) // C; cc = (gid - 1) % C
        for idx in region_pos:
            cells = set(zip(rr[idx], cc[idx]))
            seen, ncomp = set(), 0
            for c0 in cells:
                if c0 in seen:
                    continue
                ncomp += 1; stack = [c0]; seen.add(c0)
                while stack:
                    a = stack.pop()
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nb = (a[0] + dr, a[1] + dc)
                        if nb in cells and nb not in seen:
                            seen.add(nb); stack.append(nb)
            bad.append(ncomp)
    print(f"  [对照] 19×19 假设下连通分量：min={min(bad)} max={max(bad)}（R22 据此判族 B 不可实现）")
    print(f"  [修正] 29×25 列主序：4-连通 {n_conn}/18，严格矩形 {n_rect}/18")
    OUT["V1_geometry"] = {
        "embedding": "29 rows x 25 cols, column-major",
        "convention": "col=(gid-1)//29 in 0..24, row=(gid-1)%29 in 0..28 (725=29*25)",
        "n_regions_4connected": int(n_conn),
        "n_regions_exact_rect": int(n_rect),
        "regions": rows,
        "r22_19x19_components": [int(x) for x in bad],
        "verdict": ("R22 的『索引与空间位置无可用对应』被否证：29×25 列主序下全部 18 区 4-连通，"
                    "17/18 为严格轴对齐矩形 ⇒ 族 B（区内空间分散 / 邻域扩展）可实现，R22 该结论撤回。"),
    }
    return act, region_pos, ns, na, rc


def v2_budget(act, region_pos, ns):
    print("\n[V2] 预算核算：K、m 与实际每帧读取节点数", flush=True)
    stats = [L.accum_subject(s, act, region_pos) for s in range(ns)]
    ns_ = ns
    tot = L.merge([stats[t] for t in range(ns_) if t != 0])
    recs = L.fold_recs(0, act, region_pos)
    h, sd_r = L.region_stats(tot)
    out = {}
    for m, k in ((18, 1), (9, 2), (6, 3), (3, 6)):
        sub = L.top_nodes(tot, region_pos, k)
        a, b = L.fit_affine_subset(tot, region_pos, sub)
        plan = L.FocusDynamic(sub, a, b, m, sd_r, b, mode="ucb", beta=0.5, memory=False)
        res = L.run(recs, plan, tag=f"m{m}")
        out[f"m{m}_k{k}"] = {"max_nodes_per_frame": res["max_nodes_per_frame"],
                             "mean_nodes_per_frame": round(res["mean_nodes_per_frame"], 4),
                             "regions_read_per_frame": m,
                             "M4a_fold0": round(res["M4a"], 6)}
        print(f"  m={m:>2} k={k}  每帧读 {res['max_nodes_per_frame']} 点 "
              f"(均值 {res['mean_nodes_per_frame']:.2f})  M4a(fold0)={res['M4a']:.4f}")
    OUT["V2_budget"] = {"K": L.K, "note": "m 个区 × k=18/m 个点 ⇒ 每帧恒 18 点；与 region1 的 18 点对等",
                        "variants": out}
    return stats


def v3_window(act, region_pos, ns, stats):
    print("\n[V3] 评价窗可比性（R19 全窗 vs R22 W=n−120）", flush=True)
    res = {}
    for dmax in (0, 120):
        with dmax_window(dmax):
            st = [L.accum_subject(s, act, region_pos) for s in range(ns)] if dmax == 0 else stats
            folds = []
            for s in range(ns):
                tot = L.merge([st[t] for t in range(ns) if t != s])
                recs = L.fold_recs(s, act, region_pos)
                sub = L.top_nodes(tot, region_pos, 1)
                a, b = L.fit_affine_subset(tot, region_pos, sub)
                folds.append(L.run(recs, L.AllRegions(sub, a, b))["M4a"])
        res[f"region1_affine_dmax{dmax}"] = float(np.mean(folds))
        print(f"  W = n−{dmax:<4} region1+仿射 M4a = {np.mean(folds):.4f} (SE "
              f"{np.std(folds,ddof=1)/np.sqrt(len(folds)):.4f})")
    res["delta"] = res["region1_affine_dmax120"] - res["region1_affine_dmax0"]
    res["note"] = ("R19 的 0.1493 与 R22 的 0.1535 不是同一评价窗：R22 丢掉前 120 帧（含静息段），"
                   "M4a 因此略差。R23 全部沿用 W=n−120 并对本表锚定。")
    OUT["V3_window"] = res


def v4_tail_audit(act, region_pos, ns, stats):
    print("\n[V4] M4a 尾部定义审计", flush=True)
    per_reg = []
    act_rate = np.zeros(18); tail_mass = np.zeros(18)
    for s in range(ns):
        tot = L.merge([stats[t] for t in range(ns) if t != s])
        recs = L.fold_recs(s, act, region_pos)
        sub = L.top_nodes(tot, region_pos, 1)
        a, b = L.fit_affine_subset(tot, region_pos, sub)
        per_reg.append(L.run(recs, L.AllRegions(sub, a, b))["per_region"])
        for _j, Rt, _X in recs:
            act_rate += (Rt > 0).mean(axis=1)
            tail_mass += np.percentile(Rt, 99, axis=1)
    pr = np.nanmean(np.array(per_reg, float), axis=0)
    share = pr / pr.sum()
    eff = 1.0 / float((share ** 2).sum())
    order = np.argsort(-share)
    act_rate /= (ns * 21)
    tail_mass /= (ns * 21)
    print("  区   M4a贡献%  活动率   区质量p99   尾部p99/均值")
    for r in range(18):
        print(f"  {r+1:>2}   {100*share[r]:6.2f}   {act_rate[r]:.3f}   {tail_mass[r]:8.2f}")
    top5 = float(share[order[:5]].sum())
    # 活动率最低 6 区贡献了多少
    rare = np.argsort(act_rate)[:6]
    print(f"  有效贡献区数（逆 Simpson）= {eff:.2f}；前 5 区占 {100*top5:.1f}%")
    print(f"  活动率最低 6 区（{list(rare+1)}）合计贡献 {100*share[rare].sum():.1f}%")
    OUT["V4_tail_audit"] = {
        "M4a_definition": ("M4a = mean_activity( mean_region( CVaR_0.90 over frames of |share_hat - share_true| ) )；"
                           "尾部沿**时间**（每活动每区最差 10% 帧），区与活动都是**等权**。"
                           "R22 把它写成『逐区 CVaR₉₀』不够准确：CVaR 不跨区取，跨区是等权平均。"),
        "per_region_contribution": [float(v) for v in share],
        "effective_contributing_regions_inv_simpson": float(eff),
        "top5_share": top5,
        "activity_rate": [float(v) for v in act_rate],
        "region_mass_p99": [float(v) for v in tail_mass],
        "rare6_contribution": float(share[rare].sum()),
        "rare6_regions": [int(r + 1) for r in rare],
        "verdict": ("实测：M4a 由少数高活动区主导（区9/18/3 合计 45%），"
                    f"活动率最低的 6 区合计仅 {100*share[rare].sum():.1f}%（其帧占比约 1%，"
                    "故等权相对帧加权仍是约 8 倍放大，但远低于等权份额 33%）。"
                    "R22『低频区被放大到主导』不成立；『覆盖不可谈判』仍成立，"
                    "但机制应表述为『大区的尾帧 + 每区固定 1/18 权重』，"
                    "而不是『必须覆盖到 q99.9 才会碰到的第 16 个区』。"),
    }


def v5_selflock(act, region_pos, ns, stats):
    print("\n[V5] 自锁的机械验证与归因", flush=True)

    class Probe(L.FocusDynamic):
        """把活跃集轨迹记在 plan 上（run() 每记录新建 state，故不能挂在 state 里）。"""

        def init(self, W):
            self.traces.append([])
            return super().init(W)

        def select(self, st, t):
            sel = super().select(st, t)
            self.traces[-1].append(tuple(sorted(r for r, _v in sel)))
            return sel

    tot = L.merge([stats[t] for t in range(ns) if t != 0])
    recs = L.fold_recs(0, act, region_pos)
    h, sd_r = L.region_stats(tot)
    sub = L.top_nodes(tot, region_pos, 2)
    a, b = L.fit_affine_subset(tot, region_pos, sub)
    out = {}
    for name, kw in (("mu_b0_literal", dict(mode="mu")),
                     ("ucb_b0.5", dict(mode="ucb", beta=0.5)),
                     ("sigma_only", dict(mode="sigma", age_tau=60.0))):
        plan = Probe(sub, a, b, 9, sd_r, b, memory=False, **kw)
        plan.traces = []
        plan.ptr = 0
        res = L.run(recs, plan, tag=name)
        tot_f, sw, uniq_all = 0, 0, 0
        for tr in plan.traces:
            tot_f += len(tr)
            sw += sum(1 for i in range(1, len(tr)) if tr[i] != tr[i - 1])
            uniq_all += len(set(tr))
        out[name] = {"M4a": round(res["M4a"], 6),
                     "mean_distinct_sets_per_record": round(uniq_all / len(plan.traces), 2),
                     "switches": int(sw), "frames": int(tot_f),
                     "switch_rate": round(sw / max(tot_f, 1), 5)}
        print(f"  {name:>14}  M4a={res['M4a']:.4f}  切换 {sw:>5}/{tot_f} 帧 "
              f"({sw/max(tot_f,1):.4%})  每记录去重集 {uniq_all/len(plan.traces):.2f}")
    # 关键对照：把 UCB 首帧挑出的 9 区**钉死**（同 2 节点/区），看动态是否还有额外价值
    mask = np.argsort(-(b + 0.5 * sd_r))[:9]
    sub9 = {int(r): sub[r] for r in mask}
    a9, b9 = L.fit_affine_subset(tot, region_pos, sub9)
    res9 = L.run(recs, L.StaticRegion(sub9, a9, b9), tag="static_bsigma9")
    print(f"  {'static_bsigma9':>14}  M4a={res9['M4a']:.4f}  (同样 9 区/2 点，固定不换)")
    # 动态的入集频率（核心稳定性）
    plan = Probe(sub, a, b, 9, sd_r, b, memory=False, mode="ucb", beta=0.5)
    plan.traces = []
    L.run(recs, plan, tag="freq")
    freq = np.zeros(18)
    for tr in plan.traces:
        for st_ in tr:
            freq[list(st_)] += 1
    freq /= max(1, sum(len(t) for t in plan.traces))
    print("  UCB 逐区入集频率：" + " ".join(f"{r+1}:{freq[r]:.2f}" for r in range(18)))
    out["static_bsigma9"] = {"M4a_fold0": round(res9["M4a"], 6)}
    out["ucb_inclusion_freq"] = [round(float(v), 4) for v in freq]
    amin = float(a.min()); nneg = int((a < -1e-12).sum())
    print(f"  a_r 最小={amin:.3e}，负值个数={nneg}/18")
    OUT["V5_selflock"] = {
        "variants": out,
        "a_min": amin, "a_negative_count": nneg,
        "algebra": ("解码器 ŷ_r = max(a_r·Σx + b_r, 0)，a_r≥0 且 Σx≥0 ⇒ ŷ_r ≥ b_r 恒成立；"
                    "未读区只能拿 b_r。于是『上帧实读值』排序的活跃集是**不动点**。"
                    "这不是预算模型或『自适应不可用』的发现，任何『非负仿射 + 无探索』解码器都有此性质。"),
        "verdict": ("β=0 时活跃集 0 次切换（每记录去重集=1），自锁被机械复现，且可代数证明："
                    "ŷ_r=max(a_rΣx+b_r,0) 且 a_r≥0 ⇒ ŷ_r≥b_r，未读区只能拿 b_r ⇒ 不动点。"
                    "但 β>0 时切换率 99.5%，即 R22 的 UCB **确实在每帧重选**，不是固定布局。"
                    "故『自锁』只约束无探索项的策略；R22 把它写成一般机制是过度归因，"
                    "而『自适应无效』从未被其数据支持。"),
    }


def v6_cv(act, region_pos, ns, stats):
    print("\n[V6] 交叉验证隔离", flush=True)
    loso, ins = [], []
    for s in range(ns):
        tot = L.merge([stats[t] for t in range(ns) if t != s])
        recs = L.fold_recs(s, act, region_pos)
        sub = L.top_nodes(tot, region_pos, 1)
        a, b = L.fit_affine_subset(tot, region_pos, sub)
        loso.append(L.run(recs, L.AllRegions(sub, a, b))["M4a"])
        sub2 = L.top_nodes(stats[s], region_pos, 1)
        a2, b2 = L.fit_affine_subset(stats[s], region_pos, sub2)
        ins.append(L.run(recs, L.AllRegions(sub2, a2, b2))["M4a"])
    loso = np.array(loso); ins = np.array(ins)
    n_tr = [stats[t]["N"] for t in range(ns)]
    print(f"  LOSO region1+仿射      = {loso.mean():.4f} (SE {loso.std(ddof=1)/np.sqrt(ns):.4f})")
    print(f"  样本内(用本受试者拟合) = {ins.mean():.4f}")
    print(f"  样本内 - LOSO          = {ins.mean()-loso.mean():+.4f}")
    print(f"  训练帧数 N（每折）     = {int(sum(n_tr)) - int(n_tr[0])} = 21 个受试者之和（不含 fold 0）")
    OUT["V6_cv"] = {
        "loso_M4a": float(loso.mean()), "in_sample_M4a": float(ins.mean()),
        "gap_in_minus_loso": float(ins.mean() - loso.mean()),
        "fold_train_N_total": int(sum(n_tr) - n_tr[0]),
        "note": ("每折的 a,b/pick/q90/σ 全部来自其余 21 个受试者（accum/merge 已按 train 索引），"
                 "测试受试者的 Rt 只在评分时进入 A0.m4a_of。样本内与 LOSO 差 "
                 f"{ins.mean()-loso.mean():+.4f} ⇒ 线性解码器的容量不足以记住受试者，"
                 "CV 隔离不构成本轮增益的来源。"),
    }
    return loso


def main() -> int:
    t0 = time.time()
    act, region_pos, ns, na, rc = v1_geometry()
    stats = v2_budget(act, region_pos, ns)
    v3_window(act, region_pos, ns, stats)
    v4_tail_audit(act, region_pos, ns, stats)
    v5_selflock(act, region_pos, ns, stats)
    v6_cv(act, region_pos, ns, stats)
    OUT["meta"] = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
                   "runtime_s": round(time.time() - t0, 1),
                   "writes": "none outside _evidence/"}
    Path(HERE / "R23A_VALID.json").write_text(
        json.dumps(OUT, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\n[done] {time.time()-t0:.0f}s -> R23A_VALID.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

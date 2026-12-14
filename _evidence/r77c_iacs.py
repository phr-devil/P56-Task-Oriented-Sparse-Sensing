# -*- coding: utf-8 -*-
"""R77-C/D · §4 交互感知约束鲁棒测量设计（IACS）。

问题
----
    min_{S,q} max_{h in H} R_h(S,q)
    s.t.  R_0(S,q) <= R_0(S_nom,q_nom) + eps,   sum_i c_i(q_i) <= B

`R_0` 名义误差，`R_h` 扰动条件 h 下的误差。名义参考布局、容差 `eps`、扰动
集合 `H` 都在**看外层测试结果之前**固定。

R77-D 修复的四个缺陷（§2.1）
---------------------------
D1  **约束没有进入搜索**。R77-C 的 `m_robust_ls` / `m_robust_greedy` /
    `m_random` 只比较最坏风险，名义约束只在搜索结束后被检查。本版把约束写成
    **字典序目标** `(violation, worst)`：`violation = max(0, R_0 - (R_0ref+eps))`，
    任何违反都严格劣于任何不违反，同为零违反时才比最坏风险。约束因此在每一步
    候选比较中真实生效，而不是事后审计。
D2  **参考口径跨集合混用**。R77-C 的 `constraint_ok` 拿**设计验证集**上的
    `R0_ref` 去比**外层测试集**上的误差，两个集合的误差水平不同，比较无意义。
    本版对每个参考布局在**两侧各自重算** `R_0ref`，只做同集合比较；设计侧
    可行性与外层满足情况**分别报告**。
D3  **参考定义不唯一**。原定参考是"名义优化布局"（`nominal_opt`）；若用能量序
    布局作参考，容差带的位置不同，可行域也不同。本版两种都算、都报，搜索默认
    用原定的 `nominal_opt` 参考。
D4  **绝对风险下降与相对损伤下降混称**。R77-C 只报 `opt_worst_damage`
    （= 最坏绝对误差 − 名义误差）的下降，容易被读成"绝对风险下降 57–63%"。
    本版同时报 `worst_abs_drop`（绝对误差的下降，px）与
    `worst_rel_damage_drop`（相对名义损伤的下降，%），两者不互相替代。

另修：`m_iacs` 的"代理"原本在打分时仍调用一次完整真实评估（`_risk_tuple`），
因此"自适应评估分配"只是记账、没有真省调用。本版把代理改成**纯探针加性代理**
（`sum_{r in S} vul[r]`，探针阶段已测，打分不再产生真实调用），只有升级步才做
真实评估，`proxy_spearman` 也因此是代理与真值的真实保真度。

方法对照
--------
- `nominal_opt`  : 只优化 R_0（JAGO 的解），不看扰动；它是 D3 的默认参考。
- `robust_greedy`: 约束鲁棒贪心构造（每步在字典序目标上取最优）。
- `robust_ls`    : 从 nominal_opt 出发，换区 + 粒度升降的约束局部搜索。
- `random_search`: 同评估上限的随机采样，取字典序最优。
- `iacs`         : 单区探针 → 加性代理排序 → 只把前 top_m 升级为真实评估。

纪律
----
- 扰动是**逐区**预先分配的（`r77c_pert.region_plan`），所有候选面对同一
  扰动实例；不随布局大小重抽。
- 解码器一律在**干净**设计训练集上拟合，再在扰动后的设计验证集上评估
  ——"训练时不知道扰动、部署时遇到扰动"。
- 冻结局在外层测试集、且在**未参与优化**的扰动条件（`H_TEST`）上评价。
- 各搜索方法的**评价调用上限相同**（`--max-calls`），实际用量、是否提前停止、
  是否用满标量预算都逐格记录。
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r77_measure as M            # noqa: E402
import r77c_common as CM           # noqa: E402
import r77c_fast as FT             # noqa: E402
import r77c_pert as PT             # noqa: E402
import r77c_joint as JT            # noqa: E402

H_OPT = ("shift_common_unknown", "loss_unknown", "noise_l", "stuck", "multi_fail")
H_TEST = ("shift_zeromean_unknown", "drift", "noise_s", "shift_common_known")
EPS = 0.30          # px，名义非劣容差（预先固定，不看外层结果）
REFS = ("nominal_opt", "energy")     # D3：两种参考布局定义，前者为默认


class Risk:
    """把干净模型 + 各扰动库的验证特征打包成风险函数。"""

    def __init__(self, gm, zas, J, V, sid, budget=12, opt_conds=H_OPT):
        self.gm = gm
        self.zas = zas             # {cond: Za (nva, D)}
        self.J, self.V, self.sid = J, V, sid
        self.B = int(budget)
        self.opt = tuple(opt_conds)
        self.cache = {}
        self.calls = 0

    def cost(self, gran):
        return int(sum(M.PER_READOUT[g] for g in gran))

    def r(self, layout, gran):
        key = (tuple(int(x) for x in layout), tuple(gran))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        c = self.cost(gran)
        if c > self.B or not layout:
            self.cache[key] = None
            return None
        self.calls += 1
        import r77_train as T          # 延迟导入：本模块的搜索/判定部分不依赖 torch
        ix = FT.col_index(key[0], key[1])
        per = {}
        for cond, Za in self.zas.items():
            pred = self.gm.predict(Za, ix)
            e = T.frame_err_px(pred, self.J, self.V)
            per[cond] = float(T.subject_equal_error(e, self.sid)[0])
        self.cache[key] = per
        return per

    # ---- D1：字典序目标 -------------------------------------------------
    def tri(self, layout, gran, ref, eps=EPS):
        """(violation, worst, nominal)。violation>0 即设计侧名义约束被违反。"""
        per = self.r(layout, gran)
        if not isinstance(per, dict):
            return (np.inf, np.inf, np.inf)
        nom = float(per["normal"])
        hs = [float(per[c]) for c in self.opt if c in per]
        worst = float(np.max(hs)) if hs else np.inf
        return (max(0.0, nom - (ref + eps)), worst, nom)


def _worst(per):
    return max(float(per[c]) for c in per if c != "normal")


# ---------------------------------------------------------------- 搜索方法
def m_robust_greedy(R, prep, budget, ref):
    """约束鲁棒贪心：每步在字典序目标上取最优（构造前缀必然不可行，故字典序
    会先压 violation 再压 worst，直到前缀本身可行）。"""
    lay, gran = [], []
    while len(lay) < min(budget, M.NRG):
        best = None
        for r in range(M.NRG):
            if r in lay:
                continue
            key = R.tri(lay + [r], gran + ["region_mean"], ref)
            if best is None or key < best[0]:
                best = (key, r)
        if best is None:
            break
        lay.append(best[1])
        gran.append("region_mean")
    return lay, gran


def _neighbors(R, lay, gran, rng, n_swap=20):
    """换区（每个槽位抽 n_swap 个候选）+ 粒度升降（预算允许时）。"""
    out = []
    pool = [r for r in range(M.NRG) if r not in lay]
    cpool = rng.choice(pool, size=min(len(pool), n_swap), replace=False) if pool else []
    for i in range(len(lay)):
        for r in cpool:
            nl = list(lay)
            nl[i] = int(r)
            if len(set(nl)) != len(nl):
                continue
            out.append((nl, list(gran)))
    for i, g in enumerate(gran):
        for up in (JT.UP[g], JT.DOWN[g]):
            if up is None:
                continue
            ng = list(gran)
            ng[i] = up
            if R.cost(ng) > R.B:
                continue
            out.append((list(lay), ng))
    return out


def m_robust_ls(R, prep, budget, start, ref, seed=0, max_calls=300, constrained=True):
    """从 nominal_opt 出发的局部搜索（换区 + 粒度升降）。

    `constrained=True` 用字典序 (violation, worst) —— 名义约束真实生效；
    `constrained=False` 只压 worst，作为"放弃名义约束"的显式对照，用来量化
    **约束的代价**（R77-C 的 57–63% 就是这一档，当时被误当成满足约束的结果）。
    """
    rng = np.random.RandomState(seed)
    cap = R.calls + int(max_calls)

    def key(lay, gran):
        v, w, n = R.tri(lay, gran, ref)
        return (0.0, w, n) if not constrained else (v, w, n)

    lay, gran = list(start[0]), list(start[1])
    cur = key(lay, gran)
    improved = True
    while improved and R.calls < cap:
        improved = False
        best = None
        for nl, ng in _neighbors(R, lay, gran, rng):
            if R.calls >= cap:
                break
            k = key(nl, ng)
            if best is None or k < best[0]:
                best = (k, nl, ng)
        if best is not None and best[0] < cur:
            lay, gran, cur = best[1], best[2], best[0]
            improved = True
    return lay, gran


def m_random(R, prep, budget, ref, seed=0, max_calls=300):
    """同预算随机：固定 k=B（与其它方法同测量预算），取字典序最优。

    R77-C 版本在 k∈[B/3,B] 上随机，导致绝大多数样本必然违反名义约束
    （少测几个区名义误差就上去了），"随机搜索"因此被系统性削弱。本版固定
    k=B，只随机"测哪些区"，才是真正的"同预算随机"对照。
    """
    rng = np.random.RandomState(seed)
    cap = R.calls + int(max_calls)
    k = min(int(budget), M.NRG)
    best = None
    while R.calls < cap:
        lay = CM.random_layout(k, rng)
        gran = ["region_mean"] * len(lay)
        key = R.tri(lay, gran, ref)
        if best is None or key < best[0]:
            best = (key, lay, gran)
    return best[1], best[2]


def m_iacs(R, prep, budget, nominal, ref, seed=0, max_calls=340, n_probe=24,
           n_check=30, top_m=8):
    """交互感知：单区脆弱度探针 → 纯加性代理排序 → 自适应升级真实评估。

    代理是 `sum_{r in S} vul[r]`（探针阶段已测），**打分不产生真实调用**；
    只有升级步（top_m 个）做真实评估，因此"自适应评估分配"是真实的调用节省，
    `proxy_spearman` 是代理与真值的真实保真度。
    """
    rng = np.random.RandomState(seed)
    c_start = R.calls
    # 探针与保真度检验是 IACS 的方法开销，先付掉；搜索预算与其它方法对齐
    cap = c_start + int(n_probe) + int(n_check) + int(max_calls)

    # --- 1. 单区探针（真实联合扰动，区只是"单区布局"）
    cand = CM.energy_layout(prep, min(n_probe, M.NRG))
    vul, nom1 = {}, {}
    for r in cand:
        per = R.r([r], ["region_mean"])
        if not isinstance(per, dict):
            continue
        nom1[r] = float(per["normal"])
        vul[r] = max(0.0, _worst(per) - nom1[r])
    vbar = float(np.mean(list(vul.values()))) if vul else 0.0
    vul_full = {r: vul.get(r, vbar) for r in range(M.NRG)}

    # --- 2. 代理保真度检验（代理 vs 真实最坏误差，绝对尺度）
    probes = []
    for _ in range(n_check):
        k = int(rng.randint(max(1, budget // 4), budget + 1))
        lay = CM.random_layout(min(k, M.NRG), rng)
        probes.append((lay, ["region_mean"] * len(lay)))
    proxy_s, real_s = [], []
    for lay, gran in probes:
        per = R.r(lay, gran)
        if not isinstance(per, dict):
            continue
        proxy_s.append(sum(vul_full[r] for r in lay))
        real_s.append(_worst(per))
    rho = _spearman(np.array(proxy_s), np.array(real_s))
    use_proxy = rho is not None and rho > 0.5
    probe_calls = R.calls - c_start

    def pscore(lay):
        return sum(vul_full[r] for r in lay)

    # --- 3. 代理/真实混合约束局部搜索
    lay, gran = list(nominal[0]), list(nominal[1])
    cur = R.tri(lay, gran, ref)
    promoted = 0
    improved = True
    while improved and R.calls < cap:
        improved = False
        cands = []
        for nl, ng in _neighbors(R, lay, gran, rng, n_swap=16):
            cands.append((pscore(nl) if use_proxy else R.tri(nl, ng, ref)[1], nl, ng))
        if not cands:
            break
        cands.sort(key=lambda t: t[0])
        picked = None
        for _s, nl, ng in cands[:top_m]:
            if R.calls >= cap:
                break
            key = R.tri(nl, ng, ref)          # 升级：唯一产生真实调用的地方
            promoted += 1
            if picked is None or key < picked[0]:
                picked = (key, nl, ng)
        if picked is not None and picked[0] < cur:
            lay, gran, cur = picked[1], picked[2], picked[0]
            improved = True
    return lay, gran, {"proxy_spearman": rho, "used_proxy": bool(use_proxy),
                       "probes": n_probe, "promoted": promoted,
                       "probe_calls": int(probe_calls),
                       "search_calls": int(R.calls - c_start - probe_calls),
                       "vul_mean": float(np.mean(list(vul.values()))) if vul else None,
                       "proxy_kind": "additive single-region worst-damage sum",
                       "constraint_enforced_at": ("promotion (ranking uses probe proxy)"
                                                  if use_proxy else "every candidate evaluation")}


def _spearman(a, b):
    if len(a) < 3:
        return None
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else None


# ---------------------------------------------------------------- 单折
def run_fold(fold, budget=12, seed=0, max_calls=300):
    ds = CM.dataset()
    tr, te = CM.outer(ds, fold)
    dtr, dva, val_s, _ = CM.design_split(ds, tr, 0.25, 2026)
    prep_d = CM.prep_fit(ds, dtr, fold, "design_train")
    btr = CM.bank_arrays(CM.feat_bank(ds, dtr, prep_d, CM.GRAN, "r77c_d_f%d" % fold))
    bva = CM.bank_arrays(CM.feat_bank(ds, dva, prep_d, CM.GRAN, "r77c_v_f%d" % fold))
    Ytr = CM.targets(ds, dtr, CM.prior_of(ds, dtr))
    import r77_train as T              # 延迟导入：只有完整实验路径需要 torch
    alpha, _ = T.strict_alpha(ds, dtr, fold, "region_mean", CM.energy_layout(prep_d, 8),
                              masked=True)
    gm_d = FT.GramModel(FT.wide(btr), Ytr, ds.V[dtr], alpha=alpha)
    xn_dva = prep_d.apply_idx(ds.P, dva)
    fill = float(prep_d.x0)

    zas_d = {"normal": FT.wide(bva)}
    for c in H_OPT:
        bk, _mk, _pl = PT.build_bank(xn_dva, c, seed=11, fill=fill, grans=FT.ORDER)
        zas_d[c] = FT.wide(bk)
    R_d = Risk(gm_d, zas_d, ds.J[dva], ds.V[dva], ds.sid[dva], budget=budget)

    # 能量序参考布局（固定，不看任何搜索结果）
    energy_ref = (CM.energy_layout(prep_d, min(budget, M.NRG)),
                  ["region_mean"] * min(budget, M.NRG))
    R0_d_energy = R_d.tri(*energy_ref, ref=-np.inf)[2]      # 只取 nominal

    # --- 名义优化（JAGO，只看 normal）→ 成为 D3 的默认参考
    nom_opt = JT.m_jago(_JointWrap(R_d), prep_d, budget, seed=seed, max_calls=200)
    c_nom = R_d.calls
    R0_d_nominal = R_d.tri(*nom_opt, ref=-np.inf)[2]
    ref_d = {"nominal_opt": R0_d_nominal, "energy": R0_d_energy}

    # --- 各方法（设计侧；主参考 = nominal_opt）
    outs = {}
    outs["nominal_opt"] = nom_opt
    c0 = R_d.calls
    outs["robust_greedy"] = m_robust_greedy(R_d, prep_d, budget, R0_d_nominal)
    c1 = R_d.calls
    outs["robust_ls"] = m_robust_ls(R_d, prep_d, budget, nom_opt, R0_d_nominal,
                                    seed=seed, max_calls=max_calls, constrained=True)
    c2 = R_d.calls
    outs["robust_ls_uncon"] = m_robust_ls(R_d, prep_d, budget, nom_opt, R0_d_nominal,
                                          seed=seed, max_calls=max_calls,
                                          constrained=False)
    c2b = R_d.calls
    outs["random_search"] = m_random(R_d, prep_d, budget, R0_d_nominal,
                                     seed=seed, max_calls=max_calls)
    c3 = R_d.calls
    lay_i, gran_i, meta_i = m_iacs(R_d, prep_d, budget, nom_opt, R0_d_nominal,
                                   seed=seed, max_calls=max_calls)
    outs["iacs"] = (lay_i, gran_i)
    c4 = R_d.calls

    # --- 外层测试评价（干净 + 优化扰动 + 未参与优化的扰动）
    prep_o = CM.prep_fit(ds, tr, fold, "outer_train")
    bo_tr = CM.bank_arrays(CM.feat_bank(ds, tr, prep_o, CM.GRAN, "r77c_ot_f%d" % fold))
    bo_te = CM.bank_arrays(CM.feat_bank(ds, te, prep_o, CM.GRAN, "r77c_oe_f%d" % fold))
    Yo = CM.targets(ds, tr, CM.prior_of(ds, tr))
    gm_o = FT.GramModel(FT.wide(bo_tr), Yo, ds.V[tr], alpha=alpha)
    xn_te = prep_o.apply_idx(ds.P, te)
    zas_o = {"normal": FT.wide(bo_te)}
    for c in tuple(H_OPT) + tuple(H_TEST):
        if c in zas_o:
            continue
        bk, _mk, _pl = PT.build_bank(xn_te, c, seed=21, fill=float(prep_o.x0),
                                     grans=FT.ORDER)
        zas_o[c] = FT.wide(bk)
    R_o = Risk(gm_o, zas_o, ds.J[te], ds.V[te], ds.sid[te], budget=budget)

    # D2：外层侧各自重算参考布局误差，只做同集合比较
    R0_o_nominal = R_o.r(*nom_opt)["normal"]
    R0_o_energy = R_o.r(*energy_ref)["normal"]
    ref_o = {"nominal_opt": float(R0_o_nominal), "energy": float(R0_o_energy)}

    rows = {}
    for name, (lay, gran) in outs.items():
        per_o = R_o.r(lay, gran)
        per_d = R_d.r(lay, gran)
        if per_o is None or per_d is None:
            print("  !! %s infeasible: k=%d cost=%d B=%d gran=%s"
                  % (name, len(lay), R_o.cost(gran), R_o.B, sorted(set(gran))), flush=True)
            per_o = {c: float("nan") for c in R_o.zas}
            per_d = {c: float("nan") for c in R_d.zas}
        nom_o = float(per_o["normal"])
        nom_d = float(per_d["normal"])
        opt_o = [float(per_o[c]) for c in H_OPT]
        tst_o = [float(per_o[c]) for c in H_TEST]
        opt_d = [float(per_d[c]) for c in H_OPT]
        row = {
            "layout": [int(x) for x in lay], "gran": list(gran), "k": len(lay),
            "cost": CM.cost_of(lay, gran),
            "nominal_px": nom_o,
            "opt_mean_abs": float(np.mean(opt_o)),
            "opt_worst_abs": float(np.max(opt_o)),
            "test_mean_abs": float(np.mean(tst_o)),
            "test_worst_abs": float(np.max(tst_o)),
            "opt_mean_damage": float(np.mean(opt_o) - nom_o),
            "opt_worst_damage": float(np.max(opt_o) - nom_o),
            "test_mean_damage": float(np.mean(tst_o) - nom_o),
            "test_worst_damage": float(np.max(tst_o) - nom_o),
            "design_nominal_px": nom_d,
            "design_opt_worst_abs": float(np.max(opt_d)),
            "design_opt_worst_damage": float(np.max(opt_d) - nom_d),
            "by_cond": {c: float(v) for c, v in per_o.items()},
            "design_by_cond": {c: float(v) for c, v in per_d.items()},
        }
        for rf in REFS:                                  # D2/D3：两侧分别判定
            row["design_feasible_%s" % rf] = bool(nom_d <= ref_d[rf] + EPS)
            row["outer_feasible_%s" % rf] = bool(nom_o <= ref_o[rf] + EPS)
            row["design_slack_%s" % rf] = float(ref_d[rf] + EPS - nom_d)
            row["outer_slack_%s" % rf] = float(ref_o[rf] + EPS - nom_o)
        rows[name] = row

    # 调用记账：上限、实际、是否提前停止、IACS 的探针开销单列
    caps = {"nominal_opt": 200, "robust_greedy": None,
            "robust_ls": max_calls, "robust_ls_uncon": max_calls,
            "random_search": max_calls, "iacs": max_calls}
    used = {"nominal_opt": c0, "robust_greedy": c1 - c0,
            "robust_ls": c2 - c1, "robust_ls_uncon": c2b - c2,
            "random_search": c3 - c2b, "iacs": c4 - c3}
    calls = {}
    for m, u in used.items():
        cap = caps[m]
        d = {"used": int(u), "cap": (None if cap is None else int(cap)),
             "early_stop": bool(cap is not None and u < cap)}
        if m == "iacs":
            d["probe_overhead"] = int(meta_i.get("probe_calls") or 0)
            d["search_used"] = int(meta_i.get("search_calls") or 0)
        calls[m] = d
    return {"fold": fold, "alpha": alpha, "eps": EPS,
            "H_opt": list(H_OPT), "H_test": list(H_TEST),
            "R0_ref_design": {k: float(v) for k, v in ref_d.items()},
            "R0_ref_outer": {k: float(v) for k, v in ref_o.items()},
            "primary_ref": "nominal_opt",
            "design_val_subjects": val_s, "rows": rows,
            "iacs_meta": meta_i, "calls": calls,
            "calls_total": int(c4)}


class _JointWrap:
    """把 Risk 包装成 r77c_joint.Problem 的接口（只用 normal 条件打分）。"""

    def __init__(self, R):
        self.R = R
        self.B = R.B
        self.cache = {}
        self.calls = 0

    def cost(self, gran):
        return self.R.cost(gran)

    def score(self, layout, gran):
        key = (tuple(int(x) for x in layout), tuple(gran))
        if key in self.cache:
            return self.cache[key]
        per = self.R.r(layout, gran)
        val = (per["normal"], self.R.cost(gran)) if isinstance(per, dict) else (np.inf, 0)
        self.cache[key] = val
        return val


METHODS = ("nominal_opt", "robust_greedy", "robust_ls", "robust_ls_uncon",
           "random_search", "iacs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--max-calls", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="R77C_IACS_V2.json")
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    t0 = time.time()
    cells = []
    for f in folds:
        cells.append(run_fold(f, a.budget, a.seed, a.max_calls))
        c = cells[-1]
        print("[fold %d] R0_ref design nom/energy %.2f/%.2f  outer %.2f/%.2f"
              % (f, c["R0_ref_design"]["nominal_opt"], c["R0_ref_design"]["energy"],
                 c["R0_ref_outer"]["nominal_opt"], c["R0_ref_outer"]["energy"]), flush=True)
        for k, v in c["rows"].items():
            print("   %-14s nom %.2f  opt_worst_abs %.2f (+%.2f)  test_worst_abs %.2f"
                  "  feas_d %s  feas_o %s"
                  % (k, v["nominal_px"], v["opt_worst_abs"], v["opt_worst_damage"],
                     v["test_worst_abs"],
                     v["design_feasible_nominal_opt"], v["outer_feasible_nominal_opt"]),
                  flush=True)

    summ = {}
    for name in METHODS:
        keys = ("nominal_px", "opt_mean_abs", "opt_worst_abs", "test_mean_abs",
                "test_worst_abs", "opt_mean_damage", "opt_worst_damage",
                "test_mean_damage", "test_worst_damage", "design_nominal_px",
                "design_opt_worst_abs", "design_opt_worst_damage")
        per = {k: [c["rows"][name][k] for c in cells] for k in keys}
        s = {k: {"mean": float(np.mean(v)),
                 "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                 "per_fold": [float(x) for x in v]}
             for k, v in per.items()}
        s["design_feasible_frac"] = {rf: float(np.mean(
            [c["rows"][name]["design_feasible_%s" % rf] for c in cells])) for rf in REFS}
        s["outer_feasible_frac"] = {rf: float(np.mean(
            [c["rows"][name]["outer_feasible_%s" % rf] for c in cells])) for rf in REFS}
        s["k"] = float(np.mean([c["rows"][name]["k"] for c in cells]))
        s["scalars"] = float(np.mean([c["rows"][name]["cost"]["scalars"] for c in cells]))
        s["layout_fold0"] = cells[0]["rows"][name]["layout"]
        s["calls"] = {c["fold"]: c["calls"][name] for c in cells}
        summ[name] = s

    # D4：绝对风险下降 vs 相对名义损伤下降（都相对 nominal_opt，主体/折等权）
    base_abs = summ["nominal_opt"]["opt_worst_abs"]["mean"]
    base_dmg = summ["nominal_opt"]["opt_worst_damage"]["mean"]
    for name in METHODS:
        summ[name]["worst_abs_drop"] = float(base_abs - summ[name]["opt_worst_abs"]["mean"])
        summ[name]["worst_rel_damage_drop"] = (
            float(1.0 - summ[name]["opt_worst_damage"]["mean"] / base_dmg)
            if base_dmg > 1e-9 else None)

    CM.save_json({"version": "r77c-iacs-v2",
                  "source": "xn",
                  "eps_px": EPS, "H_opt": list(H_OPT), "H_test": list(H_TEST),
                  "primary_ref": "nominal_opt",
                  "fixes": [
                      "D1 约束进入搜索：字典序目标 (violation, worst)，违反严格劣于不违反",
                      "D2 参考同集合重算：design 与 outer 各自定义 R0_ref，不跨集合比较",
                      "D3 两种参考定义（nominal_opt 默认 / energy）分别报告",
                      "D4 绝对风险下降与相对名义损伤下降分开报",
                      "D5 IACS 代理改为纯探针加性代理，打分不产生真实调用",
                      "D6 逐方法记录调用上限/实际用量/是否提前停止",
                  ],
                  "note": ("H_opt/H_test/eps 在看外层结果前固定；扰动逐区预分配；"
                           "解码器在干净设计训练集拟合，在扰动设计验证集/测试集评估；"
                           "设计侧可行性与外层满足情况是两件事，经验满足不等于严格保证"),
                  "summary": summ, "cells": cells}, a.out)

    print("\n=== B=%d 外层测试（主体等权 px，5 折均值）===" % a.budget)
    print("  %-14s %8s %9s %9s %9s %8s %7s"
          % ("method", "nom", "opt_abs", "opt_dmg", "test_abs", "feas_o", "calls"))
    for name in METHODS:
        s = summ[name]
        cu = [v["used"] for v in s["calls"].values()]
        print("  %-14s %8.2f %9.2f %+9.2f %9.2f %7.0f%% %7.0f"
              % (name, s["nominal_px"]["mean"], s["opt_worst_abs"]["mean"],
                 s["opt_worst_damage"]["mean"], s["test_worst_abs"]["mean"],
                 100 * s["outer_feasible_frac"]["nominal_opt"], float(np.mean(cu))))
    print("\n  worst_abs_drop(px) / worst_rel_damage_drop(%%) 相对 nominal_opt:")
    for name in METHODS:
        s = summ[name]
        rd = s["worst_rel_damage_drop"]
        print("    %-14s %+8.2f px / %s"
              % (name, s["worst_abs_drop"],
                 "n/a" if rd is None else "%+.1f%%" % (100 * rd)))
    print("\niacs proxy rho:", [round(c["iacs_meta"]["proxy_spearman"], 3)
                                if c["iacs_meta"]["proxy_spearman"] else None
                                for c in cells])
    print("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()

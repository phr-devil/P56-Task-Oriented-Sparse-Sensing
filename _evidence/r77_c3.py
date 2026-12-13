# -*- coding: utf-8 -*-
"""R77-B · C3 交互分解（欧氏损失为主，平方损失并列）与 C3.3 形状诊断。

R77-A 的错误
------------
R77-A 把 `R_AB − R_A − R_B + R_0` 命名为 `J_loss`、把 `‖J‖²` 命名为 `J_output`。
这两项都是**平方损失**的代数量，**不是** T05-C 原文定义的
`J_loss` / `J_output`（原文是**欧氏损失** `L_r(u) = ‖r+u‖ − ‖r‖` 的期望差）。
R77-B 按原文实现，并把平方损失的量另起名字。

欧氏分解（T05-C 原文）
----------------------
固定布局 S，名义残差 `r = f_S − y`；单区扰动输出变化 `u_i = f_{S−i} − f_S`；
联合扰动 `u_A = f_{S−A} − f_S`。定义

    L_r(u) = ‖r + u‖ − ‖r‖

则**逐帧精确**成立（无近似）：

    L_r(u_A) = Σ_i L_r(u_i)  +  J_loss  +  J_output
    J_loss   = L_r(Σ_i u_i) − Σ_i L_r(u_i)          （上下文/求和交互）
    J_output = L_r(u_A)  −  L_r(Σ_i u_i)            （模型输出交互）

三项都在**同一帧**上按可见坐标取欧氏范数，再对帧取平均。

平方损失（另起名字，不与上面混用）
--------------------------------
    R(u) = ‖r+u‖² / n_vis           （n_vis = 可见坐标维数）
    N = R(u_A) − R(0) − Σ_i [R(u_i) − R(0)]         总非加性
    G = ‖Σ_i u_i‖² − Σ_i ‖u_i‖²                     几何交互（单区输出变化的内积）
    O = R(u_A) − R(Σ_i u_i)                          输出交互
    恒等式：N = G + O（逐帧精确）
注意 `‖u_A − Σ u_i‖²` 只是 **O 的一个组成项**：
    O = ‖u_A − Σu_i‖² + 2⟨r + Σu_i, u_A − Σu_i⟩

上下文差异项（可选）
------------------
若"单区风险"用的是**孤立单区**预测 `f_{ {i} }`（而不是同一完整布局下的
留一 `f_{S−i}`），必须再加一项上下文差异：

    C = mean_i [ R(f_{S−i}) − R(f_{ {i} }) ]

本模块同时算它，用于量化"上下文"到底有多大。

C3.3 形状诊断（符号必须分清）
---------------------------
记 `risk(k) = R(读出集合大小 k)`、`gain(k) = R(0) − R(k)`（读出收益）、
`damage(k) = R(k) − R(k_max)`（相对满读出的损伤）。

- 单调性（读出越多越好）：`S1 ⊆ S2 ⇒ R(S1) ≥ R(S2)`
- 次模性（收益递减）：`R(A)+R(B) ≥ R(A∪B)+R(∅)`  ⇔ `J_loss ≤ 0`
- 平均损伤曲线凹性：`damage(k)` 的**割线斜率**随 k 递减。
  ⚠ 非等距 k 网格上普通二阶差分 `R(k+1)−2R(k)+R(k−1)` 无意义（步长不同），
  必须用割线斜率或按步长归一化的差分。

用法
----
>>> rows = decompose(preds, target, visible, u_list_keys=[...])
>>> rows["euclid"], rows["squared"], rows["context"]
"""
import json
import os

import numpy as np

R, C, NJ = 192, 84, 14
DIAG = float(np.hypot(R, C))


# ------------------------------------------------------------------ IO
def save_predictions(path, records, meta=None):
    """保存名义/单区/联合预测 + 目标 + 标识（供 C3 复算与 R77-C 继承）。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    stack = {k: [] for k in ("pred", "target", "visible", "frame_id", "sid")}
    man = {"version": "r77-c3-v2", "items": [], "meta": meta or {}}
    for i, r in enumerate(records):
        for k in stack:
            stack[k].append(np.asarray(r[k]))
        man["items"].append({"i": i, "layout": [int(x) for x in r["layout"]],
                             "subset": [int(x) for x in r["subset"]],
                             "pert": str(r.get("pert", "subset"))})
    arrs = {k: np.stack(v).astype(np.float32 if k in ("pred", "target", "visible")
                                  else np.int64) for k, v in stack.items()}
    np.savez_compressed(path, **arrs)
    with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    return path


def load_predictions(path):
    z = np.load(path)
    man = json.load(open(os.path.splitext(path)[0] + ".json", encoding="utf-8"))
    out = []
    for it in man["items"]:
        i = it["i"]
        out.append({"layout": it["layout"], "subset": it["subset"], "pert": it["pert"],
                    "pred": z["pred"][i], "target": z["target"][i],
                    "visible": z["visible"][i], "frame_id": z["frame_id"][i],
                    "sid": z["sid"][i]})
    return out, man


# ------------------------------------------------------------------ 基础量
def _mask(visible):
    """(n,14) -> (n,14,1) float，用于按坐标屏蔽。"""
    return (visible > 0).astype(np.float64)[..., None]


def frame_norm(x, m):
    """逐帧可见坐标欧氏范数 (n,)。"""
    return np.sqrt((x ** 2 * m).sum((1, 2)) + 1e-30)


def frame_sq(x, m):
    """逐帧可见坐标平方和 / 维数 (n,)。"""
    n = np.maximum(1.0, m.sum((1, 2)))
    return (x ** 2 * m).sum((1, 2)) / n


def decompose_t05c(preds_S, preds_iso, pred_empty, target, visible, singles):
    """T05-C 原文的**完整**分解（含上下文差异项与 $J_{output}$ 上界）。

    记 S 为完整布局，`preds_S[A]` = 把 A 从 S 里拿掉后的预测（A=() 为名义），
    `preds_iso[(i,)]` = **只测**区域 i 的预测，`pred_empty` = 一个都不测。

        D_S(A) = R(S,A) − R(S,∅)
        I_i    = D_{{i}}({{i}}) = R_∅ − R_{{{i}}}
        C_i    = D_S({{i}})     = R(S,{{i}}) − R_S
        G      = D_S(S)         = R_∅ − R_S
        G − ΣI_i = Σ(C_i − I_i) + J_loss + J_output
        J_loss   = E L(Σu_i) − Σ E L(u_i)
        J_output = E L(u_S) − E L(Σu_i)
        |J_output| ≤ E‖u_S − Σu_i‖

    其中 `L(v)=‖r+v‖−‖r‖`，`r=f_S−y`，`u_i=f_{S−i}−f_S`，`u_S=f_∅−f_S`。
    风险 R 一律为**逐帧欧氏范数再对帧取平均**（与原文一致）。
    """
    m = _mask(visible)
    tgt = np.asarray(target, np.float64)
    pS = np.asarray(preds_S[()], np.float64)
    pE = np.asarray(pred_empty, np.float64)
    joint = tuple(sorted({i for k in singles for i in k}))
    pJ = np.asarray(preds_S[joint], np.float64)

    R = lambda p: frame_norm(np.asarray(p, np.float64) - tgt, m)   # noqa: E731 逐帧

    rS = R(pS)
    R_S = float(rS.mean())
    R_0 = float(R(pE).mean())
    r = pS - tgt
    nr = frame_norm(r, m)

    cR, iR, dR = {}, {}, {}
    for k in singles:
        cR[k] = float(R(preds_S[k]).mean())
        iR[k] = float(R(preds_iso[k]).mean())
        dR[k] = float(R(preds_S[k]).mean())
    D_i = {k: cR[k] - R_S for k in singles}          # C_i
    I_i = {k: R_0 - iR[k] for k in singles}          # I_i

    uS = pE - pS
    us = [np.asarray(preds_S[k], np.float64) - pS for k in singles]
    u_sum = np.sum(us, axis=0)
    L = lambda v: frame_norm(r + v, m) - nr          # noqa: E731
    L_joint = L(uS)
    L_sum = L(u_sum)
    L_each = np.stack([L(u) for u in us], 1)

    J_loss = float(L_sum.mean()) - float(L_each.sum(1).mean())
    J_output = float(L_joint.mean()) - float(L_sum.mean())
    G = R_0 - R_S
    sum_I = float(sum(I_i[k] for k in singles))
    sum_C = float(sum(D_i[k] for k in singles))
    ctx_sum = sum_C - sum_I
    lhs = G - sum_I
    rhs = ctx_sum + J_loss + J_output
    bound = float(frame_norm(uS - u_sum, m).mean())

    return {
        "n_frames": int(len(tgt)), "n_singles": len(singles),
        "R_empty": R_0, "R_nominal": R_S,
        "G": G, "sum_I": sum_I, "sum_C": sum_C,
        "mean_I": sum_I / len(singles), "mean_C": sum_C / len(singles),
        "lhs_G_minus_sumI": lhs,
        "context_sum": ctx_sum, "context_mean": ctx_sum / len(singles),
        "J_loss": J_loss, "J_output": J_output,
        "rhs": rhs, "identity_residual": lhs - rhs,
        "J_output_abs": abs(J_output), "J_output_bound": bound,
        "bound_holds": bool(abs(J_output) <= bound + 1e-12),
        "bound_tightness": (abs(J_output) / bound) if bound > 1e-15 else None,
        "per_single": {str(k): {"C_i": D_i[k], "I_i": I_i[k],
                                "context": D_i[k] - I_i[k]} for k in singles},
    }


def subset_curve(preds_S, target, visible, singles, subset_sizes=None):
    """F_m = E_{|A|=m} D_S(A)：枚举/抽样得到的平均损伤曲线。"""
    m = _mask(visible)
    tgt = np.asarray(target, np.float64)
    R_S = float(frame_norm(np.asarray(preds_S[()], np.float64) - tgt, m).mean())
    by_m = {}
    for A, p in preds_S.items():
        if A == ():
            continue
        by_m.setdefault(len(A), []).append(
            float(frame_norm(np.asarray(p, np.float64) - tgt, m).mean()) - R_S)
    return {str(k): {"F_m": float(np.mean(v)), "n_subsets": len(v),
                     "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
            for k, v in sorted(by_m.items())}


def sharp_interval(F, k):
    """T05-C 的尖锐中间区间（**仅在单调次模成立时**有效）。

    a=F_1, b=F_k ⇒ a + (m−1)(b−a)/(k−1) ≤ F_m ≤ min(m·a, b)，k≥2，1≤m≤k，0≤a≤b≤ka。
    """
    a, b = F.get("1", {}).get("F_m"), F.get(str(k), {}).get("F_m")
    if a is None or b is None:
        return None
    rows = {}
    for m in range(1, k + 1):
        v = F.get(str(m), {}).get("F_m")
        if v is None:
            continue
        lo = a + (m - 1) * (b - a) / (k - 1)
        hi = min(m * a, b)
        rows[str(m)] = {"F_m": v, "lo": float(lo), "hi": float(hi),
                        "inside": bool(lo - 1e-12 <= v <= hi + 1e-12),
                        "slack_lo": float(v - lo), "slack_hi": float(hi - v)}
    return {"a": a, "b": b, "k": int(k),
            "precondition": "0 ≤ a ≤ b ≤ k·a（单调次模）",
            "precondition_holds": bool(0 <= a <= b <= k * a + 1e-12),
            "rows": rows,
            "all_inside": all(r["inside"] for r in rows.values()) if rows else None}


def decompose(preds, target, visible, singles):
    """欧氏 + 平方分解（同一完整布局下的留一，不含孤立单区）。

    preds   : dict[tuple[int,...] -> (n,14,2)]，键是**被移除**的区域下标（升序），
              `()` 为名义。
    singles : 参与求和的单区移除键列表（默认全部单元素键）。
    返回 dict(euclid=..., squared=..., n_frames=...)。
    """
    m = _mask(visible)
    p0 = np.asarray(preds[()], np.float64)
    tgt = np.asarray(target, np.float64)
    r = p0 - tgt
    n = len(tgt)
    # 联合键 = 所有单区的并
    joint = tuple(sorted({i for k in singles for i in k}))
    if joint not in preds:
        raise KeyError("缺少联合预测 %r；preds 的键 = %r"
                       % (joint, sorted(preds.keys())))
    pA = np.asarray(preds[joint], np.float64)
    uA = pA - p0
    us = [np.asarray(preds[k], np.float64) - p0 for k in singles]
    u_sum = np.sum(us, axis=0)

    nr = frame_norm(r, m)
    L_joint = frame_norm(r + uA, m) - nr
    L_sum = frame_norm(r + u_sum, m) - nr
    L_each = np.stack([frame_norm(r + u, m) - nr for u in us], 1)   # (n, n_single)

    e_total = float(L_joint.mean())
    e_single = float(L_each.sum(1).mean())
    J_loss = float(L_sum.mean()) - e_single
    J_output = float(L_joint.mean()) - float(L_sum.mean())
    resid = e_total - (e_single + J_loss + J_output)

    R0 = float(frame_sq(r, m).mean())
    RA = float(frame_sq(r + uA, m).mean())
    Rs = np.stack([frame_sq(r + u, m) for u in us], 1)
    Rsum = float(frame_sq(r + u_sum, m).mean())
    N = RA - R0 - float((Rs - R0).sum(1).mean())
    G = float((frame_sq(u_sum, m) - np.stack([frame_sq(u, m) for u in us], 1).sum(1)).mean())
    O = RA - Rsum
    dnorm = float(frame_sq(uA - u_sum, m).mean())
    cross = float((2.0 * ((r + u_sum) * (uA - u_sum) * m).sum((1, 2))
                   / np.maximum(1.0, m.sum((1, 2)))).mean())

    return {
        "n_frames": int(n),
        "joint_regions_removed": list(joint),
        "n_singles": len(singles),
        "euclid": {"L_total": e_total, "L_single_sum": e_single,
                   "J_loss": J_loss, "J_output": J_output,
                   "identity_residual": resid,
                   "additive_share": (e_single / e_total) if e_total else None,
                   "interaction_share": ((J_loss + J_output) / e_total) if e_total else None},
        "squared": {"R_nominal": R0, "R_joint": RA, "R_sum": Rsum,
                    "nonadditivity_N": N, "geometric_G": G, "output_O": O,
                    "identity_residual": N - (G + O),
                    "output_diff_sq": dnorm, "output_diff_cross": cross,
                    "output_O_check": dnorm + cross},
        "per_single_euclid": [float(x) for x in L_each.mean(0)],
        "per_single_sq_damage": [float(x) for x in (Rs - R0).mean(0)],
    }


def context_term(preds, target, visible, singles):
    """上下文差异项：同一单区"在完整布局里留一" vs "孤立单独测"。

    `preds` 里键 `(i,)` 是 f_{S−i}；孤立预测需另传 `isolated[(i,)]`。
    """
    raise NotImplementedError("请用 context_from_isolated(...)")


def context_from_isolated(preds, isolated, target, visible, singles):
    """C = mean_i [ R(f_{S−i}) − R(f_{ {i} }) ]，正值 = 上下文有帮助。"""
    m = _mask(visible)
    tgt = np.asarray(target, np.float64)
    out = []
    for k in singles:
        i = k[0]
        r_ctx = float(frame_sq(np.asarray(preds[k], np.float64) - tgt, m).mean())
        r_iso = float(frame_sq(np.asarray(isolated[k], np.float64) - tgt, m).mean())
        out.append({"region_index": int(i), "R_in_context": r_ctx,
                    "R_isolated": r_iso, "context_gain": r_ctx - r_iso})
    return {"rows": out, "mean_context_gain": float(np.mean([o["context_gain"] for o in out])),
            "note": "正 = 完整布局里的留一比孤立单区更准（上下文有帮助）"}


def first_order_proxy(preds, target, visible, singles):
    """一阶（可加）代理：用 Σ_i L_r(u_i) 预测 L_r(u_A)，报相对误差。"""
    m = _mask(visible)
    tgt = np.asarray(target, np.float64)
    p0 = np.asarray(preds[()], np.float64)
    r = p0 - tgt
    nr = frame_norm(r, m)
    joint = tuple(sorted({i for k in singles for i in k}))
    L_joint = frame_norm(r + (np.asarray(preds[joint], np.float64) - p0), m) - nr
    L_sum = np.sum([frame_norm(r + (np.asarray(preds[k], np.float64) - p0), m) - nr
                    for k in singles], axis=0)
    den = np.maximum(1e-9, np.abs(L_joint))
    rel = np.abs(L_sum - L_joint) / den
    return {"mean_rel_error": float(rel.mean()),
            "median_rel_error": float(np.median(rel)),
            "mean_abs_error": float(np.abs(L_sum - L_joint).mean()),
            "note": "一阶可加代理对联合损伤的逐帧相对误差"}


# ------------------------------------------------------------ C3.3 形状诊断
def monotonicity(curve):
    """curve: dict(k -> R)。读出越多 R 不应上升。"""
    ks = sorted(curve)
    bad = [{"k1": k1, "k2": k2, "R1": curve[k1], "R2": curve[k2]}
           for k1, k2 in zip(ks[:-1], ks[1:]) if curve[k2] > curve[k1] + 1e-12]
    return {"pass": len(bad) == 0, "violations": bad, "n_pairs": max(0, len(ks) - 1)}


def submodularity(quads):
    """收益递减 ⇔ R(A)+R(B) ≥ R(A∪B)+R(∅) ⇔ J_loss ≤ 0。"""
    rows = []
    for q in quads:
        j = q["R_AB"] - q["R_A"] - q["R_B"] + q["R_0"]
        rows.append({"J_loss": j, "submodular": bool(j <= 0)})
    return {"n": len(rows),
            "n_submodular": sum(1 for r in rows if r["submodular"]),
            "n_supermodular": sum(1 for r in rows if not r["submodular"]),
            "pass": all(r["submodular"] for r in rows), "rows": rows}


def discrete_concavity(curve, equidistant=None):
    """平均损伤曲线的凹性。**非等距 k 网格必须用割线斜率**。

    damage(k) = R(k) − R(k_max)；凹 ⇒ 割线斜率随 k 递减（边际改善递减）。
    只有在网格等距时才额外给普通二阶差分。
    """
    ks = sorted(curve, key=lambda x: float(x))
    if len(ks) < 3:
        return {"pass": None, "note": "需要 >=3 个 k"}
    kmax = ks[-1]
    kn = {k: float(k) for k in ks}
    dmg = {k: curve[k] - curve[kmax] for k in ks}
    slopes = []
    for k1, k2 in zip(ks[:-1], ks[1:]):
        slopes.append({"k1": k1, "k2": k2,
                       "slope": (dmg[k2] - dmg[k1]) / (kn[k2] - kn[k1])})
    bad = [{"seg_from": s["k1"], "seg_to": s["k2"], "slope_increase": float(slopes[i + 1]["slope"] - s["slope"])}
           for i, s in enumerate(slopes[:-1]) if slopes[i + 1]["slope"] > s["slope"] + 1e-12]
    eq = (equidistant if equidistant is not None
          else all((kn[b] - kn[a]) == (kn[ks[1]] - kn[ks[0]])
                   for a, b in zip(ks[:-2], ks[1:-1])))
    out = {"pass": len(bad) == 0, "secant_slopes": slopes, "violations": bad,
           "equidistant": bool(eq),
           "note": "凹性用割线斜率判（非等距网格禁用普通二阶差分）"}
    if eq:
        d1 = [dmg[ks[i + 1]] - dmg[ks[i]] for i in range(len(ks) - 1)]
        out["second_diff"] = [d1[i + 1] - d1[i] for i in range(len(d1) - 1)]
    else:
        out["second_diff"] = None
        out["caveat"] = "k 网格非等距，二阶差分未计算"
    return out


# ------------------------------------------------------------------ 旧接口
def decompose_pair(p0, pA, pB, pAB, target, visible):
    """两区版本（保留给旧调用）。返回平方口径的量，字段名已与欧氏口径分离。"""
    d = decompose({(): p0, (0,): pA, (1,): pB, (0, 1): pAB}, target, visible,
                  singles=[(0,), (1,)])
    sq = d["squared"]
    return {"R_nominal": sq["R_nominal"], "R_dropA": None, "R_dropB": None,
            "R_dropAB": sq["R_joint"],
            "squared_nonadditivity_N": sq["nonadditivity_N"],
            "squared_geometric_G": sq["geometric_G"],
            "squared_output_O": sq["output_O"],
            "euclid_J_loss": d["euclid"]["J_loss"],
            "euclid_J_output": d["euclid"]["J_output"],
            "euclid_identity_residual": d["euclid"]["identity_residual"]}


# ------------------------------------------------------------------ 自检
def _selftest():
    rng = np.random.RandomState(0)
    n = 64
    p0 = rng.randn(n, NJ, 2) * 0.1
    tgt = rng.randn(n, NJ, 2) * 0.1
    u = [rng.randn(n, NJ, 2) * 0.02 for _ in range(4)]
    preds = {(): p0}
    for i in range(4):
        preds[(i,)] = p0 + u[i]
    preds[(0, 1, 2, 3)] = p0 + sum(u) + rng.randn(n, NJ, 2) * 0.005
    vis = np.ones((n, NJ))
    d = decompose(preds, tgt, vis, [(i,) for i in range(4)])
    print("euclid identity residual %.2e" % d["euclid"]["identity_residual"])
    print("squared identity residual %.2e" % d["squared"]["identity_residual"])
    print("O check (diff_sq+cross - O) %.2e"
          % (d["squared"]["output_O_check"] - d["squared"]["output_O"]))
    return d


HERE_ = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    _selftest()

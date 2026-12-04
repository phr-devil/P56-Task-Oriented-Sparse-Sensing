# -*- coding: utf-8 -*-
r"""R68-E · 理论修正与统计口径

R68 要修正 R67 四处不严谨表述，本脚本给出可复核的替代：

1) 偏差恒等式（T1）
   R67:  V_gen(S,r) = V_tr(S,r) + δ(S,r),  δ = b(S) − b(S∪{r}),  b = Ĝ_tr − G
   事实上 b 不是"估计偏差"，而是**总体转移间隙**（同一模型在两个受试者总体上 的 f 差）。
   本脚本用 CACHE66_{train,strict}_v_f*（同一模型 θ、同一批布局、不同受试者总体）直接测 b，
   并核验 δ 与 b 的符号关系（R67 的写法有符号约定问题）。
2) 分辨率（T3）
   把"0.25 px"从断言改为导出量：MDD = (z_{1−α/2m} + z_{power})·se，
   se 由实际配对差的经验标准差给出；报告 m=1/5/20/100 时的 MDD。
3) 统计等价（T4）
   "CI 跨 0"只是未拒绝零假设，不等于等价。改用 TOST（双单侧检验，margin=0.25 px），
   对替换测试与布局对重新判定。

产物：THEORY68.json
"""
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r68_lib as B               # noqa: E402

DEST = B.DEST
MARGIN = 0.25
Z80 = 0.8416


def z_alpha(m, alpha=0.05):
    from math import erf, sqrt
    p = 1 - alpha / (2 * m)
    lo, hi = 0.0, 8.0
    for _ in range(200):
        mid = (lo + hi) / 2
        cdf = 0.5 * (1 + erf(mid / sqrt(2)))
        if cdf < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------- T1
def load_pair(F, kind):
    p = os.path.join(DEST, "CACHE66_%s_v_f%d.pkl" % (kind, F))
    if not os.path.exists(p):
        return None
    return pickle.load(open(p, "rb"))


def t1_identity(folds):
    out = {"per_fold": {}, "summary": {}}
    allb, allmarg = [], []
    for F in folds:
        tr = load_pair(F, "train")
        te = load_pair(F, "strict")
        if tr is None or te is None:
            continue
        common = [k for k in tr if k in te and 0 <= len(k) <= 5]
        rows = []
        for S in common:
            b = tr[S]["mean"] - te[S]["mean"]
            rows.append({"S": list(S), "k": len(S), "b": float(b),
                         "f_tr": float(tr[S]["mean"]), "f_te": float(te[S]["mean"])})
        # 嵌套对：S 与 S∪{r} 同时在表中
        marg = []
        for S in common:
            for r in range(72):
                if r in S:
                    continue
                T = tuple(sorted(list(S) + [r]))
                if T in tr and T in te:
                    V_tr = tr[S]["mean"] - tr[T]["mean"]
                    V_gen = te[S]["mean"] - te[T]["mean"]
                    bS = tr[S]["mean"] - te[S]["mean"]
                    bT = tr[T]["mean"] - te[T]["mean"]
                    marg.append({"S": list(S), "r": r, "V_tr": float(V_tr),
                                 "V_gen": float(V_gen), "delta": float(V_gen - V_tr),
                                 "bS": float(bS), "bT": float(bT),
                                 "bS_minus_bT": float(bS - bT)})
        if marg:
            d = np.array([m["delta"] for m in marg])
            bb = np.array([m["bS_minus_bT"] for m in marg])
            out["per_fold"]["f%d" % F] = {
                "n_level": len(rows), "n_marg": len(marg),
                "b_mean": float(np.mean([r["b"] for r in rows])),
                "b_sd": float(np.std([r["b"] for r in rows], ddof=1)),
                "b_by_k": {str(k): [float(np.mean([r["b"] for r in rows if r["k"] == k])),
                                    int(sum(1 for r in rows if r["k"] == k))]
                           for k in sorted({r["k"] for r in rows})},
                "delta_mean": float(d.mean()),
                "delta_sd": float(d.std(ddof=1)),
                "same_as_bS_minus_bT": bool(np.allclose(d, -bb, atol=1e-9)),
                "same_as_plus": bool(np.allclose(d, bb, atol=1e-9)),
                "corr_delta_bgap": float(np.corrcoef(d, bb)[0, 1]) if len(d) > 2 else None}
            allb += [r["b"] for r in rows]
            allmarg += list(d)
    if allb:
        out["summary"] = {"b_mean": float(np.mean(allb)), "b_sd": float(np.std(allb, ddof=1)),
                          "delta_mean": float(np.mean(allmarg)),
                          "delta_sd": float(np.std(allmarg, ddof=1)),
                          "n": len(allmarg)}
    return out


# ---------------------------------------------------------------- 语义检查
def t3_resolution(folds):
    """MDD：用替换测试的配对差经验 se 标定。"""
    import r65_layout as LY  # noqa
    deltas = {}
    for F in folds:
        p = os.path.join(DEST, "XEVAL67B_f%d.json" % F)
        if not os.path.exists(p):
            continue
        b = json.load(open(p, encoding="utf-8"))
        sid = np.asarray(b["subj"])
        usid = np.unique(sid)
        for k in ("k5", "k6", "k12"):
            e = b["eval"][k]
            if "alt/sub%d" % int(k[1:]) not in e or "r67/task_plain" not in e:
                continue
            def sm(nm):
                fe = np.asarray(e[nm]["frame_err"], float)
                return np.array([np.nanmean(fe[sid == s]) for s in usid])
            d = sm("r67/task_plain") - sm("alt/sub%d" % int(k[1:]))
            deltas.setdefault(k, []).append(d)
    out = {"mdd": {}, "se": {}}
    for k, lst in deltas.items():
        d = np.concatenate(lst)
        se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
        out["se"][k] = {"se": se, "n_subj": int(len(d)), "sd": float(np.std(d, ddof=1))}
        out["mdd"][k] = {str(m): (z_alpha(m) + Z80) * se for m in (1, 5, 20, 100)}
    return out


def t4_tost(folds):
    """TOST：Δ ∈ (−0.25, +0.25) 视为等价。"""
    pairs = [("r67/task_plain", "r66/energy"), ("r67/task_plain", "r66/task_strict"),
             ("r67/task_lcb", "r67/task_plain"), ("r67/task_seeded_lcb", "r67/task_plain"),
             ("r67/task_plain", "r66/task_p16")]
    ks = (1, 4, 5, 6, 8, 12)
    out = {}
    for A, Bn in pairs:
        for k in ks:
            ds = []
            for F in folds:
                p = os.path.join(DEST, "XEVAL67_f%d.json" % F)
                if not os.path.exists(p):
                    continue
                b = json.load(open(p, encoding="utf-8"))
                e = b["eval"].get("k%d" % k)
                if not e or A not in e or Bn not in e:
                    ds = []
                    break
                sid = np.asarray(b["subj"])
                usid = np.unique(sid)

                def sm(nm):
                    fe = np.asarray(e[nm]["frame_err"], float)
                    return np.array([np.nanmean(fe[sid == s]) for s in usid])
                ds.append(sm(A) - sm(Bn))
            if not ds:
                continue
            d = np.concatenate(ds)
            r = B.tost(d, MARGIN)
            out["%s|%s|k%d" % (A, Bn, k)] = {"delta": r[0], "ci90": [r[1], r[2]],
                                            "equiv": r[3], "n": int(len(d))}
    return out


def main():
    folds = [0, 1, 2, 3, 4]
    res = {"margin_px": MARGIN,
           "T1_identity": t1_identity(folds),
           "T3_resolution": t3_resolution(folds),
           "T4_tost": t4_tost(folds)}
    json.dump(res, open(os.path.join(DEST, "THEORY68.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(res["T1_identity"]["summary"], ensure_ascii=False))
    for F, v in res["T1_identity"]["per_fold"].items():
        print(" %s b=%.3f±%.3f  δ=%.3f±%.3f  δ==−bgap:%s  δ==+bgap:%s  corr=%.3f"
              % (F, v["b_mean"], v["b_sd"], v["delta_mean"], v["delta_sd"],
                 v["same_as_bS_minus_bT"], v["same_as_plus"], v["corr_delta_bgap"]))
    print("T3 se:", {k: round(v["se"], 4) for k, v in res["T3_resolution"]["se"].items()})
    for k, v in res["T3_resolution"]["mdd"].items():
        print("  MDD %s:" % k, {m: round(x, 3) for m, x in v.items()})
    eq = sum(1 for v in res["T4_tost"].values() if v["equiv"])
    print("T4: %d/%d 对在 ±0.25 px 内等价" % (eq, len(res["T4_tost"])))


if __name__ == "__main__":
    main()

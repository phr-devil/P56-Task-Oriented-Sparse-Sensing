# -*- coding: utf-8 -*-
r"""R72 · 交叉解码器结果分析（读 XDEC72_*.json，零前向）。

回答三个问题：
  Q1 机制：四类扰动在**线性解码器**上的量级序与配对方向，是否与 JAPI（R71）一致？
  Q2 迁移：同一批布局的损伤排序，跨解码器相关有多高（ρ(JAPI, ridge)）？
  Q3 选择：`nomopt` 是否仍是 Pareto 最优？扰动感知重排是否仍净亏？外部强基线赢不赢？

输出 XDECANA72.json
"""
import json
import os

import numpy as np

import r70_sig as SG

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
EPS_EQ = 0.25
NJ = 14
DIAG = 209.57


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def arr(xs):
    return np.array([np.nan if x is None else float(x) for x in xs], float)


def spear(a, b):
    a, b = arr(a), arr(b)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return np.nan
    ra = np.argsort(np.argsort(a[ok]))
    rb = np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def pear(a, b):
    a, b = arr(a), arr(b)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def V(row, cond, side="T"):
    d = row[side].get(cond) or {}
    return {int(k): float(v) for k, v in d.items() if v is not None}


def grp(row, group, side="T", rules=None):
    keys = [c for c in row[side] if row["group"].get(c) == group]
    if rules is not None:
        keys = [c for c in keys if row["rule"].get(c) in rules]
    return keys


def aggmax(row, group, side="T", rules=None):
    """该组内逐受试者最差（px），返回 {sid: val}。"""
    out = {}
    for c in grp(row, group, side, rules):
        for s, v in V(row, c, side).items():
            out[s] = max(out.get(s, -1e9), v)
    return out


def pctdiff(a, b):
    """逐受试者 (a-b)/b*100，仅取公共受试者。"""
    ks = sorted(set(a) & set(b))
    return np.array([(a[s] - b[s]) / b[s] * 100.0 for s in ks]), ks


def diff(a, b):
    ks = sorted(set(a) & set(b))
    return np.array([a[s] - b[s] for s in ks]), ks


def ppdiff(a, b, nom):
    """R77：百分点差 = 100*(a-b)/nominal（**共同名义分母**）。

    与 `pctdiff`（以 b 为分母的相对变化）严格区分。零分母跳过并计数。
    """
    ks = sorted(set(a) & set(b) & set(nom))
    vals, used = [], []
    for s in ks:
        if not nom[s]:
            continue
        vals.append(100.0 * (a[s] - b[s]) / nom[s])
        used.append(s)
    return np.array(vals, float), used


def load_japi(folds):
    """JAPI 侧读数：E69（nom/whole）+ FIN71（sel/unseen）+ FAIL71（fail），k=4 全池 34。"""
    out = {}
    for F in folds:
        E = jl(os.path.join(DEST, "E69_f%d.json" % F))["k"]["k4"]["full"]
        fin = jl(os.path.join(DEST, "FIN71_f%d.json" % F))["rows"]
        fl = jl(os.path.join(DEST, "FAIL71_f%d.json" % F))["rows"]
        rows = []
        for i, e in enumerate(E):
            T = e["T"]
            nom = T["nom"]["err"]
            sh = [v["err"] for k, v in T.items() if k.startswith("sh") and v["err"] is not None]
            fT = fin[i]["T"]
            sel = [v["err"] for k, v in fT.items()
                   if v.get("group") in ("sel", "unseen") and v.get("rule") in ("alt", "blk", "tail")
                   and v["err"] is not None]
            kT = fl[i]["T"]
            fail = [v["err"] for v in kT.values()
                    if v.get("rule") in ("alt", "blk") and v["err"] is not None]
            rows.append({"layout": e["layout"],
                         "nom": nom,
                         "whole": (max(sh) - nom) / nom * 100 if sh and nom else None,
                         "partial": (max(sel) - nom) / nom * 100 if sel and nom else None,
                         "fail": (max(fail) - nom) / nom * 100 if fail and nom else None})
        out[F] = rows
    return out


def main():
    folds = [0, 1, 2, 3, 4]
    data = {}
    for ft in ("mean", "rich", "mean_aug2", "mean_aug2_mask", "pool"):
        p = os.path.join(DEST, "XDEC72_%s.json" % ft)
        if os.path.exists(p):
            d = jl(p)
            fs = [F for F in d.get("folds", []) if str(F) in d.get("fold", {})]
            if len(fs) >= 5:                      # 只接受 5 折齐备的产物
                data[ft] = d
            else:
                print("  跳过 %s（只有 %d 折）" % (ft, len(fs)))
    if not data:
        raise SystemExit("XDEC72 缺失")
    JAPI = load_japi(folds)
    out = {"folds": folds, "decoders": list(data.keys()),
           "metric_definitions": {
               "pair_fail_minus_partial_pp":
                   "100*(R_fail - R_partial)/R_nominal，逐受试者配对后取均值（R77 修正口径）",
               "pair_zm_minus_partial_pp":
                   "100*(R_zeromean - R_partial)/R_nominal，同上（R77 修正口径）",
               "pair_fail_minus_partial_relpct":
                   "100*(R_fail - R_partial)/R_partial（R72 旧口径，保留追溯，勿当百分点）",
               "pair_zm_minus_partial_relpct":
                   "100*(R_zeromean - R_partial)/R_partial（R72 旧口径）",
               "whole/partial/zeromean/fail":
                   "各自相对 nom 的百分比变化 100*(R_c - R_nom)/R_nom（未变）",
           },
           "version": "r77"}

    # ---------------------------------------------------------------- §A 名义精度
    print("== §A 名义精度（评估侧，逐受试者均值，px）==")
    print("   %-6s %-6s %8s %8s %8s" % ("feats", "k", "ridge", "JAPI", "比值"))
    a_out = {}
    for ft, d in data.items():
        fs = [F for F in d["folds"] if str(F) in d["fold"]]
        for kk in d["ks"]:
            rv, jv = [], []
            for F in fs:
                rows = d["fold"][str(F)]["k"]["k%d" % kk]["rows"]
                rv += [r["T_mean"]["nom"] for r in rows]
                if kk == 4:
                    jv += [x["nom"] for x in JAPI[F]]
            m = float(np.mean(rv))
            jm = float(np.mean(jv)) if jv else float("nan")
            a_out["%s|k%d" % (ft, kk)] = {"ridge": m, "japi": jm,
                                          "ratio": (m / jm if np.isfinite(jm) and jm else None)}
            print("   %-6s %-6d %8.2f %8.2f %8.2f" % (ft, kk, m, jm, m / jm if jm else np.nan))
    print("   ⇒ 岭解码器名义差 1.4–1.6×（信息瓶颈是「线性 + 区均值」，不是容量）")
    out["nominal"] = a_out

    # ---------------------------------------------------------------- §A2 零信息基线
    print("\n== §A2 同口径的零信息基线（常数均值姿态，训练侧估计）==")
    import r56_lib as L
    ds = L.Data()
    Yj = ds.J.reshape(len(ds.J), NJ * 2).astype(np.float64) / DIAG
    Vj = ds.V
    cb = []
    for F in folds:
        tr, te = ds.folds(5, 0)[F]
        mu = Yj[tr].mean(0)
        P = np.tile(mu, (len(te), 1))
        d = np.linalg.norm(P.reshape(len(P), NJ, 2) - Yj[te].reshape(len(te), NJ, 2),
                           axis=-1) * DIAG
        d = np.where(Vj[te] > 0, d, np.nan)
        cb.append(float(np.nanmean(np.nanmean(d, axis=1))))
    zi = float(np.mean(cb))
    nk4 = a_out.get("mean|k4", {}).get("ridge")
    out["zero_info_baseline_px"] = {"per_fold": cb, "mean": zi,
                                    "ridge_mean_k4": nk4,
                                    "gain_vs_zero_pct": (100.0 * (zi - nk4) / zi if nk4 else None)}
    print("   常数均值姿态：%s ⇒ %.2f px" % (" ".join("%.1f" % x for x in cb), zi))
    if nk4:
        print("   岭(mean,k=4) = %.2f px ⇒ 只比零信息好 %.0f%%；JAPI(15.4) 好 %.0f%%"
              % (nk4, 100 * (zi - nk4) / zi, 100 * (zi - 15.358) / zi))
        print("   ⇒ 这是解读线性解码器损伤结构的**前提**：它本来就没学到多少")

    # ---------------------------------------------------------------- §B Q1 机制
    print("\n== §B Q1 四类扰动的量级（%Δ vs 标称，逐受试者配对后平均）==")
    b_out = {}
    for ft, d in data.items():
        fs = [F for F in d["folds"] if str(F) in d["fold"]]
        for kk in d["ks"]:
            rec = {"whole": [], "partial": [], "zeromean": [], "fail": [], "fail1": []}
            pair_fp, pair_zp, rel_fp, rel_zp = [], [], [], []
            for F in fs:
                rows = d["fold"][str(F)]["k"]["k%d" % kk]["rows"]
                for r in rows:
                    nom = V(r, "nom")
                    w = aggmax(r, "whole")
                    p_ = aggmax(r, "sel", rules=("alt", "blk"))
                    p2 = aggmax(r, "unseen", rules=("tail",))
                    for s, v in p2.items():
                        p_[s] = max(p_.get(s, -1e9), v)
                    z = aggmax(r, "zm")
                    f_ = aggmax(r, "fail", rules=("alt", "blk"))
                    f1 = aggmax(r, "fail", rules=("one",))
                    for nm, dd in (("whole", w), ("partial", p_), ("zeromean", z),
                                   ("fail", f_), ("fail1", f1)):
                        x, _ = pctdiff(dd, nom)
                        if len(x):
                            rec[nm].append(float(np.nanmean(x)))
                    # R77 修复：百分点差用共同名义分母 nom；相对变化（旧口径）另存
                    if f_ and p_:
                        x, _ = ppdiff(f_, p_, nom)
                        if len(x):
                            pair_fp.append(float(np.nanmean(x)))
                        x2, _ = pctdiff(f_, p_)
                        if len(x2):
                            rel_fp.append(float(np.nanmean(x2)))
                    if z and p_:
                        x, _ = ppdiff(z, p_, nom)
                        if len(x):
                            pair_zp.append(float(np.nanmean(x)))
                        x2, _ = pctdiff(z, p_)
                        if len(x2):
                            rel_zp.append(float(np.nanmean(x2)))
            row = {nm: (float(np.nanmean(v)) if v else None) for nm, v in rec.items()}
            # 主指标（R77 起）：百分点差 / 名义误差
            row["pair_fail_minus_partial_pp"] = float(np.nanmean(pair_fp)) if pair_fp else None
            row["pair_zm_minus_partial_pp"] = float(np.nanmean(pair_zp)) if pair_zp else None
            # 旧口径（R72 原样保留，便于追溯；名称明确写 relpct = 相对变化）
            row["pair_fail_minus_partial_relpct"] = float(np.nanmean(rel_fp)) if rel_fp else None
            row["pair_zm_minus_partial_relpct"] = float(np.nanmean(rel_zp)) if rel_zp else None
            row["ratio_fail_partial"] = (row["fail"] / row["partial"]
                                         if row["fail"] and row["partial"] else None)
            row["n"] = len(rec["whole"])
            b_out["%s|k%d" % (ft, kk)] = row
            print("   %-5s k=%-2d n=%3d  whole %+6.2f%%  partial %+6.2f%%  zeromean %+6.2f%%  "
                  "fail %+6.2f%%  fail1 %+5.2f%%  |  fail−partial %+5.2f pp  zm−partial %+5.2f pp  ×%.2f"
                  % (ft, kk, row["n"], row["whole"] or np.nan, row["partial"] or np.nan,
                     row["zeromean"] or np.nan, row["fail"] or np.nan, row["fail1"] or np.nan,
                     row["pair_fail_minus_partial_pp"] or np.nan,
                     row["pair_zm_minus_partial_pp"] or np.nan,
                     row["ratio_fail_partial"] or np.nan))
    print("   ⇒ 与 JAPI（R71，k=12/m=6：移动 +5.1%、净零 +8.0%、丢失 +23.9%，×4.6）对照看量级序")
    out["q1_magnitude"] = b_out

    # ---------------------------------------------------------------- §C Q2 跨解码器
    print("\n== §C Q2 同一批布局（k=4，34 候选 × 5 折）的损伤排序，跨解码器相关 ==")
    c_out = {}
    for ft, d in data.items():
        rec = {}
        fs = [F for F in d["folds"] if str(F) in d["fold"]]
        for axis in ("nom", "whole", "partial", "fail"):
            xs, ys = [], []
            for F in fs:
                rows = d["fold"][str(F)]["k"]["k4"]["rows"]
                pool = [r for r in rows if r["name"].startswith("pool")]
                for i, r in enumerate(pool):
                    jr = JAPI[F][i]
                    nom = V(r, "nom")
                    if axis == "nom":
                        xs.append(r["T_mean"]["nom"])
                        ys.append(jr["nom"])
                        continue
                    if axis == "whole":
                        rid = aggmax(r, "whole")
                    elif axis == "partial":
                        rid = aggmax(r, "sel", rules=("alt", "blk"))
                        q = aggmax(r, "unseen", rules=("tail",))
                        for s, v in q.items():
                            rid[s] = max(rid.get(s, -1e9), v)
                    else:
                        rid = aggmax(r, "fail", rules=("alt", "blk"))
                    x, _ = pctdiff(rid, nom)
                    xs.append(float(np.nanmean(x)) if len(x) else np.nan)
                    ys.append(jr[axis] if jr[axis] is not None else np.nan)
            rec[axis] = {"n": len(xs), "spearman": spear(xs, ys), "pearson": pear(xs, ys)}
            print("   %-5s %-8s n=%3d  ρ=%+0.3f  r=%+0.3f"
                  % (ft, axis, rec[axis]["n"], rec[axis]["spearman"], rec[axis]["pearson"]))
        c_out[ft] = rec
    print("   ⇒ 若 ρ(whole)/ρ(fail) 明显为正，则「布局的脆弱性」不是某个解码器的产物")
    out["q2_transfer"] = c_out

    # ---------------------------------------------------------------- §D Q3 选择
    print("\n== §D Q3 同一候选池内的选择竞争（设计侧选、评估侧评，Δ vs nomopt，px）==")
    METHODS = ("nomopt", "plainrob", "partialrob", "failrob", "rob6")
    AXES = ("nom", "whole", "partial_unseen", "zeromean", "fail")
    d_out = {}
    for ft, d in data.items():
        fs = [F for F in d["folds"] if str(F) in d["fold"]]
        for kk in d["ks"]:
            picks = {m: [] for m in METHODS}
            for F in fs:
                rows = d["fold"][str(F)]["k"]["k%d" % kk]["rows"]
                nomD = [r["D_mean"]["nom"] for r in rows]
                i_nom = int(np.argmin(nomD))

                def score(fn):
                    s = []
                    for r in rows:
                        b = r["D_mean"]["nom"]
                        v = []
                        for nm, dd in fn(r).items():
                            if b:
                                v.append((dd - b) / b * 100)
                        s.append(max(v) if v else np.inf)
                    return np.array(s, float)

                wD = lambda r: {"w": max([r["D_mean"][c] for c in grp(r, "whole", "D")] or [np.nan])}
                pD = lambda r: {"p": max([r["D_mean"][c] for c in grp(r, "sel", "D", ("alt", "blk"))]
                                         + [r["D_mean"][c] for c in grp(r, "unseen", "D", ("tail",))])}
                fD = lambda r: {"f": max([r["D_mean"][c] for c in grp(r, "fail", "D", ("alt", "blk"))])}
                sc = {"nomopt": np.array(nomD, float), "plainrob": score(wD),
                      "partialrob": score(pD), "failrob": score(fD),
                      "rob6": score(lambda r: dict(wD(r), **pD(r)))}
                for m in METHODS:
                    picks[m].append((F, int(np.argmin(sc[m])) if np.isfinite(sc[m]).any() else i_nom))
            # 评估
            acc = {m: {a: [] for a in AXES} for m in METHODS}
            for m in METHODS:
                for F, i in picks[m]:
                    rows = d["fold"][str(F)]["k"]["k%d" % kk]["rows"]
                    i0 = int(np.argmin([r["D_mean"]["nom"] for r in rows]))
                    r, r0 = rows[i], rows[i0]
                    nom, nom0 = V(r, "nom"), V(r0, "nom")
                    for a, fn in (("nom", lambda x, y, z=nom, z0=nom0: diff(V(x, "nom"), V(y, "nom"))),
                                  ("whole", lambda x, y: diff(aggmax(x, "whole"), aggmax(y, "whole"))),
                                  ("partial_unseen", lambda x, y: diff(
                                      aggmax(x, "unseen", rules=("tail",)),
                                      aggmax(y, "unseen", rules=("tail",)))),
                                  ("zeromean", lambda x, y: diff(aggmax(x, "zm"), aggmax(y, "zm"))),
                                  ("fail", lambda x, y: diff(
                                      aggmax(x, "fail", rules=("alt", "blk")),
                                      aggmax(y, "fail", rules=("alt", "blk"))))):
                        dv, _ = fn(r, r0)
                        if len(dv):
                            acc[m][a].append(dv)
            rec = {"pick_idx": {m: [i for _, i in picks[m]] for m in METHODS}, "sig": {}}
            print("   [%s k=%d] %-10s %8s %8s %8s %8s %8s" %
                  (ft, kk, "方法", "nom", "whole", "partial", "zm", "fail"))
            for m in METHODS:
                vals = {a: (float(np.nanmean(np.concatenate(v))) if v else None)
                        for a, v in acc[m].items()}
                rec[m] = vals
                print("   %-16s %-10s %+8.3f %+8.3f %+8.3f %+8.3f %+8.3f"
                      % ("", m, *(vals[a] if vals[a] is not None else np.nan for a in AXES)))
                for a in AXES:
                    if m == "nomopt":
                        continue
                    v = acc[m][a]
                    if len(v) >= 3:
                        c = SG.contrast(v, 25, "%s|k%d|%s|%s" % (ft, kk, m, a))
                        rec["sig"]["%s|%s" % (m, a)] = c
            d_out["%s|k%d" % (ft, kk)] = {m: rec.get(m) for m in METHODS}
            d_out["%s|k%d" % (ft, kk)]["sig"] = rec["sig"]
            d_out["%s|k%d" % (ft, kk)]["pick_idx"] = rec["pick_idx"]
    out["q3_selection"] = d_out

    # ---------------------------------------------------------------- §E 外部基线
    print("\n== §E 外部强基线 vs 池内 nomopt（同一线性解码器，评估侧）==")
    e_out = {}
    for ft, d in data.items():
        fs = [F for F in d["folds"] if str(F) in d["fold"]]
        for kk in d["ks"]:
            rec = {}
            for F in fs:
                rows = d["fold"][str(F)]["k"]["k%d" % kk]["rows"]
                i0 = int(np.argmin([r["D_mean"]["nom"] for r in rows]))
                r0 = rows[i0]
                for r in rows:
                    if not (r["name"] in ("energy", "grid", "fps", "rand", "qr", "kmeans")
                            or r["name"].startswith("pool")):
                        continue
                    nm = r["name"] if not r["name"].startswith("pool") else None
                    if nm is None:
                        continue
                    dv, _ = diff(V(r, "nom"), V(r0, "nom"))
                    rec.setdefault(nm, []).append(float(np.nanmean(dv)) if len(dv) else np.nan)
                    rec.setdefault("_nom_" + nm, []).append(r["T_mean"]["nom"])
            rec["pool_nomopt_nom"] = [float(np.mean([d["fold"][str(F)]["k"]["k%d" % kk]["rows"][
                int(np.argmin([r["D_mean"]["nom"] for r in
                               d["fold"][str(F)]["k"]["k%d" % kk]["rows"]]))]["T_mean"]["nom"]
                for F in fs]))]
            e_out["%s|k%d" % (ft, kk)] = {k: (float(np.nanmean(v)) if isinstance(v, list) and v else v)
                                          for k, v in rec.items()}
            print("   [%s k=%d] nomopt %.2f px | /" % (ft, kk, e_out["%s|k%d" % (ft, kk)]["pool_nomopt_nom"]),
                  "  ".join("%s %+.2f" % (k, v) for k, v in e_out["%s|k%d" % (ft, kk)].items()
                            if k in ("energy", "grid", "fps", "rand", "qr", "kmeans")
                            and isinstance(v, float)))
    out["q4_external"] = e_out

    # ---------------------------------------------------------------- §F 判定旗标
    print("\n== §F 判定（跨解码器是否复现 R71 的三条机制主张）==")
    flags = {}
    for key, row in b_out.items():
        flags[key] = {
            "fail_gt_partial": bool((row["pair_fail_minus_partial_pp"] or -1) > 0),
            "zm_gt_partial": bool((row["pair_zm_minus_partial_pp"] or -1) > 0),
            "zm_gt_partial_relpct": bool((row.get("pair_zm_minus_partial_relpct") or -1) > 0),
            "ratio": row["ratio_fail_partial"]}
        print("   %-12s 丢失>移动 %s (×%.2f)   净零>同向 %s (%+.2f pp)"
              % (key, "✓" if flags[key]["fail_gt_partial"] else "✗",
                 flags[key]["ratio"] or np.nan,
                 "✓" if flags[key]["zm_gt_partial"] else "✗",
                 row["pair_zm_minus_partial_pp"] or np.nan))
    out["flags"] = flags

    # R77：不覆盖冻结的 XDECANA72.json；新口径写入 XDECANA77.json
    name = os.environ.get("R77_XDEC_OUT", "XDECANA77.json")
    tmp = os.path.join(DEST, name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(DEST, name))
    print("\nsaved " + name + "（R72 冻结版 XDECANA72.json 未改动）")


if __name__ == "__main__":
    main()

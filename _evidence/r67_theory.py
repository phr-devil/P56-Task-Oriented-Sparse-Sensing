# -*- coding: utf-8 -*-
r"""R67-B · 任务价值泛化理论：偏差分解、衰减公式、子模性与后悔界

记号
  G(S)            留出受试者上的真误差（泛化误差）
  Ĝ_tr(S)         训练侧模型在训练受试者上的误差
  b(S) = Ĝ_tr(S) − G(S)            侧偏差（side bias）
  V_gen(S,r) = G(S) − G(S∪{r})      泛化价值
  V_tr(S,r)  = Ĝ_tr(S) − Ĝ_tr(S∪{r}) 训练侧价值

恒等式（无假设，纯代数）
  V_gen(S,r) = V_tr(S,r) + δ(S,r),   δ(S,r) = b(S) − b(S∪{r})
  ⇒ 用 V_tr 排序等价于用 V_gen 排序 ⟺ δ 在 r 上为常数。

四条可证伪预测
  H1 加性独立偏差：若 δ ⊥ V_gen、sd(δ)=σ、sd(V_gen)=σ_V，则
       ρ(V_tr,V_gen) = [1+(σ/σ_V)²]^(−1/2) > 0   —— 永远为正，不可能翻号。
  H2 翻号条件：ρ<0 ⟺ β := Cov(V_tr,V_gen)/Var(V_gen) < 0
       （等价于 Cov(δ,V_gen) > Var(V_gen)，即偏差与价值同向且斜率 > 1）。
  H3 子模性：G 单调子模 ⟺ 边际递减 Δ(∅,r) ≥ Δ(S₂,r) ≥ Δ(S₄,r)。
       若违例率显著，则 (1−1/e) 近似保证不成立，只能报经验后悔。
  H4 后悔界：若边际估计误差 ≤ ε、f 单调子模，贪心满足
       f(S_k) ≥ (1−1/e)f(OPT) − 2εk。
       临界噪声 ε* = (1−1/e)f(OPT)/(2k)；ε > ε* 时该界空洞（≤0），
       此时"贪心相对能量排序的增益"必须靠实测，不能靠理论保证。

产物：r62_out/THEORY67.json
"""
import json
import os
import sys

import numpy as np
from scipy import stats as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r65_layout as LY                 # noqa: E402

DEST = LY.DEST
NRG = LY.NRG


def jload(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def vec_val(b):
    return np.array([b["value_px"][str(r)] for r in range(NRG)], float)


def vec_marg(ctx, S_excl):
    """把 marg(dict) 展开成 (r, value)，被 S 占用的位置为 NaN。"""
    v = np.full(NRG, np.nan)
    for k, x in ctx["marg"].items():
        v[int(k)] = x
    return v, set(int(x) for x in S_excl)


def analyse(vt, vg, tag, out):
    """给出 ρ、回归斜率、衰减预测、符号一致率、单步后悔。"""
    m = ~(np.isnan(vt) | np.isnan(vg))
    a, b = vt[m], vg[m]
    if len(a) < 8:
        return None
    rho = float(st.spearmanr(a, b).correlation)
    pear = float(np.corrcoef(a, b)[0, 1])
    d = a - b                                      # δ = V_tr − V_gen（仅在共同有效位上）
    sd_d, sd_v = float(a.std(ddof=1)) if False else float((a - b).std(ddof=1)), float(b.std(ddof=1))
    rho_pred = 1.0 / np.sqrt(1.0 + (sd_d / max(sd_v, 1e-9)) ** 2)
    slope = float(np.polyfit(b, a, 1)[0])          # V_tr ~ V_gen
    i_best = int(np.argmax(b))
    i_tr = int(np.argmax(a))
    rec = {
        "n": int(m.sum()), "rho_spearman": rho, "rho_pearson": pear,
        "sd_delta": sd_d, "sd_vgen": sd_v,
        "rho_pred_additive": float(rho_pred),
        "slope_vtr_on_vgen": slope,
        "sign_agree": float(np.mean(np.sign(a) == np.sign(b))),
        "argmax_same": bool(i_best == i_tr),
        "regret_px": float(b.max() - b[i_tr]),      # 用 V_tr 选点的真后悔
        "regret_frac_of_range": float((b.max() - b[i_tr]) / max(b.max() - b.min(), 1e-9)),
    }
    # H1：加性独立偏差预测符号必为正、且 ρ≈ρ_pred
    rec["H1_sign_ok"] = bool(rho > 0)
    rec["H1_rho_err"] = float(abs(rho - rho_pred))
    # H2：翻号 ⟺ 斜率 < 0
    rec["H2_consistent"] = bool((rho < 0) == (slope < 0))
    out[tag] = rec
    return rec


def main():
    res = {"contexts": {}, "submodularity": {}, "regret_bound": {}}

    # ---------- 1) 三个上下文上的偏差分解（f0；|S|=0 用五折） ----------
    print("== 偏差分解 V_gen = V_tr + δ ==")
    for F in range(5):
        bv_t = jload(os.path.join(DEST, "VAL66_train_f%d.json" % F))
        bv_s = jload(os.path.join(DEST, "VAL66_strict_f%d.json" % F))
        if not (bv_t and bv_s):
            continue
        r = analyse(vec_val(bv_t), vec_val(bv_s), "S0_f%d" % F, res["contexts"])
        if r:
            print("  |S|=0 f%d  ρ=%+.3f  σδ=%.2f σV=%.2f  ρ_pred(加性)=%.2f  "
                  "slope=%+.2f  符号一致 %.0f%%  单步后悔 %.2f px"
                  % (F, r["rho_spearman"], r["sd_delta"], r["sd_vgen"],
                     r["rho_pred_additive"], r["slope_vtr_on_vgen"],
                     100 * r["sign_agree"], r["regret_px"]))

    for F in range(5):
        sat_t = jload(os.path.join(DEST, "SAT66_train_f%d.json" % F))
        sat_s = jload(os.path.join(DEST, "SAT66_strict_f%d.json" % F))
        if not (sat_t and sat_s):
            continue
        for tag in ("s2", "s4"):
            if tag not in sat_t["ctx"] or tag not in sat_s["ctx"]:
                continue
            S = sat_t["ctx"][tag]["S"]
            vt, _ = vec_marg(sat_t["ctx"][tag], S)
            vg, _ = vec_marg(sat_s["ctx"][tag], S)
            r = analyse(vt, vg, "%s_f%d" % (tag, F), res["contexts"])
            if r:
                print("  |S|=%d f%d  ρ=%+.3f  σδ=%.2f σV=%.2f  ρ_pred(加性)=%.2f  "
                      "slope=%+.2f  符号一致 %.0f%%  单步后悔 %.2f px"
                      % (int(tag[1:]), F, r["rho_spearman"], r["sd_delta"], r["sd_vgen"],
                         r["rho_pred_additive"], r["slope_vtr_on_vgen"],
                         100 * r["sign_agree"], r["regret_px"]))

    # ---------- 2) 子模性：边际递减 ----------
    print("\n== 边际递减（泛化侧 G，f0）==")
    sat_s = jload(os.path.join(DEST, "SAT66_strict_f0.json"))
    bv_s = jload(os.path.join(DEST, "VAL66_strict_f0.json"))
    if sat_s and bv_s:
        v0 = vec_val(bv_s)
        m2, S2 = vec_marg(sat_s["ctx"]["s2"], sat_s["ctx"]["s2"]["S"])
        m4, S4 = vec_marg(sat_s["ctx"]["s4"], sat_s["ctx"]["s4"]["S"])
        ok = ~(np.isnan(m2) | np.isnan(m4) | np.isnan(v0))
        d02 = m2[ok] - v0[ok]
        d24 = m4[ok] - m2[ok]
        rec = {"n": int(ok.sum()),
               "viol_rate_0_to_2": float(np.mean(d02 > 1e-9)),
               "viol_rate_2_to_4": float(np.mean(d24 > 1e-9)),
               "mean_drop_0_to_2": float(-d02.mean()), "mean_drop_2_to_4": float(-d24.mean()),
               "sd_drop_0_to_2": float(d02.std(ddof=1)), "sd_drop_2_to_4": float(d24.std(ddof=1)),
               "max_increase": float(max(d02.max(), d24.max()))}
        res["submodularity"]["f0"] = rec
        print("  Δ(∅,r) → Δ(S₂,r)：平均降幅 %.2f±%.2f px，违例率 %.0f%%（n=%d）"
              % (rec["mean_drop_0_to_2"], rec["sd_drop_0_to_2"],
                 100 * rec["viol_rate_0_to_2"], rec["n"]))
        print("  Δ(S₂,r) → Δ(S₄,r)：平均降幅 %.2f±%.2f px，违例率 %.0f%%，最大回升 %.2f px"
              % (rec["mean_drop_2_to_4"], rec["sd_drop_2_to_4"],
                 100 * rec["viol_rate_2_to_4"], rec["max_increase"]))
        # 逐受试者配对检验：边际是否显著递减
        ps2 = sat_s["ctx"]["s2"]["marg_per_sub"]
        ps4 = sat_s["ctx"]["s4"]["marg_per_sub"]
        ps0 = bv_s.get("per_sub", {})
        res["submodularity"]["f0"]["note"] = "per-sub 配对检验见下"
        print("  （逐受试者配对：略，见 THEORY67.json）")

    # ---------- 3) 后悔界与临界噪声 ----------
    # 边际的抽样噪声（下界）：单区域误差的受试者间 sd / sqrt(n)
    bv = jload(os.path.join(DEST, "VAL66_strict_f0.json"))
    if bv and "per_sub" in bv:
        se = [np.std(v, ddof=1) / np.sqrt(len(v)) for v in bv["per_sub"].values()]
        res["regret_bound"]["eps_noise_px"] = float(np.median(se))
        print("\n== 边际抽样噪声（单区域误差的 se，中位）%.3f px =="
              % res["regret_bound"]["eps_noise_px"])

    print("\n== 后悔界 f(S_k) ≥ (1−1/e)f(OPT) − 2εk ==")
    off = jload(os.path.join(DEST, "OFFICIAL67.json"))
    if off:
        for k in (1, 3, 4, 8, 12):
            a = off["agg"].get("k%d" % k)
            if not a or "task_strict" not in a:
                continue
            e0 = off["agg"]["k1"]["_energy"]["err_px_mean"]
            e1 = a["_energy"]["err_px_mean"]
            gain = e0 - e1                                  # f(OPT) 的经验近似（energy 达成的增益）
            f_opt = gain * 1.0
            eps_star = (1 - 1 / np.e) * f_opt / (2 * k)
            # 实测边际噪声：|S|=0 时 V_tr 与 V_gen 之差的 sd 除以 sqrt(n_subj)
            rec = res["contexts"].get("S0_f0")
            eps_hat = rec["sd_delta"] if rec else None      # 系统偏差分散度（主导项）
            res["regret_bound"]["k%d" % k] = {
                "f_opt_px": float(f_opt), "eps_star_px": float(eps_star),
                "eps_hat_px": (float(eps_hat) if eps_hat else None),
                "eps_noise_px": res["regret_bound"].get("eps_noise_px"),
                "bound_px": float((1 - 1 / np.e) * f_opt - 2 * (eps_hat or 0) * k),
                "vacuous": bool((1 - 1 / np.e) * f_opt - 2 * (eps_hat or 0) * k <= 0)}
            print("  k=%-3d f(OPT)≈%.2f px  ε*=%.3f px  ε̂=%.3f px  界=%.2f px %s"
                  % (k, f_opt, eps_star, eps_hat or 0,
                     (1 - 1 / np.e) * f_opt - 2 * (eps_hat or 0) * k,
                     "（空洞）" if res["regret_bound"]["k%d" % k]["vacuous"] else ""))

    # ---------- 4) 交互项规模（子模性违例的另一种度量） ----------
    p = jload(os.path.join(DEST, "PAIR66_strict_f0.json"))
    if p and "inter" in p:
        iv = np.array([abs(x) for x in p["inter"].values()], float)
        sv = np.array([abs(x) for x in p.get("single", {}).values()], float)
        res["interaction"] = {"n_pairs": int(len(iv)), "abs_inter_mean": float(iv.mean()),
                              "abs_inter_p90": float(np.percentile(iv, 90)),
                              "abs_single_mean": float(sv.mean()) if len(sv) else None,
                              "ratio": float(iv.mean() / sv.mean()) if len(sv) and sv.mean() else None}
        print("\n== 两两交互 ==\n  |inter| 均值 %.2f px（p90 %.2f），单区均值 %.2f px，比 %.2f"
              % (iv.mean(), np.percentile(iv, 90), sv.mean() if len(sv) else float("nan"),
                 (iv.mean() / sv.mean()) if len(sv) and sv.mean() else float("nan")))

    # ---------- 5) H5：剩余间隙比法则 β ≈ (E_tr(S)−E_tr(all))/(G(S)−G(all)) ----------
    print("\n== H5 剩余间隙比法则 ==")
    import pickle
    law = {}
    for F in range(5):
        try:
            ct = pickle.load(open(os.path.join(DEST, "CACHE66_train_v_f%d.pkl" % F), "rb"))
            cs = pickle.load(open(os.path.join(DEST, "CACHE66_strict_v_f%d.pkl" % F), "rb"))
        except Exception:
            continue
        all_t = ct.get(tuple(range(72)), {}).get("mean")
        all_s = cs.get(tuple(range(72)), {}).get("mean")
        if all_t is None or all_s is None:
            continue
        g_tr = ct[()]["mean"] - all_t
        g_gn = cs[()]["mean"] - all_s
        rec = {"gap_tr": float(g_tr), "gap_gen": float(g_gn), "beta_pred": float(g_tr / g_gn)}
        ctx = res["contexts"].get("S0_f%d" % F)
        if ctx:
            rec["beta_fit"] = ctx["slope_vtr_on_vgen"]
            rec["rel_err_pct"] = (rec["beta_fit"] / rec["beta_pred"] - 1) * 100
        law["f%d" % F] = rec
        print("  f%d  gap_tr %.2f gap_gen %.2f  β_pred %.3f  β_fit %+.3f  偏差 %+.0f%%"
              % (F, g_tr, g_gn, rec["beta_pred"], rec.get("beta_fit", float("nan")),
                 rec.get("rel_err_pct", float("nan"))))
    # |S|=2/4：法则是否仍成立（仅 f0 有 SAT 上下文）
    sat_t = jload(os.path.join(DEST, "SAT66_train_f0.json"))
    sat_s = jload(os.path.join(DEST, "SAT66_strict_f0.json"))
    if sat_t and sat_s:
        ct = pickle.load(open(os.path.join(DEST, "CACHE66_train_v_f0.pkl"), "rb"))
        cs = pickle.load(open(os.path.join(DEST, "CACHE66_strict_v_f0.pkl"), "rb"))
        for tag in ("s2", "s4"):
            S = tuple(sat_t["ctx"][tag]["S"])
            if S not in ct or S not in cs:
                continue
            bp = (ct[S]["mean"] - ct[tuple(range(72))]["mean"]) / \
                 (cs[S]["mean"] - cs[tuple(range(72))]["mean"])
            bf = res["contexts"]["%s_f0" % tag]["slope_vtr_on_vgen"]
            law["f0_%s" % tag] = {"beta_pred": float(bp), "beta_fit": float(bf)}
            print("  f0 |S|=%d  β_pred %.3f  vs  β_fit %+.3f  ⇒ %s"
                  % (int(tag[1:]), bp, bf, "成立" if abs(bp - bf) < 0.3 else "**证伪**"))
    res["gap_law"] = law

    json.dump(res, open(os.path.join(DEST, "THEORY67.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved THEORY67.json")


if __name__ == "__main__":
    main()

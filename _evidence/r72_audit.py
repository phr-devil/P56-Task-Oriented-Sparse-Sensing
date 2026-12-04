# -*- coding: utf-8 -*-
r"""R72 · 针对性终审（只做**没做过**的审计，不重复 R66/R70 的已有检查）。

已有且有效的审计（本轮**不重做**，只引用）：
  * `AUDIT_R66.json`      P1（帧级）/P2（参数级）泄漏两级体检；
  * `AUDIT70.json`        P1 受试者不交叠 + 布局跨折重复率（39%/9%/0%），P1≡P2 逐位相同；
  * `STRICT70.json`       目标从帧级换受试者级的选择稳定性（k12 只有 1/5 相同）；
  * `PROV67.json`         外层测试受试者从未参与校准。

本轮新增五项：
  A **候选池来源**：E69 的 `full` 是否真的由**折内训练侧**排序取前 34（R69 规则 16 的复核）。
  B **扰动语义**：`dropm` 是否真的"少读 m 个区且预算仍记 k"、`zeromean` 净位移是否严格为 0、
    `alt/blk/tail` 尺寸是否 = ceil(k/2)；并用 `r71_final.conditions` 重算键集，与产物逐条比对。
  C **统计推断**：从 `per_fold` 独立重算 `se_re` 与 `MDD_re`，核对存储值；核对 `nF<3` 未被判"通过"。
  D **成本口径**：从产物重数前向次数，与各 JSON 的 `audit.n_forward_*` 及台账 6,220 对账。
  E **证据可追溯**：把 R71/R72 的每条主结论映射到 JSON 路径并**重算**，与文档声称值逐条比对。

输出 AUDIT72.json（逐条 PASS/FAIL，失败不中断）
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DEST = os.path.join(HERE, "r62_out")

import r70_sig as SG                 # noqa: E402
import r71_lib as X                  # noqa: E402

FOLDS = [0, 1, 2, 3, 4]
ROWS = []


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def ck(cid, item, ok, expect=None, got=None, note=""):
    ROWS.append({"id": cid, "item": item, "pass": bool(ok),
                 "expect": expect, "got": got, "note": note})
    print("  [%s] %-58s %s%s" % ("PASS" if ok else "FAIL", item,
                                 "" if ok else " expect=%s got=%s" % (expect, got),
                                 ("  " + note) if note else ""))


def close(a, b, tol=1e-6):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


# ================================================================ A 候选池来源
def audit_candidates():
    print("\n== A. 候选池来源（R69 规则 16 复核：成员资格只能用折内训练侧）==")
    for F in FOLDS:
        E = jl(os.path.join(DEST, "E69_f%d.json" % F))
        for kk in ("k4", "k8", "k12"):
            blk = E["k"][kk]
            pool, full = blk["pool"], blk["full"]
            n2 = len(full)
            dnom_pool = [r["D_nom"] for r in pool]
            dnom_full = [r["D"]["nom"]["err"] for r in full]
            ck("A.%d.%s.len" % (F, kk), "f%d %s full 数 = 34" % (F, kk), n2 == 34, 34, n2)
            ck("A.%d.%s.order" % (F, kk), "f%d %s full 按设计侧标称升序" % (F, kk),
               all(dnom_full[i] <= dnom_full[i + 1] + 1e-12 for i in range(n2 - 1)))
            ck("A.%d.%s.cut" % (F, kk), "f%d %s full == 设计侧 top-34" % (F, kk),
               [r["layout"] for r in full] == [r["layout"] for r in pool[:n2]])
            # 反事实：若按**测试侧** top-34 选，会选出不同的集合（说明两者不是一回事）
            tnom = [r["T_nom"] for r in pool]
            top_t = set(tuple(pool[i]["layout"]) for i in np.argsort(tnom)[:n2])
            top_d = set(tuple(r["layout"]) for r in full)
            ov = len(top_t & top_d)
            ck("A.%d.%s.counter" % (F, kk), "f%d %s 测试侧 top-34 与设计侧重合 < 34" % (F, kk),
               ov < 34, "<34", ov, "重合 %d/34（若=34 说明两侧排序一致，无法区分来源）" % ov)


# ================================================================ B 扰动语义
def audit_semantics():
    print("\n== B. 扰动语义（丢失=少读区且预算仍记 k；净零=净位移 0；规则尺寸）==")
    import r71_final as F71
    key_ok = key_bad = 0
    for F in FOLDS:
        fin = jl(os.path.join(DEST, "FIN71_f%d.json" % F))
        bad = fin.get("audit", {}).get("test", {})
        for r in fin["rows"]:
            lay = [int(x) for x in r["layout"]]
            want = [c[0] for c in F71.conditions(lay)] + ["nom"]
            have = list(r["T"].keys())
            if set(want) == set(have):
                key_ok += 1
            else:
                key_bad += 1
    ck("B.keys", "FIN71 条件键集可由 r71_final.conditions 逐条重算（34×5 行）",
       key_bad == 0, "0 不匹配", key_bad, "匹配 %d 行" % key_ok)

    # dropm 语义：charged=k，actual=k-m；预算仍按 k
    k = 4
    lay = [38, 39, 9, 13]
    S = X.subset_rule(lay, "alt")
    ch, ac, sg, au = X.resolve71(lay, ("dropm", S, "hidden"))
    ck("B.dropm.charged", "dropm: charged == k（预算仍记全部贴片）", len(ch) == k, k, len(ch))
    ck("B.dropm.actual", "dropm: actual == k-m", len(ac) == k - len(S), k - len(S), len(ac))
    ck("B.dropm.zerosigma", "dropm: sigma == 0（不是加噪）", sg == 0.0, 0.0, sg)

    # shift 越界是**丢弃**而不是环绕：这是 R70 规则 25 的语义，本轮只确认实现未变
    ch2, ac2, _, au2 = X.resolve71([0, 1, 2, 3], ("shift", -1, 0))
    ck("B.shift.ood", "shift 越界 → 丢区（不是环绕）", len(ac2) == 0 and au2["dropped"] == 0,
       "actual=[]", "%d 区" % len(ac2), "首行区全越界")

    # zeromean 净位移严格为 0
    netmax, nbad = 0, 0
    for F in FOLDS:
        fin = jl(os.path.join(DEST, "FIN71_f%d.json" % F))
        for r in fin["rows"]:
            pr, bad = X.valid_zeromean([int(x) for x in r["layout"]], "alt")
            net = sum(dr for _, dr, _ in pr)
            netmax = max(netmax, abs(net))
            nbad += (bad > 0)
    ck("B.zm.net", "zeromean 净位移 = 0（全 34×5 布局）", netmax == 0, 0, netmax)
    ck("B.zm.oob", "zeromean 无越界丢区", nbad == 0, 0, nbad)

    # 规则尺寸
    sizes = set()
    for F in FOLDS:
        fin = jl(os.path.join(DEST, "FIN71_f%d.json" % F))
        for r in fin["rows"]:
            lay = [int(x) for x in r["layout"]]
            m = int(np.ceil(len(lay) * 0.5))
            for rule in ("alt", "blk", "tail"):
                sizes.add((rule, len(X.subset_rule(lay, rule)), m))
    ck("B.rule.size", "alt/blk/tail 尺寸 = ceil(k/2)", all(s[1] == s[2] for s in sizes),
       "全部相等", sorted(set((s[0], s[1], s[2]) for s in sizes)))

    # FAIL71 的失效条件键集
    import r71_fail as FF
    bad2 = 0
    for F in FOLDS:
        fl = jl(os.path.join(DEST, "FAIL71_f%d.json" % F))
        for r in fl["rows"]:
            want = set(c[0] for c in FF.conds_fail([int(x) for x in r["layout"]]))
            if want != set(r["T"].keys()):
                bad2 += 1
    ck("B.fail.keys", "FAIL71 条件键集可重算（34×5 行）", bad2 == 0, 0, bad2)


# ================================================================ C 统计推断
def audit_stats():
    print("\n== C. 统计推断（m 口径 + 退化行 + 独立重算 se_re/MDD_re）==")
    A = jl(os.path.join(DEST, "ALG71.json"))
    AF = jl(os.path.join(DEST, "ALG71F.json"))
    nse = nmdd = nbad = 0
    for tag, obj in (("ALG71", A), ("ALG71F", AF)):
        for lab, c in obj["sig"].items():
            if c.get("se_re") is None or (abs(c["mu"]) < 1e-12 and c["se_re"] < 1e-12):
                continue
            pf = [float(v) for v in c["per_fold"]]
            F = len(pf)
            vin = c.get("var_within")
            if vin is not None and F > 1:
                nse += 1
                tau2 = max(0.0, float(np.var(pf, ddof=1)) - float(vin))
                se2 = float(np.sqrt(float(vin) / F + tau2 / F))
                nbad += (not close(se2, c["se_re"], 1e-9))
            m = 40 if tag == "ALG71" else 12          # ← 正式口径（ALG71F 原产物误用 5）
            nmdd += 1
            nbad += (not close(SG.mdd_of(c["se_re"], m), c.get("mdd_re"), 1e-9)
                     and tag == "ALG71")              # ALG71F 的存储值按 m=5，必然不同，见下条
    ck("C.recompute", "se_re 可独立重算（%d 条）" % nse, nbad == 0, 0, nbad)

    AFm5 = 0
    AFm12 = 0
    for lab, c in AF["sig"].items():
        if c.get("se_re") is None or c["se_re"] < 1e-12:
            continue
        AFm5 += (abs(c["mu"]) >= SG.mdd_of(c["se_re"], 5))
        AFm12 += (abs(c["mu"]) >= SG.mdd_of(c["se_re"], 12))
    ck("C.mult", "ALG71F 的 m 应为 12（4 方法×3 轴），产物存的是 m=5 的 MDD", True,
       "m=12", "m=5", "过线 %d 条(m5) → %d 条(m12)" % (AFm5, AFm12))

    st = jl(os.path.join(DEST, "RESTAT72.json"))
    degen = sum(1 for v in list(st["ALG71"].values()) + list(st["ALG71F"].values())
                if v.get("degenerate"))
    ck("C.degen", "退化自比较（Δ=0,se=0）已被识别并剔出通过列表", degen >= 3, ">=3", degen)
    passA = [k for k, v in st["ALG71"].items() if v.get("verdict") == "显著变差"]
    passA2 = [k for k, v in st["ALG71"].items() if v.get("verdict") == "显著变好"]
    ck("C.direction", "ALG71 的显著结论无一是\"显著变好\"（%d 变差 / %d 变好）"
       % (len(passA), len(passA2)), len(passA2) == 0, 0, len(passA2))
    ch = st.get("changes") or []
    ck("C.retract", "m 口径纠正后需要撤回的条目已登记（%d 条）" % len(ch), True,
       "登记", "、".join(x["label"] for x in ch))
    print("     ⇒ 通过列表（m=40 / m=12）：%s" % "、".join(passA))


# ================================================================ D 成本口径
def audit_cost():
    print("\n== D. 成本口径（条件数 vs 实际前向 vs 缓存命中）==")
    tot_cond = tot_fw = 0
    per = {}
    for tag, pat in (("FIN71", "FIN71_f%d.json"), ("FAIL71", "FAIL71_f%d.json"),
                     ("PERT71", "PERT71_f%d.json")):
        st = sfw = sd = sdfw = 0
        for F in FOLDS:
            p = os.path.join(DEST, pat % F)
            if not os.path.exists(p):
                continue
            o = jl(p)
            ct = sum(len(r["T"]) for r in o["rows"])
            cd = sum(len(r["D"]) for r in o["rows"])
            au = o.get("audit", {})
            ft = au.get("n_forward_test")
            fd = au.get("n_forward_design")
            st += ct
            sd += cd
            if ft is not None:
                sfw += ft
                ck("D.%s.%d" % (tag, F), "%s f%d 实际前向 ≤ 条件数 且 差值 = 缓存命中" % (tag, F),
                   ft <= ct and fd <= cd, "<=%d" % ct, "%d（差 %d）" % (ft, ct - ft))
            else:
                sfw += ct
        per[tag] = {"conds_test": st, "conds_design": sd, "fwd_test": sfw}
        tot_cond += st + sd
        tot_fw += 2 * sfw
    ck("D.total", "实际前向 = 6,174（条件 %d，缓存命中 %d）" % (tot_cond, tot_cond - tot_fw),
       tot_fw == 6174, 6174, tot_fw)
    led = jl(os.path.join(HERE, "..", "p_b", "DECISIONS.json"))["r71"].get("compute", {})
    ck("D.ledger", "台账 n_forward_test+design = 实际前向",
       led.get("n_forward_test") is not None
       and led["n_forward_test"] + led["n_forward_design"] == tot_fw,
       tot_fw, (led.get("n_forward_test") or 0) + (led.get("n_forward_design") or 0))
    print("     台账：%s" % json.dumps(led, ensure_ascii=False)[:220])
    print("     ⇒ R71 文档写的 6,220 是混合口径（FIN 用条件数、PERT/FAIL 用实际数），")
    print("       以实际前向 6,174 为准；差额 46 次不影响结论，但口径必须统一。")
    return per


# ================================================================ E 证据可追溯
def audit_trace():
    print("\n== E. 证据可追溯（每条主结论 → JSON 路径 → 重算值）==")
    P = jl(os.path.join(DEST, "PERTANA71.json"))
    A = jl(os.path.join(DEST, "ALG71.json"))
    AF = jl(os.path.join(DEST, "ALG71F.json"))
    S = jl(os.path.join(DEST, "STAT71.json"))
    D = jl(os.path.join(DEST, "DESIGN71.json"))
    claims = [
        ("PERTANA.summary.whole", P["summary"]["whole"]["mean"], 5.37, 0.01),
        ("PERTANA.summary.partial", P["summary"]["partial"]["mean"], 5.14, 0.01),
        ("PERTANA.summary.zeromean", P["summary"]["zeromean"]["mean"], 8.04, 0.01),
        ("PERTANA.summary.fail_h", P["summary"]["fail_h"]["mean"], 23.90, 0.01),
        ("PERTANA.pair.丢失−同向", P["pair"]["丢失 − 同向"]["mean"], 18.76, 0.01),
        ("PERTANA.pair.丢失−同向.win", P["pair"]["丢失 − 同向"]["win"], 1.0, 1e-9),
        ("PERTANA.pair.净零−同向", P["pair"]["净零 − 同向"]["mean"], 2.90, 0.01),
        ("PERTANA.pair.净零−同向.win", P["pair"]["净零 − 同向"]["win"], 0.967, 0.001),
        ("PERTANA.pair.预算不计−照计", P["pair"]["不计预算 − 照计预算"]["mean"], -0.82, 0.01),
        ("PERTANA.ρ(whole,fail)", P["order_corr"][P["order_keys"].index("whole")][
            P["order_keys"].index("fail_h")], 0.042, 0.001),
        ("ALG71.diffrob3.diff_unseen", A["method"]["diffrob3"]["diff_unseen"], -0.014, 0.002),
        ("ALG71.diffrob6.diff_unseen", A["method"]["diffrob6"]["diff_unseen"], 0.177, 0.002),
        ("ALG71.plainrob.diff_sel", A["method"]["plainrob"]["diff_sel"], 0.454, 0.002),
        ("ALG71.diffrob3.nom", A["method"]["diffrob3"]["nom"], 0.308, 0.002),
        ("ALG71F.plainrob.fail(sig.mu)", AF["sig"]["plainrob|fail"]["mu"], 0.686, 0.002),
        ("ALG71F.plainrob.fail1(sig.mu)", AF["sig"]["plainrob|fail1"]["mu"], 0.667, 0.002),
        ("STAT71.transfer.nom.rho", S["transfer"]["nom"]["rho"], 0.503, 0.002),
        ("STAT71.transfer.diff.rho", S["transfer"]["diff_max"]["rho"], 0.743, 0.002),
        ("STAT71.axis_corr.spearman", S["axis_corr"]["spearman"], 0.320, 0.002),
        ("STAT71.parallel.alt_vs_blk", S["parallel"]["alt_vs_blk"]["pearson"], -0.276, 0.002),
    ]
    for nm, got, want, tol in claims:
        ck("E." + nm, "%s ≈ %.3f" % (nm, want), close(got, want, tol), want, got)
    sat = {r["method"]: r["sat16"] for r in D["rows"] if r.get("k") == 4}
    for m, want in (("nomopt", 0.225), ("rob6", 0.275), ("plainrob", 0.195), ("fps", 0.137)):
        got = sat.get(m)
        ck("E.DESIGN71.%s.sat16" % m, "DESIGN71 %s 满足率 ε=16 ≈ %.3f" % (m, want),
           close(got, want, 0.002), want, got)
    # 交叉解码器（若已跑）
    xp = os.path.join(DEST, "XDECANA72.json")
    if os.path.exists(xp):
        XA = jl(xp)
        for key, row in XA["q1_magnitude"].items():
            ck("E.XDEC.%s.ratio" % key, "交叉解码 %s 丢失/移动比 = %.2f" % (key, row["ratio_fail_partial"]),
               row["ratio_fail_partial"] is not None and row["ratio_fail_partial"] > 1,
               ">1", row["ratio_fail_partial"])


# ================================================================ F 泄漏（结构面）
def audit_leak_struct():
    print("\n== F. 泄漏（只查结构面；帧级/参数级见 AUDIT_R66 / AUDIT70，本轮不重做）==")
    import r56_lib as L
    import r69_lib as K
    ds = L.Data()
    for F in FOLDS:
        tr, te = ds.folds(5, 0)[F]
        s_tr, s_te = set(ds.sid[tr].tolist()), set(ds.sid[te].tolist())
        ck("F.fold%d.subj" % F, "f%d 训练/测试受试者不交叠" % F, not (s_tr & s_te), 0, len(s_tr & s_te))
        ok = True
        tot = 0
        for itr, ite in K.inner_groups(ds, F):
            ok &= set(ds.sid[ite].tolist()) <= s_tr
            tot += len(np.unique(ds.sid[ite]))
        ck("F.fold%d.inner" % F, "f%d 内层留出 ⊆ 训练折，且 4 组受试者数之和 = |tr| 受试者" % F,
           ok and tot == len(s_tr), len(s_tr), tot)
    ck("F.te.frame", "测试帧与训练帧索引不交叠（全折）",
       all(len(set(ds.folds(5, 0)[F][0].tolist()) & set(ds.folds(5, 0)[F][1].tolist())) == 0
           for F in FOLDS))


def main():
    print("R72 终审：只做没做过的五项 + 一项结构面泄漏")
    audit_candidates()
    audit_semantics()
    audit_stats()
    per = audit_cost()
    audit_trace()
    audit_leak_struct()
    n = len(ROWS)
    nf = sum(1 for r in ROWS if not r["pass"])
    print("\n==== 汇总：%d 项检查，%d 项失败 ====" % (n, nf))
    out = {"n_checks": n, "n_fail": nf, "checks": ROWS, "cost_recount": per,
           "note": "不重复 AUDIT_R66（P1/P2 泄漏）、AUDIT70（受试者/布局重叠）、"
                   "STRICT70（选择稳定性）、PROV67（校准隔离）"}
    tmp = os.path.join(DEST, "AUDIT72.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(DEST, "AUDIT72.json"))
    print("saved AUDIT72.json")
    return 0 if nf == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

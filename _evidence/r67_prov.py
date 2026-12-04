# -*- coding: utf-8 -*-
r"""R67-A · 工件溯源与正式口径

目的（R67 任务 1）：**正式结果只使用无泄漏工件**，历史泄漏工件降级为诊断。

三段：
 1) 估计器溯源：对每个 fold F，核对
      · 评估模型 M_F = JAPI3_rep_m_f{F} 的训练受试者 == tr_F（与 te_F 不相交）
      · 严格嵌套模型 sn_fF i0..3 的训练受试者 ∩ te_F == ∅（P2 干净）
      · 泄漏估计器所用的 M_f（f≠F）的训练受试者 ∩ te_F != ∅（P2 泄漏，仅作诊断）
 2) 工件清单：按文件 → 估计器 → 状态（official / diagnostic / baseline）分类
 3) 正式表：只用 official 字段重算五折表
      · 折级：逐折相对误差再取折均值
      · 受试者级：逐受试者误差 → 均值 / Q90，与 energy 做配对自助

产物：r62_out/PROV67.json、r62_out/OFFICIAL67.json
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r56_lib as L                     # noqa: E402
import r65_layout as LY                 # noqa: E402
from r66_oof2 import inner_groups       # noqa: E402  纯集合运算

DEST = LY.DEST
KS_SHORT = [1, 2, 3, 4, 5, 6, 8, 10, 12]

# 工件 → (估计器, 状态, 说明)
MANIFEST = [
    ("JAPI3_rep_m_f*", "outer", "official", "外层折模型（训练 tr_F，评估 te_F）"),
    ("JAPI3_sn_f*i*", "strict", "official", "严格嵌套模型（训练 tr_F\\grp_j）"),
    ("JAPI3_ep6_f*", "train-ep6", "diagnostic", "6 轮欠拟合变体（训练侧）"),
    ("JAPI3_ep90_f*", "train-ep90", "diagnostic", "90 轮变体（训练侧）"),
    ("VAL66_strict_f*", "strict", "official", "单区域价值（无泄漏）"),
    ("VAL66_leak_f*", "leak", "diagnostic", "单区域价值（P2 泄漏）"),
    ("VAL66_train_f*", "train", "diagnostic", "单区域价值（训练侧）"),
    ("OOF66_strict_f*", "strict", "official", "贪心序列（无泄漏）"),
    ("OOF66_leak_f*", "leak", "diagnostic", "贪心序列（P2 泄漏）"),
    ("OOF66_train_f*", "train", "diagnostic", "训练侧贪心序列"),
    ("SAT66_strict_f*", "strict", "official", "上下文边际（无泄漏）"),
    ("SAT66_train_f*", "train", "diagnostic", "上下文边际（训练侧）"),
    ("PAIR66_strict_f*", "strict", "official", "两两交互（无泄漏）"),
    ("PAIR66_train_f*", "train", "diagnostic", "两两交互（训练侧）"),
    ("LEAK66_f*", "leak", "diagnostic", "leak vs strict 配对比较"),
    ("CTRL66", "strict", "official", "序列判据零分布对照"),
    ("XEVAL66_f*", "eval", "official", "五折交叉评估（评估模型=M_F，干净）"),
    ("XEVAL66L_f*", "eval", "official", "延伸评估到 k=72"),
    ("LAYBOOT66", "eval", "official", "受试者级配对自助"),
    ("KSTAR66", "eval", "official", "最小读出（仅 energy 全长序列）"),
    ("MIN66_f*", "eval", "official", "静态序列与关节级价值（源=VAL66_strict）"),
    ("ORD66_f*", "mix", "official", "评估用序列包（含 diagnostic 字段，逐字段标注）"),
    ("AUDIT_R66", "audit", "official", "P1/P2 集合审计"),
    ("MECH66", "mix", "official", "机制分解（含 diagnostic 通道）"),
]

# 序列字段 → (估计器, 状态)
FIELD_PROV = {
    "energy": ("baseline", "official"), "uniform": ("baseline", "official"),
    "random0": ("baseline", "official"), "random1": ("baseline", "official"),
    "random2": ("baseline", "official"), "random3": ("baseline", "official"),
    "random4": ("baseline", "official"),
    "task_strict": ("strict", "official"), "task_p16": ("strict", "official"),
    "task_leak": ("leak", "diagnostic"), "task_train": ("train", "diagnostic"),
    "riskw": ("static/strict", "official"), "minimax": ("static/strict", "official"),
}


def subj_err(fe, sid):
    """把逐帧误差聚合成逐受试者均值误差。"""
    fe = np.asarray(fe, float)
    sid = np.asarray(sid)
    out = {}
    for s in np.unique(sid):
        m = sid == s
        out[int(s)] = float(np.nanmean(fe[m]))
    return out


def boot(a, b, n=4000, seed=0):
    """受试者级配对自助：Δ = a − b（正=候选更好），返回均值与 CI。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = a - b
    rs = np.random.RandomState(seed)
    idx = rs.randint(0, len(r), (n, len(r)))
    m = r[idx].mean(1)
    return float(r.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ds = L.Data()
    folds = ds.folds(5, 0)
    res = {"protocol": {
        "dataset": {"n_subj": int(len(np.unique(ds.sid))), "n_frames": int(len(ds.sid))},
        "folds": "5-fold by subject", "eval_model": "JAPI3_rep_m_f{F}",
        "rule": "official 只允许 P2-clean 估计器；leak 类降级为 diagnostic"}}

    # ---------- 1) 溯源核对 ----------
    per_fold = {}
    for F in range(5):
        tr_F, te_F = folds[F]
        st_F = set(ds.sid[tr_F].tolist())
        se_F = set(ds.sid[te_F].tolist())
        row = {"n_tr_subj": len(st_F), "n_te_subj": len(se_F),
               "eval_model_overlap_with_te": len(st_F & se_F)}
        # 严格嵌套：4 个内层模型各自的训练受试者
        ov = []
        for j, (itr, ite) in enumerate(inner_groups(ds, F)):
            s_tr = set(ds.sid[itr].tolist())
            ov.append({"inner": j, "n_tr_subj": len(s_tr),
                       "overlap_te_F": len(s_tr & se_F),
                       "n_holdout_subj": len(set(ds.sid[ite].tolist()))})
        row["strict_models"] = ov
        row["strict_max_overlap"] = max(x["overlap_te_F"] for x in ov)
        # 泄漏估计器：M_f 的 P2 重叠
        lk = []
        for f in range(5):
            if f == F:
                continue
            s_f = set(ds.sid[folds[f][0]].tolist())
            lk.append({"model_f": f, "n_tr_subj": len(s_f),
                       "overlap_te_F": len(s_f & se_F),
                       "frac_of_train": round(len(s_f & se_F) / float(len(s_f)), 4)})
        row["leak_models"] = lk
        per_fold["f%d" % F] = row
    res["provenance"] = per_fold

    # ---------- 2) 清单 ----------
    man = []
    for pat, est, status, note in MANIFEST:
        files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(DEST, pat + ".json")))
        files += sorted(os.path.basename(p) for p in glob.glob(os.path.join(DEST, pat + "*.json")))
        files = sorted(set(files))
        man.append({"pattern": pat, "estimator": est, "status": status,
                    "n_files": len(files), "files": files[:12], "note": note})
    res["manifest"] = man

    # ---------- 3) 正式表 ----------
    off = {"ks_short": KS_SHORT, "fields": FIELD_PROV, "per_fold": {}, "agg": {}}
    subj_tab = {}      # field -> {k: [per-subject paired delta vs energy]}
    for F in range(5):
        p = os.path.join(DEST, "XEVAL66_f%d.json" % F)
        if not os.path.exists(p):
            continue
        b = json.load(open(p, encoding="utf-8"))
        sid = b["subj"]
        tab = {}
        for k in KS_SHORT:
            key = "k%d" % k
            if key not in b["eval"]:
                continue
            d = b["eval"][key]
            base = d["g/energy"]
            if base["union"] != k:
                continue
            row = {"energy_px": base["err"]}
            # 受试者级
            se_e = subj_err(base["frame_err"], sid)
            for name, (est, status) in FIELD_PROV.items():
                kk = "g/" + name
                if kk not in d or d[kk]["union"] != k:
                    continue
                row[name] = {"rel_pct": (d[kk]["err"] / base["err"] - 1) * 100,
                             "est": est, "status": status}
                if status == "official":
                    se_c = subj_err(d[kk]["frame_err"], sid)
                    common = sorted(set(se_e) & set(se_c))
                    subj_tab.setdefault((name, k), []).extend(
                        [se_e[s] - se_c[s] for s in common])
                    row[name]["q90_px"] = float(np.percentile([se_c[s] for s in common], 90))
            row["energy_q90_px"] = float(np.percentile([se_e[s] for s in sorted(se_e)], 90))
            row["n_subj"] = len(se_e)
            tab[key] = row
        off["per_fold"]["f%d" % F] = tab

    # ---- 3b) 并入延伸评估（XEVAL66L：k 到 72，含静态 riskw/minimax）----
    KS_LONG = [16, 20, 24, 36, 48, 72]
    off["ks_long"] = KS_LONG
    for F in range(5):
        p = os.path.join(DEST, "XEVAL66L_f%d.json" % F)
        if not os.path.exists(p):
            continue
        b = json.load(open(p, encoding="utf-8"))
        sid = b.get("subj")
        tab = off["per_fold"].setdefault("f%d" % F, {})
        for k in KS_SHORT + KS_LONG:
            key = "k%d" % k
            d = b["eval"].get(key)
            if not d or "g/energy" not in d:
                continue
            base = d["g/energy"]
            if base["union"] != k:
                continue
            row = tab.get(key, {"energy_px": base["err"]})
            row["energy_px"] = base["err"]
            se_e = subj_err(base["frame_err"], sid) if sid else None
            if se_e:
                row["energy_q90_px"] = float(np.percentile(list(se_e.values()), 90))
                row["n_subj"] = len(se_e)
            for name, (est, status) in FIELD_PROV.items():
                kk = "g/" + name
                if kk not in d or d[kk]["union"] != k:
                    continue
                row[name] = {"rel_pct": (d[kk]["err"] / base["err"] - 1) * 100,
                             "est": est, "status": status}
                if status == "official" and se_e:
                    se_c = subj_err(d[kk]["frame_err"], sid)
                    common = sorted(set(se_e) & set(se_c))
                    subj_tab.setdefault((name, k), []).extend(
                        [se_e[s] - se_c[s] for s in common])
                    row[name]["q90_px"] = float(np.percentile([se_c[s] for s in common], 90))
            tab[key] = row
        off["per_fold"]["f%d" % F] = tab

    # 汇总：折级均值 + 受试者级自助
    agg = {}
    for k in KS_SHORT + KS_LONG:
        row = {}
        base_err, base_q90 = [], []
        for F in range(5):
            t = off["per_fold"].get("f%d" % F, {}).get("k%d" % k)
            if not t:
                continue
            base_err.append(t["energy_px"])
            base_q90.append(t["energy_q90_px"])
        for name, (est, status) in FIELD_PROV.items():
            if status != "official":
                continue
            rel = [off["per_fold"]["f%d" % F]["k%d" % k][name]["rel_pct"]
                   for F in range(5)
                   if off["per_fold"].get("f%d" % F, {}).get("k%d" % k, {}).get(name)]
            if not rel:
                continue
            d = subj_tab.get((name, k), [])
            ent = {"rel_pct_mean": float(np.mean(rel)), "rel_pct_folds": [round(x, 2) for x in rel],
                   "est": est}
            if d:
                m, ci = boot(d, np.zeros(len(d)))
                ent.update({"subj_delta_px": m, "ci95": ci,
                            "frac_subj_better": float(np.mean(np.asarray(d) > 0)),
                            "n_subj_obs": len(d)})
            row[name] = ent
        row["_energy"] = {"err_px_mean": float(np.mean(base_err)),
                          "q90_px_mean": float(np.mean(base_q90))}
        agg["k%d" % k] = row
    off["agg"] = agg

    json.dump(res, open(os.path.join(DEST, "PROV67.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(off, open(os.path.join(DEST, "OFFICIAL67.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # ---------- 打印 ----------
    print("== 溯源 ==")
    for f, r in res["provenance"].items():
        print("  %s  eval_overlap=%d  strict_max_overlap=%d  leak_overlap=%d (%.1f%% of train)"
              % (f, r["eval_model_overlap_with_te"], r["strict_max_overlap"],
                 r["leak_models"][0]["overlap_te_F"],
                 100 * r["leak_models"][0]["frac_of_train"]))
    print("== 正式表（official only，% vs energy）==")
    names = [n for n, (e, s) in FIELD_PROV.items() if s == "official"]
    print("  %-4s" % "k" + "".join("%16s" % n for n in names))
    for k in KS_SHORT + KS_LONG:
        a = agg["k%d" % k]
        line = "  %-4d" % k
        for n in names:
            if n in a:
                line += "%16s" % ("%+.2f%%" % a[n]["rel_pct_mean"])
            else:
                line += "%16s" % "-"
        print(line)
    print("  energy 绝对: " + "  ".join("k%d %.2f/%.1f" % (k, agg["k%d" % k]["_energy"]["err_px_mean"],
                                                           agg["k%d" % k]["_energy"]["q90_px_mean"])
                                      for k in KS_SHORT if "k%d" % k in agg))
    print("== 受试者级自助（official，Δ=energy−候选 px）==")
    for k in KS_SHORT + KS_LONG:
        a = agg["k%d" % k]
        parts = []
        for n in names:
            if n in a and "subj_delta_px" in a[n]:
                parts.append("%s %+.2f[%+.2f,%+.2f]" % (n.replace("task_", ""),
                                                        a[n]["subj_delta_px"],
                                                        a[n]["ci95"][0], a[n]["ci95"][1]))
        if parts:
            print("  k=%-3d %s" % (k, " | ".join(parts)))


if __name__ == "__main__":
    main()

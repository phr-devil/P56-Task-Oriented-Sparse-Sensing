# -*- coding: utf-8 -*-
r"""R67 · 正式结果装配 + 预注册判据裁决

输入：r62_out/XEVAL67_f{0..4}.json（五折、同一评估帧集、逐帧误差 + 受试者 id）
输出：r62_out/RES67.json

四件事：
 1) 正式表：每个序列相对 energy 的相对误差（%），以及受试者级配对自助的像素差与 CI
 2) 采样规模：plain@600 与 R66 strict@1200 的序列前缀一致度（"600 帧够不够"）
 3) 结构：lcb vs plain 的序列差异（不确定性到底改了什么）
 4) 预注册裁决：PRE67.md 的 P1/P2 逐条判定（不成立就写不成立）
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
FOLDS = [0, 1, 2, 3, 4]
CAND = ["r67/task_plain", "r67/task_lcb", "r67/task_seeded_lcb"]
BASE = ["r66/energy", "r66/task_strict", "r66/task_p16", "r66/riskw", "r66/minimax"]


def jload(p, d=None):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else d


def subj_mean(fe, sid):
    fe = np.asarray(fe, float)
    sid = np.asarray(sid)
    us = np.unique(sid)
    return us, np.array([np.nanmean(fe[sid == s]) for s in us])


def boot(dv, n=4000, seed=7):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(dv), (n, len(dv)))
    m = dv[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    data, subj = {}, {}
    for F in FOLDS:
        b = jload(os.path.join(DEST, "XEVAL67_f%d.json" % F))
        if not b:
            print("[warn] fold %d 缺 XEVAL67" % F)
            continue
        data[F] = b
        subj[F] = np.asarray(b["subj"])
    if not data:
        raise SystemExit("没有 XEVAL67_*.json")

    # 只保留五折都有的 k，且要求 union==k（R65 坑 #12）
    ks = None
    for F, b in data.items():
        s = {int(x[1:]) for x in b["eval"]}
        ks = s if ks is None else ks & s
    ks = sorted(ks)
    names = []
    for nm in CAND + BASE:
        if all(("k1" in data[F]["eval"]) and (nm in data[F]["eval"]["k1"]) for F in data):
            names.append(nm)
    print("folds=%s  ks=%s" % (sorted(data), ks))
    print("sequences=%s" % names)
    if not names:
        raise SystemExit("评估文件里没有 r67/* 序列：检查 --orders 组名（应为 r67= 与 r66=）")

    out = {"folds": sorted(data), "ks": ks, "sequences": names,
           "table": {}, "prefix_agree": {}, "cand_diff": {}, "verdict": {}}

    # ---- 1) 正式表 ----
    for k in ks:
        key = "k%d" % k
        row = {}
        for nm in names:
            ok, errs, deltas = True, [], []
            for F in sorted(data):
                r = data[F]["eval"].get(key, {}).get(nm)
                e = data[F]["eval"].get(key, {}).get("r66/energy")
                if not r or not e or r.get("union") != k or e.get("union") != k:
                    ok = False
                    break
                errs.append(r["err"])
                us_a, va = subj_mean(r["frame_err"], subj[F])
                us_b, vb = subj_mean(e["frame_err"], subj[F])
                assert np.array_equal(us_a, us_b)
                deltas.append(vb - va)          # 正 = 候选更好
            if not ok:
                continue
            d = np.concatenate(deltas)
            lo, hi = boot(d)
            row[nm] = {"err_px": float(np.mean(errs)),
                       "rel_vs_energy_pct": float(np.mean(
                           [data[F]["eval"][key][nm]["err"] / data[F]["eval"][key]["r66/energy"]["err"] * 100 - 100
                            for F in sorted(data)])),
                       "delta_px": float(d.mean()), "ci": [lo, hi],
                       "per_fold_rel": [round(data[F]["eval"][key][nm]["err"]
                                              / data[F]["eval"][key]["r66/energy"]["err"] * 100 - 100, 2)
                                        for F in sorted(data)],
                       "win_folds": int(sum(1 for x in deltas if x.mean() > 0))}
        if row:
            out["table"][str(k)] = row

    # ---- 2) 采样规模：plain@600 vs strict@1200 的前缀一致度 ----
    for F in sorted(data):
        o67 = jload(os.path.join(DEST, "ORD67_f%d.json" % F), {}).get("orders", {})
        o66 = jload(os.path.join(DEST, "ORD66_f%d.json" % F), {}).get("orders", {})
        a, b = o67.get("task_plain"), o66.get("task_strict")
        if not a or not b:
            continue
        ent = {}
        for k in (1, 3, 5, 8, 12):
            ent["k%d" % k] = len(set(a[:k]) & set(b[:k]))
        ent["lcp"] = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        ent["plain"] = a[:12]
        ent["strict"] = b[:12]
        out["prefix_agree"]["f%d" % F] = ent
    if out["prefix_agree"]:
        out["prefix_agree_summary"] = {
            "k5_overlap_mean": float(np.mean([v["k5"] for v in out["prefix_agree"].values()])),
            "k12_overlap_mean": float(np.mean([v["k12"] for v in out["prefix_agree"].values()])),
            "lcp_mean": float(np.mean([v["lcp"] for v in out["prefix_agree"].values()])),
            "k1_same": int(sum(1 for v in out["prefix_agree"].values() if v["k1"] == 1)),
        }

    # ---- 3) lcb 改了什么 ----
    dif = {}
    for F in sorted(data):
        o = jload(os.path.join(DEST, "ORD67_f%d.json" % F), {}).get("orders", {})
        p, l = o.get("task_plain"), o.get("task_lcb")
        if not p or not l:
            continue
        for k in (5, 6, 12):
            dif.setdefault("k%d" % k, []).append(len(set(p[:k]) & set(l[:k])))
    out["cand_diff"] = {k: {"overlap_mean": float(np.mean(v)), "per_fold": v}
                        for k, v in dif.items()}

    # ---- 4) 预注册裁决 ----
    t = out["table"]

    def g(k, nm, f="delta_px"):
        return t.get(str(k), {}).get(nm, {}).get(f)

    v = {}
    # P1: task_lcb 在 k=5/6 Δ ≥ 0 px 且 k=12 仍 ≥ +0.3 px（相对 energy）
    d5, d6, d12 = g(5, "r67/task_lcb"), g(6, "r67/task_lcb"), g(12, "r67/task_lcb")
    v["P1"] = {"d5": d5, "d6": d6, "d12": d12,
               "pass": bool(d5 is not None and d6 is not None and d12 is not None
                            and d5 >= 0 and d6 >= 0 and d12 >= 0.3)}
    # P2: LCB 均值不优于 plain，但受试者级 Q90 更好
    q = {}
    for nm in ("r67/task_plain", "r67/task_lcb"):
        vals = []
        for F in sorted(data):
            for k in (5, 6):
                r = data[F]["eval"].get("k%d" % k, {}).get(nm)
                if r:
                    _, vs = subj_mean(r["frame_err"], subj[F])
                    vals.append(np.percentile(vs, 90))
        q[nm] = float(np.mean(vals)) if vals else None
    v["P2"] = {"q90_plain": q.get("r67/task_plain"), "q90_lcb": q.get("r67/task_lcb"),
               "mean_plain_k56": float(np.nanmean([g(5, "r67/task_plain", "err_px"),
                                                   g(6, "r67/task_plain", "err_px")])),
               "mean_lcb_k56": float(np.nanmean([g(5, "r67/task_lcb", "err_px"),
                                                 g(6, "r67/task_lcb", "err_px")]))}
    v["P2"]["pass"] = bool(q.get("r67/task_lcb") is not None
                           and v["P2"]["q90_lcb"] < v["P2"]["q90_plain"]
                           and v["P2"]["mean_lcb_k56"] >= v["P2"]["mean_plain_k56"])
    out["verdict"] = v

    json.dump(out, open(os.path.join(DEST, "RES67.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # ---- 打印 ----
    print("\n== 正式表（相对 energy，负=更好）==")
    print("%-4s" % "k" + "".join("%22s" % n.split("/")[-1] for n in names))
    for k in ks:
        if str(k) not in t:
            continue
        line = "%-4d" % k
        for nm in names:
            r = t[str(k)].get(nm)
            line += "%22s" % ("—" if not r else "%+.2f%% (%+.2f px)" % (r["rel_vs_energy_pct"], r["delta_px"]))
        print(line)

    print("\n== 受试者级配对自助 Δ=energy−cand（px，正=候选更好）==")
    for k in (1, 4, 5, 6, 8, 12):
        if str(k) not in t:
            continue
        print("  k=%-2d " % k + "  ".join(
            "%s %+.2f [%+.2f,%+.2f]" % (nm.split("/")[-1],
                                        t[str(k)][nm]["delta_px"], *t[str(k)][nm]["ci"])
            for nm in CAND if nm in t[str(k)]))

    if out["prefix_agree"]:
        s = out["prefix_agree_summary"]
        print("\n== 采样规模：plain@600 复现 strict@1200 ==")
        print("  首选相同 %d/5 折；top5 重合均 %.1f/5；top12 重合均 %.1f/12；首个分歧位置均 %.1f"
              % (s["k1_same"], s["k5_overlap_mean"], s["k12_overlap_mean"], s["lcp_mean"]))

    print("\n== 预注册裁决 ==")
    for k in ("P1", "P2"):
        print("  %s %s  %s" % (k, "PASS" if v[k]["pass"] else "FAIL",
                               {a: (round(b, 3) if isinstance(b, float) else b)
                                for a, b in v[k].items() if a != "pass"}))
    print("\nsaved RES67.json")


if __name__ == "__main__":
    main()

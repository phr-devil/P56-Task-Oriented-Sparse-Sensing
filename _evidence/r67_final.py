# -*- coding: utf-8 -*-
r"""R67 · 单一口径的最终表（唯一权威数字来源）

背景：R66 的 §1.2 表用 r67_prov.boot（区间偏窄 ~30%），R67 的 §4.1 用另一实现，
两份表若并列会被审稿人抓。本脚本把基线（XEVAL66）与 R67 候选（XEVAL67）合到
一张表里，用**同一个**受试者级配对自助（4000 次、seed=7、五折拼接）。

前置断言：两套 XEVAL 在重叠序列（energy / task_strict）上的 err 必须逐位相同，
否则说明评估帧集不同，拒绝出表。

产物：r62_out/FINAL67.json
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
FOLDS = [0, 1, 2, 3, 4]
NBOOT, SEED = 4000, 7

# (显示名, 来源文件前缀, 文件内键)
SEQ = [
    ("plain", "XEVAL67", "r67/task_plain"),
    ("lcb", "XEVAL67", "r67/task_lcb"),
    ("seeded_lcb", "XEVAL67", "r67/task_seeded_lcb"),
    ("strict", "XEVAL66", "g/task_strict"),
    ("p16", "XEVAL66", "g/task_p16"),
    ("riskw", "XEVAL66", "g/riskw"),
    ("minimax", "XEVAL66", "g/minimax"),
    ("uniform", "XEVAL66", "g/uniform"),
]
RANDOM = ["g/random0", "g/random1", "g/random2", "g/random3", "g/random4"]
REF = {"XEVAL66": "g/energy", "XEVAL67": "r66/energy"}


def jload(p):
    return json.load(open(p, encoding="utf-8"))


def subj_mean(fe, sid):
    fe = np.asarray(fe, float)
    sid = np.asarray(sid)
    return np.array([np.nanmean(fe[sid == s]) for s in np.unique(sid)])


def ci(d, rng):
    idx = rng.integers(0, len(d), (NBOOT, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    A, B, sid = {}, {}, {}
    for F in FOLDS:
        A[F] = jload(os.path.join(DEST, "XEVAL66_f%d.json" % F))
        B[F] = jload(os.path.join(DEST, "XEVAL67_f%d.json" % F))
        assert np.array_equal(A[F]["subj"], B[F]["subj"]), "f%d 受试者顺序不一致" % F
        sid[F] = np.asarray(A[F]["subj"])
    src = {"XEVAL66": A, "XEVAL67": B}

    ks = sorted({int(x[1:]) for x in A[0]["eval"]} & {int(x[1:]) for x in B[0]["eval"]})
    # ---- 断言：重叠序列逐位相同 ----
    for F in FOLDS:
        for k in ks:
            key = "k%d" % k
            for s66, s67 in (("g/energy", "r66/energy"), ("g/task_strict", "r66/task_strict")):
                x = A[F]["eval"].get(key, {}).get(s66, {}).get("err")
                y = B[F]["eval"].get(key, {}).get(s67, {}).get("err")
                if x is not None and y is not None and abs(x - y) > 1e-9:
                    raise SystemExit("f%d %s %s 不一致：%.9f vs %.9f" % (F, key, s66, x, y))
    print("[ok] 两套 XEVAL 在重叠序列上逐位一致（同一评估帧集）")

    rng = np.random.default_rng(SEED)
    out = {"folds": FOLDS, "ks": ks, "n_subj_per_fold": {str(F): int(len(np.unique(sid[F])))
                                                        for F in FOLDS},
           "boot": {"n": NBOOT, "seed": SEED, "unit": "subject", "pooling": "5-fold concat"},
           "table": {}}

    def get(F, prefix, key, k):
        return src[prefix][F]["eval"].get("k%d" % k, {}).get(key)

    for k in ks:
        row, ref_e = {}, {}
        for F in FOLDS:
            ref_e[F] = get(F, "XEVAL66", "g/energy", k)
        for disp, prefix, key in SEQ + [("random", "XEVAL66", None)]:
            errs, rels, deltas, folds_win = [], [], [], 0
            ok = True
            for F in FOLDS:
                re_ = ref_e[F]
                if re_ is None or re_.get("union") != k:
                    ok = False
                    break
                if disp == "random":
                    cands = [get(F, "XEVAL66", x, k) for x in RANDOM]
                    if any(c is None for c in cands):
                        ok = False
                        break
                    # 随机基线口径与 R66 §1.2 一致：先算每个种子的相对值，再对 5 个种子取均值
                    # （不把 5 个种子合成"1 万帧的集成"，那样会把随机基线做强，不是本表要比的量）
                    err = float(np.mean([c["err"] for c in cands]))
                    rel = float(np.mean([c["err"] / re_["err"] * 100 - 100 for c in cands]))
                    errs.append(err)
                    rels.append(rel)          # 单独记，后面直接沿用（不参与 Δ 的自助）
                    deltas.append(np.zeros(1))  # 占位，仅用于长度对齐
                    continue
                else:
                    r = get(F, prefix, key, k)
                    if r is None or r.get("union") != k:
                        ok = False
                        break
                    vc = subj_mean(r["frame_err"], sid[F])
                    err = r["err"]
                vr = subj_mean(re_["frame_err"], sid[F])
                errs.append(err)
                rels.append(err / re_["err"] * 100 - 100)
                d = vr - vc
                deltas.append(d)
                folds_win += int(d.mean() > 0)
            if not ok or not errs:
                continue
            if disp == "random":
                row[disp] = {"err_px": float(np.mean(errs)),
                             "rel_vs_energy_pct": float(np.mean(rels)),
                             "per_fold_rel": [round(x, 2) for x in rels],
                             "ci": None, "delta_px": None, "win_folds": None,
                             "identifiable": None,
                             "note": "5 个随机种子的相对值均值（与 R66 §1.2 同口径），不做配对自助"}
                continue
            d = np.concatenate(deltas)
            lo, hi = ci(d, rng)
            row[disp] = {"err_px": float(np.mean(errs)),
                         "rel_vs_energy_pct": float(np.mean(rels)),
                         "delta_px": float(d.mean()), "ci": [lo, hi],
                         "per_fold_rel": [round(x, 2) for x in rels],
                         "win_folds": folds_win,
                         "identifiable": bool(lo > 0 or hi < 0)}
        if row:
            out["table"][str(k)] = row

    # ---- 预注册判据（用统一 CI 判定） ----
    def cell(k, nm):
        return out["table"].get(str(k), {}).get(nm)

    v = {}
    for nm, ks_ in (("lcb", (5, 6, 12)), ("plain", (5, 6, 12)), ("seeded_lcb", (5, 6, 12))):
        v[nm] = {("%d" % k): cell(k, nm) and {x: round(cell(k, nm)[x], 3) if isinstance(cell(k, nm)[x], float) else cell(k, nm)[x]
                                              for x in ("rel_vs_energy_pct", "delta_px", "ci", "identifiable")}
                 for k in ks_}
    out["verdict"] = v

    json.dump(out, open(os.path.join(DEST, "FINAL67.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # ---- 打印 ----
    names = [d for d, _, _ in SEQ] + ["random"]
    names = [n for n in names if any(n in out["table"].get(str(k), {}) for k in ks)]
    print("\n== 统一口径正式表：相对 energy 的误差变化（负=更好）==")
    print("%-4s" % "k" + "".join("%14s" % n for n in names))
    for k in ks:
        if str(k) not in out["table"]:
            continue
        print("%-4d" % k + "".join("%14s" % ("%+.2f%%" % out["table"][str(k)][n]["rel_vs_energy_pct"]
                                             if n in out["table"][str(k)] else "—") for n in names))
    print("\n== 受试者级配对自助 Δ=energy−cand（px，正=候选更好；* = CI 不含 0）==")
    for k in (1, 3, 4, 5, 6, 8, 12, 16):
        if str(k) not in out["table"]:
            continue
        cells = []
        for n in names:
            r = out["table"][str(k)].get(n)
            if not r:
                continue
            if r.get("ci") is None:
                cells.append("%s %+.2f%%(no CI)" % (n, r["rel_vs_energy_pct"]))
            else:
                cells.append("%s %+.2f[%+.2f,%+.2f]%s" % (n, r["delta_px"], r["ci"][0], r["ci"][1],
                                                          "*" if r["identifiable"] else " "))
        print("  k=%-2d " % k + "  ".join(cells))
    print("\nsaved FINAL67.json")


if __name__ == "__main__":
    main()

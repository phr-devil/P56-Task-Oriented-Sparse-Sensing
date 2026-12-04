# -*- coding: utf-8 -*-
r"""R69 · T1 溯源审计：R68 公共候选集的泄漏通道。

三条待查通道：
  C1 折结构：te_F 是否落进 tr_G（G≠F）——结构上必然成立，是"间接通道"的前提，本身不是泄漏；
  C2 候选集成员资格：X68 的候选列表由 `load_classes(全五折)` 取**并集**后，
     用 `pick()` 按**五折测试侧平均名义误差**排序取 top-cap，再用测试侧平均稳健值补足
     ⇒ 对留出折 F 而言，成员资格直接用到 F 的标签；
  C3 类截断：k=12 时 class_raw>48 的折按测试侧名义排序截断到 48，同源。

本脚本只读既有产物，不改任何证据。
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")


def jl(n):
    with open(os.path.join(DEST, n), encoding="utf-8") as f:
        return json.load(f)


def main():
    out = {"channels": {}, "pool_stats": {}, "contamination": {}, "verdict": {}}

    # ---------------- C1 折结构
    import sys
    sys.path.insert(0, HERE)
    import r56_lib as L
    ds = L.Data()
    fold = {F: ds.folds(5, 0)[F] for F in range(5)}
    c1 = {}
    for F in range(5):
        te = set(int(x) for x in np.unique(ds.sid[fold[F][1]]))
        row = {}
        for G in range(5):
            if G == F:
                continue
            trG = set(int(x) for x in np.unique(ds.sid[fold[G][0]]))
            row["G%d" % G] = len(te & trG)
        c1["F%d" % F] = {"n_te_F": len(te), "in_tr_G": row}
    out["channels"]["C1_fold_structure"] = c1

    # ---------------- C2/C3 候选集成员资格（统一用 sorted-tuple 键）
    pool = {F: jl("POOL68_f%d.json" % F)["per_fold"]["f%d" % F] for F in range(5)}
    xev = {F: jl("X68_f%d.json" % F)["per_fold"]["f%d" % F]["k"] for F in range(5)}

    for k in ("k6", "k12"):
        # POOL68 的类（键 = sorted tuple）
        cls = {}
        nom_by_fold = {}
        for F in range(5):
            d = pool[F]["k"][k]
            cls[F] = {}
            for c in d["class"]:
                key = tuple(sorted(int(x) for x in c["layout"]))
                cls[F][key] = c["nom"]
        union = set()
        for F in range(5):
            union |= set(cls[F])
        # X68 实际评估的键（原序 join）→ 转 sorted tuple
        ev = {F: set(tuple(sorted(int(x) for x in key.split(","))) for key in xev[F][k])
              for F in range(5)}
        common = set.intersection(*ev.values())

        # 复现 pick 的排序：按"出现的折的平均名义"排序取 26
        rows = []
        for key in union:
            noms = [cls[F][key] for F in range(5) if key in cls[F]]
            rows.append((float(np.mean(noms)), key, len(noms)))
        rows.sort()
        top26 = [r[1] for r in rows[:26]]

        rec = {"n_union": len(union), "n_common_evaluated": len(common),
               "pick_top26_matches_common": len(set(top26) & common),
               "n_class_test_side": {("f%d" % F): len(cls[F]) for F in range(5)},
               "frac_common_in_own_class": {},
               "n_candidates_from_own_class_only": {},
               "nom_percentile_in_own_class": {}}
        for F in range(5):
            rec["frac_common_in_own_class"]["f%d" % F] = round(
                len(common & set(cls[F])) / float(len(common)), 3)
            # 只由 fold F 自己的类提供、其它折不含的候选（= 必须用 F 的标签才能进来）
            own_only = set(cls[F]) - set.union(*[set(cls[G]) for G in range(5) if G != F])
            rec["n_candidates_from_own_class_only"]["f%d" % F] = len(own_only & common)
            # 公共集在 F 折的名义位置（相对 F 自己的类最优）
            if common & set(cls[F]):
                best = min(cls[F].values())
                d = [cls[F][c] - best for c in (common & set(cls[F]))]
                rec["nom_percentile_in_own_class"]["f%d" % F] = {
                    "n": len(d), "max_delta_px": round(float(max(d)), 3)}
        out["contamination"][k] = rec

    # ---------------- 全池名义（测试侧）与候选集中位数的对比：证明"筛选发生在结果之后"
    for k in ("k6", "k12"):
        rec = {}
        for F in range(5):
            d = pool[F]["k"][k]
            # 全池名义值未落盘（只存了 class）；用 class 最优 + 池规模描述
            rec["f%d" % F] = {"n_pool": d["n_pool"], "n_class_raw": d["n_class_raw"],
                              "n_class": d["n_class"], "best_nom": round(d["best_nom"], 3),
                              "truncated_by_nominal": d["n_class_raw"] > d["n_class"]}
        out["pool_stats"][k] = rec

    # ---------------- 结论
    c2 = out["contamination"]
    out["verdict"] = {
        "C1": "结构上成立：te_F 的全部受试者都在 tr_G（G≠F）中，间接通道存在",
        "C2": "成立：X68 候选列表由 pick() 按五折**测试侧**平均名义误差排序产生，"
              "因此 fold F 的候选集成员资格用到了 te_F 的标签（k6 证据见 pick_top26_matches_common）",
        "C3": "成立：k12 有 3/5 折的类被按测试侧名义截断到 48",
        "impact": "R68 §5 的 ECR-w 增益（−0.166 px @k6）建立在被测试侧筛选过的候选集上，"
                  "必须用训练侧候选集 + 严格嵌套设计侧打分重做；本结论不否定机制发现（§2 用 POOL68 全池，"
                  "仅用该类做扰动评估，未跨折取交集）",
    }

    json.dump(out, open(os.path.join(DEST, "AUDIT69.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("== C1 折结构（te_F 有多少人同时在 tr_G）==")
    for F in range(5):
        r = out["channels"]["C1_fold_structure"]["F%d" % F]
        print("  F%d: te=%d  in_tr_G=%s" % (F, r["n_te_F"], r["in_tr_G"]))
    print("\n== C2 候选集成员资格 ==")
    for k, rec in out["contamination"].items():
        print(" %s 类并集=%d  实际评估公共=%d  pick_top26∩公共=%d"
              % (k, rec["n_union"], rec["n_common_evaluated"], rec["pick_top26_matches_common"]))
        print("   公共集中属于该折测试侧类的比例：%s" % rec["frac_common_in_own_class"])
        print("   仅由该折自身类提供的候选数：%s" % rec["n_candidates_from_own_class_only"])
        print("   类内名义位置：%s" % rec["nom_percentile_in_own_class"])
    print("\n== 池规模 / 截断 ==")
    for k, rec in out["pool_stats"].items():
        print(" %s %s" % (k, {g: (v["n_pool"], v["n_class"], v["truncated_by_nominal"])
                              for g, v in rec.items()}))
    print("\nVERDICT:")
    for kk, v in out["verdict"].items():
        print("  %s: %s" % (kk, v))
    print("\nsaved AUDIT69.json")


if __name__ == "__main__":
    main()

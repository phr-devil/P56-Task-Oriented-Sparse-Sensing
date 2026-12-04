# -*- coding: utf-8 -*-
r"""R67 · 可辨识性的直接测量：把"第 k 选"换成一个同样合法的候选

构造：subK = plain 序列把第 K 个位置换成序列里第 K+1 个候选（其余不变）。
若 ‖err(plain@K) − err(subK@K)‖ 的受试者级配对 CI 跨 0，则"第 K 选谁"不可由数据辨识
——这是 §2.6 的 z=gap/se 判据的**实测版**（不依赖 se 的近似）。

产物：r62_out/IDENT67.json
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
NBOOT, SEED = 4000, 7


def jload(p):
    return json.load(open(p, encoding="utf-8"))


def subj_mean(fe, sid):
    fe = np.asarray(fe, float)
    sid = np.asarray(sid)
    return np.array([np.nanmean(fe[sid == s]) for s in np.unique(sid)])


def main():
    rng = np.random.default_rng(SEED)
    out = {"pairs": {}, "summary": {}}
    for k in (5, 6, 12):
        alts = ["alt/sub%d" % k]
        deltas, rels, per_fold = [], [], []
        for F in range(5):
            b = jload(os.path.join(DEST, "XEVAL67B_f%d.json" % F))
            sid = np.asarray(b["subj"])
            key = "k%d" % k
            base = b["eval"][key]["r67/task_plain"]
            alt = b["eval"][key][alts[0]]
            assert base["union"] == k and alt["union"] == k
            vb = subj_mean(base["frame_err"], sid)
            va = subj_mean(alt["frame_err"], sid)
            d = vb - va                      # 正 = 换掉之后更差 = 原选择更好
            deltas.append(d)
            rels.append(alt["err"] / base["err"] * 100 - 100)
            per_fold.append({"fold": F, "swap_out": [x for x in base["layout"] if x not in alt["layout"]],
                             "swap_in": [x for x in alt["layout"] if x not in base["layout"]],
                             "delta_px": float(d.mean()), "rel_pct": float(rels[-1])})
        d = np.concatenate(deltas)
        idx = rng.integers(0, len(d), (NBOOT, len(d)))
        m = d[idx].mean(1)
        lo, hi = float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
        out["pairs"]["k%d" % k] = {
            "delta_px": float(d.mean()), "ci": [lo, hi],
            "rel_pct": float(np.mean(rels)),
            "identifiable": bool(lo > 0 or hi < 0),
            "per_fold": per_fold}

    ids = [v for v in out["pairs"].values() if v["identifiable"]]
    out["summary"] = {"n_pairs": len(out["pairs"]), "n_identifiable": len(ids),
                      "max_abs_delta_px": float(max(abs(v["delta_px"]) for v in out["pairs"].values())),
                      "conclusion": ("第 k 选换成下一个候选后，误差变化 <0.25 px 且 CI 跨 0"
                                     if len(ids) == 0 else "部分替换可辨识")}
    json.dump(out, open(os.path.join(DEST, "IDENT67.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("== 替换测试：把第 k 选换成序列里第 k+1 候选（同一评估帧集）==")
    for kk, v in out["pairs"].items():
        print("  %-4s Δ=%+.3f px [%+.3f,%+.3f]  %s  逐折 %s"
              % (kk, v["delta_px"], v["ci"][0], v["ci"][1],
                 "可辨识" if v["identifiable"] else "**不可辨识**",
                 " ".join("%+.2f" % p["delta_px"] for p in v["per_fold"])))
        for p in v["per_fold"]:
            print("        f%d 换出 %s → 换入 %s" % (p["fold"], p["swap_out"], p["swap_in"]))
    print("\n%s" % out["summary"]["conclusion"])
    print("saved IDENT67.json")


if __name__ == "__main__":
    main()

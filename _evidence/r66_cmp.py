# -*- coding: utf-8 -*-
"""R66-B-1 · 泄漏实质性判定：leak（R65 口径）vs strict（严格嵌套）估计器的配对比较。

两者在**同一批帧、同一批受试者**上给出单区域价值，唯一差别是估计模型的参数是否见过 te_F。
因此这是对参数级泄漏的直接受控测量，不需要论证。

统计：
  · 价值向量秩相关（Spearman ρ）与 top-k 重叠
  · 受试者级配对自助：Δv_r = v_strict,r − v_leak,r，逐受试者重抽得到 ρ 的 95% 区间
  · 贪心序列前缀一致度
判据（预先声明，避免事后挑标准）：
  ρ ≥ 0.8 且 top-5 重叠 ≥ 3 且序列前 5 步一致 ≥ 3 ⇒ 判"泄漏实质影响可忽略，保留 R65 结论 + 增列稳健性"
  否则 ⇒ 撤回 R65 的 OOF 数值，改用 strict 口径重报

产物：r62_out/LEAK66_f{fold}.json / LEAK66_SUMMARY.json
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out")


def load(kind, fold):
    p = os.path.join(DEST, "%s_%s_f%d.json" % (kind, "leak", fold))
    return p


def vec(blob):
    return np.array([blob["value_px"][str(r)] for r in range(72)])


def main():
    folds = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["0", "1", "2"])]
    summ = {}
    for F in folds:
        vp = os.path.join(DEST, "VAL66_leak_f%d.json" % F)
        sp = os.path.join(DEST, "VAL66_strict_f%d.json" % F)
        if not (os.path.exists(vp) and os.path.exists(sp)):
            print("[skip f%d] 缺 VAL66" % F)
            continue
        A, B = json.load(open(vp, encoding="utf-8")), json.load(open(sp, encoding="utf-8"))
        va, vb = vec(A), vec(B)
        rho = float(spearmanr(va, vb).correlation)
        oa, ob = np.argsort(-va), np.argsort(-vb)
        top = {k: len(set(oa[:k]) & set(ob[:k])) for k in (1, 3, 5, 8, 12)}
        # 受试者级配对自助（两位点同受试者）
        ids_a = np.array(A["sub_ids"])
        ids_b = np.array(B["sub_ids"])
        assert np.array_equal(ids_a, ids_b), "受试者顺序不一致，无法配对"
        Pa = np.array([A["per_sub"][str(r)] for r in range(72)]).T   # (n_subj, 72)
        Pb = np.array([B["per_sub"][str(r)] for r in range(72)]).T
        rng = np.random.RandomState(0)
        rhos = []
        for _ in range(1000):
            ii = rng.randint(0, len(ids_a), len(ids_a))
            rhos.append(spearmanr(Pa[ii].mean(0), Pb[ii].mean(0)).correlation)
        ci = [float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))]
        # 序列一致度
        seq = {}
        for kind in ("task", "rwv", "dwc", "mode"):
            pa = os.path.join(DEST, "OOF66_leak_f%d.json" % F)
            pb = os.path.join(DEST, "OOF66_strict_f%d.json" % F)
            if os.path.exists(pa) and os.path.exists(pb):
                sa = json.load(open(pa, encoding="utf-8"))["orders"].get(kind, [])
                sb = json.load(open(pb, encoding="utf-8"))["orders"].get(kind, [])
                n = min(5, len(sa), len(sb))
                seq[kind] = {"leak": sa[:12], "strict": sb[:12],
                             "agree_first5": len(set(sa[:n]) & set(sb[:n])),
                             "kendall_first": None}
                try:
                    from scipy.stats import kendalltau
                    m = min(len(sa), len(sb))
                    seq[kind]["kendall"] = float(kendalltau(sa[:m], sb[:m]).correlation)
                except Exception:
                    pass
        res = {"fold": F, "n_subj": int(len(ids_a)),
               "e_none": [A["e_none"], B["e_none"]], "e_all": [A["e_all"], B["e_all"]],
               "rho": rho, "rho_ci95": ci, "top_overlap": top,
               "value_mean_px": [float(va.mean()), float(vb.mean())],
               "value_sd_px": [float(va.std()), float(vb.std())],
               "max_abs_diff_px": float(np.abs(va - vb).max()),
               "seq": seq,
               "verdict": ("immaterial" if (rho >= 0.8 and top[5] >= 3
                                            and all(s["agree_first5"] >= 3 for s in seq.values()))
                           else "material")}
        json.dump(res, open(os.path.join(DEST, "LEAK66_f%d.json" % F), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        summ["f%d" % F] = {k: res[k] for k in ("rho", "rho_ci95", "top_overlap",
                                               "value_mean_px", "verdict")}
        print("f%d ρ=%.3f CI[%.2f,%.2f] top5=%d/5 top12=%d/12 价值均值 %.2f/%.2f px  → %s"
              % (F, rho, ci[0], ci[1], top[5], top[12], va.mean(), vb.mean(), res["verdict"]))
        for kind, s in seq.items():
            print("    %-5s leak %s" % (kind, s["leak"][:6]))
            print("    %-5s stri %s  前5一致 %d/5"
                  % ("", s["strict"][:6], s["agree_first5"]))
    if summ:
        json.dump(summ, open(os.path.join(DEST, "LEAK66_SUMMARY.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print("saved LEAK66_SUMMARY.json (%d folds)" % len(summ))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""R65-C-4 · 布局比较的受试者级配对自助检验。

布局评估不涉及重训 ⇒ 不确定度来自"评估受试者抽样"，不是种子变异。
对每一对布局，在每折上按受试者做配对重抽样（同一受试者的帧一起抽），
统计 mean(Δ)/受试者 的 95% 区间与胜出受试者比例；多折则按折合并（每折独立抽）。

输入：r65_xeval.py --save-frames 产出的 JSON（含 frame_err 与 subj）
产物：LAYBOOT_{tag}.json
"""
import argparse
import json
import os
import sys

import numpy as np

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out")


def boot_pair(a, b, subj, n_boot=2000, seed=0):
    """a,b: 逐帧误差数组；返回 Δ=b−a 的受试者级自助统计（Δ>0 表示 b 更差）。"""
    rng = np.random.RandomState(seed)
    us = np.unique(subj)
    idx = {s: np.where(subj == s)[0] for s in us}
    per = np.array([np.mean(b[idx[s]] - a[idx[s]]) for s in us])
    draws = np.array([np.mean(per[rng.randint(0, len(us), len(us))]) for _ in range(n_boot)])
    return {"n_subj": int(len(us)), "mean_delta": float(np.mean(per)),
            "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "p_gt0": float(np.mean(draws > 0)),
            "frac_subj_b_better": float(np.mean(per < 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="XEVAL_oof_f0.json",
                    help="逗号分隔的 xeval 输出（每个含 --save-frames）")
    ap.add_argument("--pairs", default="oof/task:r63/energy,oof/rwv:r63/energy,"
                                       "oof/task:r63/task,killed/task:r63/energy",
                    help="逗号分隔的 A:B（Δ=B−A，负=A 更好）")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default="LAYBOOT.json")
    a = ap.parse_args()

    files = [f if os.path.isabs(f) else os.path.join(DEST, f) for f in a.files.split(",")]
    blobs = [json.load(open(f, encoding="utf-8")) for f in files]
    for b in blobs:
        if "subj" not in b:
            print("缺 subj：请先用 --save-frames 重跑 xeval"); return
    res = {"files": [os.path.basename(f) for f in files],
           "note": "Δ=B−A（负值=A 更好）；受试者级配对自助，按折独立抽样后合并", "pairs": {}}
    for p in a.pairs.split(","):
        A, B = p.split(":")
        per_k = {}
        for kk in blobs[0]["eval"]:
            rows = []
            for b in blobs:
                if A not in b["eval"][kk] or B not in b["eval"][kk]:
                    continue
                fa = np.array(b["eval"][kk][A]["frame_err"])
                fb = np.array(b["eval"][kk][B]["frame_err"])
                ea, eb = b["eval"][kk][A]["err"], b["eval"][kk][B]["err"]
                rows.append((fa, fb, np.array(b["subj"]), ea, eb))
            if not rows:
                continue
            # 各折算 Δ%，再按折平均（避免折间尺度差异）
            d_pct = [float((np.mean(fb) / np.mean(fa) - 1) * 100) for fa, fb, _, _, _ in rows]
            # 合并自助：每折独立抽受试者，再对各折 Δ% 取平均
            rng = np.random.RandomState(0)
            draws = []
            for _ in range(a.boot):
                vals = []
                for fa, fb, sj, _, _ in rows:
                    us = np.unique(sj)
                    pick = us[rng.randint(0, len(us), len(us))]
                    m = np.concatenate([np.where(sj == s)[0] for s in pick])
                    vals.append((np.mean(fb[m]) / np.mean(fa[m]) - 1) * 100)
                draws.append(np.mean(vals))
            draws = np.array(draws)
            # 受试者胜率：跨折合并（受试者 id 按折偏移，避免串号）
            fa_c, fb_c, sj_c = [], [], []
            for fi, (fa, fb, sj, _, _) in enumerate(rows):
                fa_c.append(fa); fb_c.append(fb); sj_c.append(sj + fi * 100000)
            bt = boot_pair(np.concatenate(fa_c), np.concatenate(fb_c), np.concatenate(sj_c))
            per_k[kk] = {"delta_pct_per_fold": [round(x, 3) for x in d_pct],
                         "delta_pct_mean": float(np.mean(d_pct)),
                         "ci95": [float(np.percentile(draws, 2.5)),
                                  float(np.percentile(draws, 97.5))],
                         "p_gt0": float(np.mean(draws > 0)),
                         "frac_subj_A_better": 1.0 - bt["frac_subj_b_better"],
                         "err_A": float(np.mean([r[3] for r in rows])),
                         "err_B": float(np.mean([r[4] for r in rows]))}
            v = per_k[kk]
            print("  %-34s %-4s  Δ%+6.2f%%  CI [%+.2f,%+.2f]  P(Δ>0)=%.2f  受试者胜 %d/%d"
                  % (p, kk, v["delta_pct_mean"], v["ci95"][0], v["ci95"][1],
                     v["p_gt0"], round(v["frac_subj_A_better"] * bt["n_subj"]), bt["n_subj"]))
        res["pairs"][p] = per_k
    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved %s" % a.out)


if __name__ == "__main__":
    main()

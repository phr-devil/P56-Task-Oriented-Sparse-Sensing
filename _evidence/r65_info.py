# -*- coding: utf-8 -*-
"""R65-D · 用真实预测做三类可证伪分析（不新增训练）：

1. 相关误差融合：逐关节点估计 A=E‖e_d‖²、B=E‖e_i‖²、C=⟨e_d,e_i⟩，
   解析权重 λ=(A−C)/(A+B−2C) 与"实测最优"对比，并给出**何时不该融合**的判据。
2. 关节级风险：逐关节误差、σ 校准（95% 区间覆盖率）、风险排序，
   以及"该关节的可恢复余量"（相对全读出）。
3. 信息价值：把总误差超量分解到关节，给出"每单位读出价值"最高的关节/区域。

协议：全部只用测试受试者的真实预测工件（pred_*.npz / JAPI3_*.json），不训练、不选点。
产物：r62_out/INFO_R65.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r55_data import NJ, joint_err  # noqa: E402

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out")
JN = ["Head", "Neck", "Thorax", "Waist", "Hip", "LThigh", "LShin",
      "LFoot", "RThigh", "RShin", "RFoot", "LHand", "RHand", "?"]
DISTAL = [7, 10, 11, 12]
DIAG = 209.57099035887578


def load_pred(tag):
    p = os.path.join(DEST, "pred_%s.npz" % tag)
    if not os.path.exists(p):
        return None
    return np.load(p)


def fusion_pair(pa, pb, k, prefix_a="p", prefix_b="b"):
    """pa/pb: npz。返回逐关节 λ、解析/实测融合误差。"""
    ka, kb = prefix_a + "k%d" % k, prefix_b + "k%d" % k
    if ka not in pa or kb not in pb:
        return None
    A_ = pa[ka].astype(np.float64)
    B_ = pb[kb].astype(np.float64)
    if A_.shape != B_.shape:
        return None
    return A_, B_


def joint_fusion(A_, B_, gt, vis):
    """A_/B_ 为两路预测（像素）。返回逐关节统计。"""
    ed = A_ - gt
    ei = B_ - gt
    out = {}
    for j in range(NJ):
        m = vis[:, j] > 0
        if m.sum() < 10:
            continue
        a = float((ed[m, j] ** 2).sum(-1).mean())
        b = float((ei[m, j] ** 2).sum(-1).mean())
        c = float((ed[m, j] * ei[m, j]).sum(-1).mean())
        den = a + b - 2 * c
        lam = (a - c) / den if abs(den) > 1e-12 else float("nan")
        # 只在 [0,1] 内可解释（权重）；线性最优 w* 同式但作用在另一路上
        lam_c = float(min(1.0, max(0.0, lam)))
        fused = lam_c * A_[:, j] + (1 - lam_c) * B_[:, j]
        e_f = float(np.linalg.norm(fused - gt[:, j], axis=-1)[m].mean())
        e_a = float(np.linalg.norm(ed[m, j], axis=-1).mean())
        e_b = float(np.linalg.norm(ei[m, j], axis=-1).mean())
        # 误差相关性
        coss = float((ed[m, j] * ei[m, j]).sum() / (np.linalg.norm(ed[m, j]) *
                                                    np.linalg.norm(ei[m, j]) + 1e-12))
        out[JN[j]] = {"A": a, "B": b, "C": c, "lambda": lam, "lambda_clipped": lam_c,
                      "err_d": e_a, "err_i": e_b, "err_fused": e_f,
                      "gain_vs_best_pct": (e_f / min(e_a, e_b) - 1.0) * 100.0,
                      "err_cos": coss}
    return out


def risk_table(tag, k):
    j = json.load(open(os.path.join(DEST, "JAPI3_%s.json" % tag), encoding="utf-8"))
    b = j["budgets"]["k%d" % k]
    per = b["per_joint"]
    tot = sum(per.values())
    rows = []
    for ji, name in enumerate(JN):
        rows.append({"joint": name, "err": per[name],
                     "share_pct": 100.0 * per[name] / tot,
                     "distal": ji in DISTAL})
    rows.sort(key=lambda r: -r["err"])
    return {"err": b["err"], "sig_err_corr": b.get("sig_err_corr"),
            "cov_95": b.get("cov_95"), "top": rows[:6], "all": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="rep_m")
    ap.add_argument("--adapter", default="", help="可选：第二路 tag（同批次、同测试集）")
    ap.add_argument("--a", default="", help="融合对的第一路 tag（如 il_m）")
    ap.add_argument("--b", default="", help="融合对的第二路 tag（如 il_dg）")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--ks", default="1,2,4,10")
    ap.add_argument("--out", default="INFO_R65.json")
    a = ap.parse_args()

    folds = [int(x) for x in a.folds.split(",")]
    KS = [int(x) for x in a.ks.split(",")]
    res = {"base": a.base, "adapter": a.adapter, "folds": {}}

    for f in folds:
        fr = {"fusion": {}, "risk": {}}
        pb = load_pred("%s_f%d" % (a.base, f))
        if pb is None:
            print("missing base pred for fold", f, flush=True)
            continue
        te, prior = pb["te"], pb["prior"]
        import r56_lib as L
        import r63_japi3 as J3
        ds = L.Data()
        tr, _ = ds.folds(5, 0)[f]
        gt = ds.J[te]
        vis = ds.V[te]

        # ---- 融合 A：两路独立配置（同批次）----
        if a.a and a.b:
            za = load_pred("%s_f%d" % (a.a, f))
            zb = load_pred("%s_f%d" % (a.b, f))
            if za is not None and zb is not None:
                for k in KS:
                    if ("pk%d" % k) not in za or ("pk%d" % k) not in zb:
                        continue
                    fr["fusion"]["pair_k%d" % k] = {
                        "note": "A=%s, B=%s（同批次交错，同测试受试者）" % (a.a, a.b),
                        "per_joint": joint_fusion(za["pk%d" % k].astype(np.float64),
                                                  zb["pk%d" % k].astype(np.float64), gt, vis)}

        # ---- 融合 B：主干 vs 适配器；以及主干不同预算之间 ----
        if a.adapter:
            qa = load_pred("%s_f%d" % (a.adapter, f))
            if qa is not None:
                for k in KS:
                    got = fusion_pair(pb, qa, k, "p", "bp")
                    if got is None:
                        continue
                    A_, B_ = got          # A_=适配后, B_=主干
                    fr["fusion"]["adapter_k%d" % k] = {
                        "note": "A=适配器输出, B=冻结主干（同一 checkpoint）",
                        "per_joint": joint_fusion(A_, B_, gt, vis)}
        # 跨预算融合（信息互补性探针）
        for k1 in KS:
            for k2 in KS:
                if k2 <= k1:
                    continue
                if "pk%d" % k1 in pb and "pk%d" % k2 in pb:
                    fr["fusion"]["k%d_vs_k%d" % (k1, k2)] = {
                        "note": "两路 = 同一模型的 k1 / k2 读出，检验不同观测量之间的互补",
                        "per_joint": joint_fusion(pb["pk%d" % k1], pb["pk%d" % k2], gt, vis)}

        for k in KS:
            fr["risk"]["k%d" % k] = risk_table("%s_f%d" % (a.base, f), k)
        res["folds"]["f%d" % f] = fr
        print("fold %d done" % f, flush=True)

    # 布局分析产物（若已生成）
    lay = {}
    for p in sorted(glob.glob(os.path.join(DEST, "LAYOUT65_f*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        lay["f%d" % d["fold"]] = {"headroom": d.get("headroom"),
                                  "recoverability": d.get("recoverability", {}).get("frac_remaining_k1"),
                                  "distal_share": d.get("recoverability", {}).get("distal_share_of_excess_k1"),
                                  "complementarity": d.get("complementarity"),
                                  "eval": {k: {n: v["err"] for n, v in row.items()}
                                           for k, row in d.get("eval", {}).items()}}
    if lay:
        res["layout"] = lay

    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()

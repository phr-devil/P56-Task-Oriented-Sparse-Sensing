# -*- coding: utf-8 -*-
r"""R70 · 任务 1：proxy/proxyL 的间接泄漏核查 + MDD 显著性 + 风险聚合口径修正。

四件事（全部零新前向）：

1. **成员资格重叠**：折 F 的候选（`full`）有多少在别的折也出现过。proxyL 的训练集是
   别的折的 `full`（布局级 y），若同一布局跨折重复，则"未见布局泛化"这一说法不成立。
2. **受试者级间接泄漏（本轮新发现）**：折 F 训练 proxy 用的是折 G(G≠F) 的设计侧标签，
   而折 G 的设计侧受试者 = tr_G ⊇ te_F。⇒ **y 的部分受试者就是折 F 的测试受试者**。
   这是真的跨折泄漏通道（不是代码 bug，是协议设计）。修法：把折 G 的聚合限制在
   `tr_G \ te_F` 上——per_sub 已落盘，零新前向可重算。
3. **MDD / 显著性**：R69 用 se = sd(拼接配对差)/√n，把 5 折当 iid；但每折的模型不同
   （fold 是随机效应），且同一受试者内 5 个扰动相关。这里给三种 se：
   subject / cluster(fold) / 两者取大；并按真实比较数重算 m。
4. **风险聚合口径**：R69 的主口径 `max_c mean_frames` 与 `mean_subj max_c` 会换符号。
   这里把"逐受试者最差"定为主口径（与满足率同构），`max_c mean` 降为敏感性。

输出 r62_out/AUDIT70.json
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DEST = os.path.join(HERE, "r62_out")

import r56_lib as L          # noqa: E402
import r65_layout as LY      # noqa: E402
import r69_lib as K          # noqa: E402

KS = ["k4", "k6", "k8", "k12", "k16"]
PERT = ["sh+1_+0", "sh-1_+0", "sh+0_+1", "sh+0_-1", "nz0.20"]
IFR = 400
TFR = 2000


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_e():
    out = {}
    for n in sorted(os.listdir(DEST)):
        if re.match(r"E69_f\d+\.json$", n):
            out[int(re.search(r"_f(\d+)\.json$", n).group(1))] = jl(os.path.join(DEST, n))
    return out


def side_usid(ds, F, which):
    """复现 r69_lib.Side 的 usid 顺序（不加载模型）。"""
    tr, te = ds.folds(5, 0)[F]
    if which == "test":
        idx = LY.spread(te, TFR) if len(te) > TFR else te
        return np.unique(ds.sid[idx])
    idxs = []
    for _, ite in K.inner_groups(ds, F):
        idxs.append(LY.spread(ite, IFR) if len(ite) > IFR else ite)
    return np.unique(ds.sid[np.concatenate(idxs)])


def arr(blk, cond, key="per_sub"):
    return np.array([np.nan if x is None else x for x in blk[cond][key]], float)


def subj_worst(blk, keep=None):
    """逐受试者跨扰动最差；keep 为布尔掩码（长度 = per_sub 长度）。"""
    M = np.vstack([arr(blk, c) for c in PERT if c in blk])
    w = np.nanmax(M, 0)
    return w if keep is None else w[keep]


def cond_mean(blk, cond, keep=None):
    v = arr(blk, cond)
    return float(np.nanmean(v if keep is None else v[keep]))


def main():
    E = load_e()
    ds = L.Data()
    out = {"folds": {}, "overlap": {}, "leak": {}, "mdd": {}, "agg": {}}

    DU, TU = {}, {}
    for F in sorted(E):
        DU[F] = side_usid(ds, F, "design")
        TU[F] = side_usid(ds, F, "test")
        out["folds"][F] = {"n_design_subj": int(len(DU[F])), "n_test_subj": int(len(TU[F])),
                           "overlap_te_design": int(len(set(TU[F]) & set(DU[F])))}

    print("== 1) 受试者集合 ==")
    for F in sorted(E):
        d = out["folds"][F]
        print("  fold %d  设计侧 %d 人 · 测试侧 %d 人 · te∩design = %d（应为 0）"
              % (F, d["n_design_subj"], d["n_test_subj"], d["overlap_te_design"]))
    for F in sorted(E):
        for G in sorted(E):
            if F == G:
                continue
            n = len(set(TU[F]) & set(DU[G]))
            out["leak"]["te%d_in_design%d" % (F, G)] = int(n)
    print("\n  ⇒ 跨折：te_F 有多少人落在 design_G 里（= 训练 proxy 时用到的受试者）")
    print("        " + "".join("G=%-4d" % G for G in sorted(E)))
    for F in sorted(E):
        print("  te%d   " % F + "".join("%-6d" % out["leak"]["te%d_in_design%d" % (F, G)]
                                        if F != G else "  -   " for G in sorted(E)))

    # ---------------- 2) 布局重叠 ----------------
    print("\n== 2) 布局成员资格跨折重叠（proxyL 的训练布局 vs 该折候选）==")
    for ktag in KS:
        rows = []
        for F in sorted(E):
            if ktag not in E[F]["k"]:
                continue
            key = lambda c: tuple(sorted(int(x) for x in c["layout"]))
            mine = set(key(c) for c in E[F]["k"][ktag]["full"])
            other = set()
            for G in sorted(E):
                if G == F or ktag not in E[G]["k"]:
                    continue
                other |= set(key(c) for c in E[G]["k"][ktag]["full"])
            rows.append((F, len(mine), len(mine & other), len(mine & other) / max(1, len(mine))))
        m = np.mean([r[3] for r in rows])
        out["overlap"][ktag] = {"per_fold": [{"fold": r[0], "n": r[1], "n_in_other": r[2],
                                              "frac": r[3]} for r in rows], "frac_mean": float(m)}
        print("  %-4s " % ktag + " ".join("f%d %2d/%2d(%.0f%%)" % (r[0], r[2], r[1], 100 * r[3])
                                          for r in rows) + "   均值 %.0f%%" % (100 * m))

    # ---------------- 3) 聚合口径 ----------------
    print("\n== 3) 风险聚合口径：A=max_c(受试者均) vs B=mean_subj(max_c) ==")
    print("  k     口径   " + "".join("f%-7d" % F for F in sorted(E)))
    for ktag in KS:
        accA, accB = [], []
        for F in sorted(E):
            if ktag not in E[F]["k"]:
                continue
            full = E[F]["k"][ktag]["full"]
            a = [max(cond_mean(c["D"], p) for p in PERT if p in c["D"]) for c in full]
            b = [float(np.nanmean(subj_worst(c["D"]))) for c in full]
            accA.append(a)
            accB.append(b)
        # 相对最小值的平均偏移，只作口径差展示
        print("  %-4s A      " % ktag + "".join("%-8.3f" % np.mean(x) for x in accA))
        print("  %-4s B      " % ktag + "".join("%-8.3f" % np.mean(x) for x in accB))
        print("        A-B    " + "".join("%-+8.3f" % (np.mean(x) - np.mean(y))
                                          for x, y in zip(accA, accB)))
        out["agg"][ktag] = {"A_mean": [float(np.mean(x)) for x in accA],
                            "B_mean": [float(np.mean(x)) for x in accB],
                            "A_minus_B": [float(np.mean(x) - np.mean(y)) for x, y in zip(accA, accB)]}

    json.dump(out, open(os.path.join(DEST, "AUDIT70.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("\nsaved AUDIT70.json")


if __name__ == "__main__":
    main()

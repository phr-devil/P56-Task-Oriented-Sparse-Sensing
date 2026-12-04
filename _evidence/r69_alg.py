# -*- coding: utf-8 -*-
r"""R69 · T4 同成本竞争的布局选择（无泄漏）。

方法（全部只用**设计侧**信息）：
  nomopt    类内（设计侧名义 τ 内）按设计侧名义最优
  ecrw      类内按设计侧**跨扰动最差**最优        —— 需 n_class×5 次扰动前向
  ecrm      类内按设计侧跨扰动均值最优
  plainrob  不限名义，按设计侧跨扰动最差最优      —— 需 n×5 次前向
  proxy     类内按**逐区域代理**预测的最差损伤最优 —— 需 72×2 次一次性前向（可跨 k 复用）
  baseline  该折的 task_plain / task_strict / energy 前缀

`--emit` 写出 SEL69.json（供 r69_unseen.py 补评未见扰动）；`--report` 打印对比。
"""
import argparse
import json
import re
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r55_sparse as SP            # noqa: E402
import r68_lib as B                 # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KS = ["k4", "k6", "k8", "k12", "k16"]
PERT = ["sh+1_+0", "sh-1_+0", "sh+0_+1", "sh+0_-1", "nz0.20"]


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_e():
    return {int(re.search(r"_f(\d+)\.json$", n).group(1)): jl(os.path.join(DEST, n)) for n in sorted(os.listdir(DEST))
            if n.startswith("E69_f") and n.endswith(".json") and re.search(r"_f\d+\.json$", n)}


def load_r():
    return {int(re.search(r"_f(\d+)\.json$", n).group(1)): jl(os.path.join(DEST, n)) for n in sorted(os.listdir(DEST))
            if n.startswith("REG69_f") and n.endswith(".json") and re.search(r"_f\d+\.json$", n)}


def wstat(blk, mode):
    v = [blk[c]["err"] for c in PERT if c in blk]
    return float(np.mean(v)) if mode == "mean" else float(np.max(v))


def persub(blk, mode):
    M = np.vstack([np.array([np.nan if x is None else x for x in blk[c]["per_sub"]], float)
                   for c in PERT if c in blk])
    return np.nanmean(M, 0) if mode == "mean" else np.nanmax(M, 0)


# ---------------------------------------------------------------- 代理
FEATS = ["const", "energy/1e3", "grad_to_nb/1e3", "e_minus_nbmean/1e3",
         "row", "col", "area", "sem_aff_dist", "is_feet_ward"]


def fit_proxy(RG, folds_train):
    """用 RG（REG69 dict）中 folds_train 的单区 D 侧损伤拟合 β。"""
    X, y = [], []
    for F in folds_train:
        if F not in RG:
            continue
        for r, v in RG[F]["regions"].items():
            r = int(r)
            f, base = v["feat"], v["D"]["nom"]
            i, j = f["row"], f["col"]
            for tag, nb, dr in (("up", f["e_up"], -1), ("dn", f["e_dn"], 1)):
                val = v["D"].get(tag)
                if val is None:
                    continue
                if (dr < 0 and i - 1 < 0) or (dr > 0 and i + 1 >= 12):
                    continue
                aff = _aff(r, (i + dr) * 6 + j)
                X.append([1.0, f["energy"] / 1000.0,
                          (nb - f["energy"]) / 1000.0 if nb is not None else 0.0,
                          (f["energy"] - f["nb_mean"]) / 1000.0,
                          i / 11.0, j / 5.0, f["area"] / 200.0, aff,
                          1.0 if dr < 0 else 0.0])
                y.append((val - base) / base * 100.0)
    if len(y) < 30:
        return None
    beta, *_ = np.linalg.lstsq(np.array(X, float), np.array(y, float), rcond=None)
    return beta


_AFFC = {}


def _aff(r, r2):
    if not _AFFC:
        R = jl(os.path.join(DEST, "REGION67.json"))
        JN, regs = R["joint_names"], R["regions"]
        V = []
        for q in range(72):
            v = np.zeros(len(JN))
            for nm, f in zip(regs[str(q)]["top3"], regs[str(q)]["top3_frac"]):
                v[JN.index(nm)] = f
            V.append(v / (np.linalg.norm(v) + 1e-12))
        _AFFC["V"] = np.array(V)
    V = _AFFC["V"]
    return 1 - float(V[r] @ V[r2])


def reg_x(me, r, tag, dr):
    """单区单方向的 9 维特征；只依赖折内**训练侧**平均压力场与几何。"""
    i, j = divmod(int(r), 6)
    i2 = i + dr
    if not (0 <= i2 < 12):
        return None
    e = float(me[r])
    nb = float(me[i2 * 6 + j])
    nbs = [float(me[(i + d) * 6 + j]) for d in (-1, 1) if 0 <= i + d < 12]
    nb_mean = float(np.mean(nbs)) if nbs else e
    aff = _aff(int(r), i2 * 6 + j)
    return [1.0, e / 1000.0, (nb - e) / 1000.0, (e - nb_mean) / 1000.0,
            i / 11.0, j / 5.0, float(SP.RMASK[int(r)].sum()) / 200.0, aff,
            1.0 if dr < 0 else 0.0]


def fit_proxy_me(RG, folds_train):
    """用 REG69 中 folds_train 的**观测**损伤拟合 β，特征一律由 ME69_f*.npy 生成。"""
    X, y = [], []
    for G in folds_train:
        if G not in RG:
            continue
        mp = os.path.join(DEST, "ME69_f%d.npy" % G)
        if not os.path.exists(mp):
            continue
        me = np.load(mp)
        for r, v in RG[G]["regions"].items():
            r = int(r)
            base = v["D"]["nom"]
            for tag, dr in (("up", -1), ("dn", 1)):
                val = v["D"].get(tag)
                if val is None:
                    continue
                x = reg_x(me, r, tag, dr)
                if x is None:
                    continue
                X.append(x)
                y.append((val - base) / base * 100.0)
    if len(y) < 30:
        return None
    beta, *_ = np.linalg.lstsq(np.array(X, float), np.array(y, float), rcond=None)
    return beta


def predict_damage_me(me, beta):
    """对 72 区给出双向预测损伤（%）。"""
    out = {}
    for r in range(72):
        p = {}
        for tag, dr in (("up", -1), ("dn", 1)):
            x = reg_x(me, r, tag, dr)
            p[tag] = None if x is None else float(np.dot(beta, x))
        out[r] = (p["up"], p["dn"])
    return out


def proxy_score(lay, pred):
    """布局级预测：两方向各自的总损伤（%），取较大者（= 预测的"最差方向"）。"""
    su = sd = 0.0
    for r in lay:
        u, d = pred.get(int(r), (None, None))
        if u is not None:
            su += u
        if d is not None:
            sd += d
    return max(su, sd)


# ---------------------------------------------------------------- 零成本布局级代理
LF = ["const", "k/16", "row_mean/11", "row_sd/5", "col_sd/2.5",
      "e_sum/1e4", "e_max/1500", "e_min/500", "frac_feet", "frac_head"]


def lfeat(lay, me, k):
    """标签无关：仅用几何 + 折内**训练侧**平均压力场。"""
    lay = [int(x) for x in lay]
    rr = np.array([divmod(x, 6)[0] for x in lay], float)
    cc = np.array([divmod(x, 6)[1] for x in lay], float)
    e = me[lay]
    return [1.0, k / 16.0, rr.mean() / 11.0, rr.std() / 5.0, cc.std() / 2.5,
            e.sum() / 1e4, e.max() / 1500.0, e.min() / 500.0,
            float((rr <= 4).mean()), float((rr >= 9).mean())]


def fit_proxyL(E, folds_train):
    """用 folds_train 的**设计侧**相对损伤拟合布局级代理（不需要任何额外前向）。"""
    X, y = [], []
    for G in folds_train:
        if G not in E:
            continue
        mp = os.path.join(DEST, "ME69_f%d.npy" % G)
        if not os.path.exists(mp):
            continue
        me = np.load(mp)
        for ktag in KS:
            if ktag not in E[G]["k"]:
                continue
            k = int(ktag[1:])
            for c in E[G]["k"][ktag]["full"]:
                nom = c["D"]["nom"]["err"]
                w = max(c["D"][p]["err"] for p in PERT if p in c["D"])
                X.append(lfeat(c["layout"], me, k))
                y.append((w - nom) / nom * 100.0)
    if len(y) < 60:
        return None
    beta, *_ = np.linalg.lstsq(np.array(X, float), np.array(y, float), rcond=None)
    return beta


def proxyL_score(c, me, k, beta):
    return float(np.dot(beta, lfeat(c["layout"], me, k)))


# ---------------------------------------------------------------- 选择
def select_all(E, RG):
    """返回 {k: {fold: {method: {"layout":[..], "src":.., "idx":..}}}} 与成本计数。"""
    res, cost = {}, {}
    for ktag in KS:
        res[ktag] = {}
        for F in sorted(E):
            if ktag not in E[F]["k"]:
                continue
            blk = E[F]["k"][ktag]
            full = blk["full"]
            Dn = np.array([c["D"]["nom"]["err"] for c in full])
            Dw = np.array([wstat(c["D"], "worst") for c in full])
            Dm = np.array([wstat(c["D"], "mean") for c in full])
            cls = np.where(Dn <= Dn.min() + 0.25)[0]
            if len(cls) < 2:
                cls = np.argsort(Dn)[:2]
            pick = {
                "nomopt": int(np.argmin(Dn)),
                "ecrw": int(cls[np.argmin(Dw[cls])]),
                "ecrm": int(cls[np.argmin(Dm[cls])]),
                "plainrob": int(np.argmin(Dw)),
            }
            # 零成本布局级代理（不需要 REG69，也不需要任何前向）
            betL = fit_proxyL(E, [G for G in E if G != F])
            if betL is not None:
                me = np.load(os.path.join(DEST, "ME69_f%d.npy" % F))
                scL = np.array([proxyL_score(c, me, int(ktag[1:]), betL) for c in full])
                pick["proxyL"] = int(cls[np.argmin(scL[cls])])
            else:
                pick["proxyL"] = pick["nomopt"]

            beta = fit_proxy_me(RG, [G for G in RG if G != F]) if RG else None
            if beta is not None:
                me = np.load(os.path.join(DEST, "ME69_f%d.npy" % F))
                pred = predict_damage_me(me, beta)
                sc = np.array([proxy_score(c["layout"], pred) for c in full])
                pick["proxy"] = int(cls[np.argmin(sc[cls])])
            else:
                pick["proxy"] = pick["nomopt"]
            # 基线（池内的 base/* ）
            for nm, lay in blk["base"].items():
                key = ",".join(str(int(x)) for x in lay)
                idx = [i for i, c in enumerate(full)
                       if ",".join(str(int(x)) for x in c["layout"]) == key]
                if idx:
                    pick["base/" + nm] = idx[0]
            res[ktag][F] = {m: {"layout": full[i]["layout"], "src": full[i]["src"], "idx": i,
                                "D_nom": float(Dn[i]), "D_worst": float(Dw[i]),
                                "T_nom": float(full[i]["T"]["nom"]["err"]),
                                "T_worst": float(wstat(full[i]["T"], "worst"))}
                            for m, i in pick.items()}
            cost[("k%d" % int(ktag[1:]), F)] = {"n_class": int(len(cls)), "n_full": len(full),
                                                "n_pool": blk["n_pool"]}
    return res, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    E, RG = load_e(), load_r()
    if not E:
        print("E69 未就绪")
        return
    sel, cost = select_all(E, RG)
    if a.emit:
        json.dump({"sel": sel, "cost": {("k%d|f%d" % (int(k[1:]), F)): v for (k, F), v in cost.items()}},
                  open(os.path.join(DEST, "SEL69.json"), "w", encoding="utf-8"),
                  ensure_ascii=False)
        print("saved SEL69.json")

    print("\n== 评估侧（留出折）跨方法对比：worst 口径（px，跨 5 折均值）==")
    print("k     " + "".join("%-12s" % m for m in
                             ("nomopt", "ecrw", "ecrm", "plainrob", "proxy", "proxyL",
                              "base/task_plain", "base/task_strict", "base/energy")))
    for ktag in KS:
        if ktag not in sel:
            continue
        row = {}
        for m in ("nomopt", "ecrw", "ecrm", "plainrob", "proxy", "proxyL",
                  "base/task_plain", "base/task_strict", "base/energy"):
            v = [sel[ktag][F][m]["T_worst"] for F in sel[ktag] if m in sel[ktag][F]]
            row[m] = (float(np.mean(v)), len(v)) if v else (np.nan, 0)
        print("%-5s " % ktag + "".join("%-12s" % ("%.3f(%d)" % row[m]) for m in
                                       ("nomopt", "ecrw", "ecrm", "plainrob", "proxy", "proxyL",
                                        "base/task_plain", "base/task_strict", "base/energy")))

    print("\n== 配对差（评估侧；相对 nomopt，负=更好）==")
    for ktag in KS:
        if ktag not in sel:
            continue
        for m in ("ecrw", "ecrm", "proxy", "proxyL", "base/task_plain"):
            d = []
            for F in sel[ktag]:
                if m in sel[ktag][F]:
                    d.append(sel[ktag][F][m]["T_worst"] - sel[ktag][F]["nomopt"]["T_worst"])
            if d:
                a1, lo, hi = B.boot_ci(d)
                print("  %-4s %-18s Δworst %+.3f [%+.3f,%+.3f]  n=%d 折均为 %.0f"
                      % (ktag, m, a1, lo, hi, len(d), np.mean(d) * 1))

    print("\n== 成本（每折每 k 的扰动前向次数）==")
    for ktag in KS:
        if ktag not in sel:
            continue
        n_cls = np.mean([cost[("k%d" % int(ktag[1:]), F)]["n_class"] for F in sel[ktag]])
        nfull = int(np.mean([cost[("k%d" % int(ktag[1:]), F)]["n_full"] for F in sel[ktag]]))
        print("  %-4s 类 %.1f：ecrw/ecrm 5×类=%3.0f 前向/折 | plainrob 5×池=%3d | "
              "proxy 144/折（跨 k 复用，与类大小无关）| proxyL 0"
              % (ktag, n_cls, 5 * n_cls, 5 * nfull))


if __name__ == "__main__":
    main()

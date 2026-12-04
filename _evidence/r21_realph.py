"""R21 / 关键判别：布局排序随延迟反转，是信息效应、正则错配，还是重建解码器的缺陷？

## 现象（R21C：重建解码器 B3，LOSO 22 折，K=18）

    tau=0      reg18 0.1446 < hot18 0.1477 < dopt18 0.1534 < rand18s19 0.1779
    tau=2.4s   rand18s31 0.1814 < rand18s7 0.1837 < rand18s19 0.1839 < reg18 0.1866

Kendall tau(排序_T, 排序_0) 在 T=1.0 s 处 **-0.69**。零延迟最优的布局，长延迟最差。
若成立，可分性 `m(S,T)=m(S,0)+Dinf(S)h(T)` 就被否证（可分性预言排序保持）。

## 三个竞争解释

  H-info  信息效应：残余相关方向对高增益布局不利，改正则也修不掉。
  H-reg   正则错配：alpha 只在 tau=0 选一次且网格上界仅 100（相对 Gram 迹是 O(1e-4)，
          几乎等于 OLS）。长延迟下误差 ~ Var(y)+‖W‖²Var(x)，高增益布局该罚没罚。
  H-dec   解码器缺陷：B3 重建 `W:(K+1)x361` 无**非负约束**，长延迟时区质量可为负，
          份额归一化被污染。B4 直解 `W:(K+1)x18` 有 clip(·,0)，不受此害。

## 判别

- alpha 网格改成**标度无关**：`alpha = lam * tr(G)/d`，lam 取 logspace(-6,-1)。
  这样跨布局、跨 lag 可比（原始 alpha=100 在不同布局下的相对强度不同）。
  单折预扫描已确认：lam 在 1e-6..1e-2 内 M4a 近乎不变（<0.001），最佳在 1e-3 附近。
- 四个 alpha 规则：
    lamfix   lam 冻结于该布局 lag0 的 CV 选择（复刻 R21C）
    lamcv    逐 lag 重选（内层 5 折 LOCO，SSE 准则）
    l3        lam 固定 1e-3
    l1        lam 固定 1e-1（强收缩，检验"长延迟该多罚"）
- 两个解码器：rec（B3 重建，与 R21C 同口径）/ dir（B4 直解）
- 布局：reg18 / hot18 / dopt18 / rand18s31（K=18）+ reg36（K=36，检验容量效应）

## 预声明判据

  P1  dir 口径下排序不反转（所有 lag 上 Kendall tau > 0）⇒ H-dec 成立，
      R21C 的反转不是信息效应，不能用来否证可分性。
  P2  rec 口径下 lamcv 仍反转 ⇒ H-reg/信息效应；反转消失 ⇒ H-reg。
  P3  lam*(tau) 随 tau 上升 ⇒ 得到"延迟感知正则"（可为独立算法成分）；
      若 lam* 全 lag 不变 ⇒ 该成分不存在，如实记为无。

只读；不写 56-data；不改生产代码。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "p_b"))

import exp_core as EC          # noqa: E402
import protocol as P           # noqa: E402
import r19_a0 as A0            # noqa: E402
import r20_budget as B20       # noqa: E402

NREG = 18
K = P.K_BUDGET
HZ = 50.0
S0_RUN = ROOT / "_runs" / "PB_S0_20261123"
LAGF = (0, 2, 5, 12, 25, 50, 120)
DMAX = max(LAGF)
LAMS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
MIN_WIN = 60


def make_layouts(Aug, region_pos, h):
    lays = {"reg18": B20.lay_regk(h, region_pos, K),
            "hot18": B20.lay_hotk(h, K),
            "dopt18": np.asarray(EC.greedy_dopt(Aug[:EC.DIM, :EC.DIM], K), dtype=int),
            "reg36": B20.lay_regk(h, region_pos, 36)}
    rng = np.random.default_rng(0)
    lays["rand18s31"] = np.sort(rng.choice(EC.DIM, K, replace=False))
    return {k: np.asarray(v, dtype=int) for k, v in lays.items()}


def solve(Gz, B, alpha):
    Gm = Gz.copy()
    d = np.arange(Gm.shape[0]); Gm[d, d] += alpha
    try:
        return np.linalg.solve(Gm, B)
    except np.linalg.LinAlgError:
        Gm[d, d] += 1e-9
        return np.linalg.solve(Gm, B)


def predict(Wz, Xs, tag, region_pos):
    k = Wz.shape[0] - 1
    if tag == "rec":
        return P.region_mass(Wz[:k].T @ Xs + Wz[k][:, None], region_pos)
    return np.maximum(Wz[:k].T @ Xs + Wz[k][:, None], 0.0)


def m4a(Rt_by_act, Rh_by_act):
    return float(A0.m4a_of(Rt_by_act, Rh_by_act)["M4a"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "R21E_REALPHA.json"))
    a = ap.parse_args()
    t0 = time.time()
    act, region_pos, ns, na = EC.load_geom()
    G = EC.build_grams(); Gv, Nv = G["G_S0"], G["N_S0"]
    nl = len(LAGF)

    means = np.zeros((ns, na, EC.DIM))
    for s in range(ns):
        for j, xa, _ in EC.iter_subject(s, act):
            means[s, j] = np.maximum(xa, 0.0).mean(axis=1)
    lays_of = {}
    for s in range(ns):
        train = [t for t in range(ns) if t != s]
        Aug = Gv[np.array(train)].sum(axis=0)
        h = means[train].mean(axis=(0, 1)); h = h / float(h.mean())
        lays_of[s] = make_layouts(Aug, region_pos, h)
    names = sorted(lays_of[0])

    # ---- 一次扫描：每受试者 x 布局 x lag 的 Gz / B18 / B361
    GZ = {L: {t: [None] * ns for t in LAGF} for L in names}
    B18 = {L: {t: [None] * ns for t in LAGF} for L in names}
    B36 = {L: {t: [None] * ns for t in LAGF} for L in names}
    YY = np.zeros(ns)
    for s in range(ns):
        kl = {L: len(lays_of[s][L]) for L in names}
        gz = {L: {t: np.zeros((kl[L] + 1, kl[L] + 1)) for t in LAGF} for L in names}
        b18 = {L: {t: np.zeros((kl[L] + 1, NREG)) for t in LAGF} for L in names}
        b36 = {L: {t: np.zeros((kl[L] + 1, EC.DIM)) for t in LAGF} for L in names}
        for j, xa, _ in EC.iter_subject(s, act):
            n = xa.shape[1]
            if n - DMAX < MIN_WIN:
                continue
            W = n - DMAX
            Rt = P.region_mass(xa, region_pos)[:, :W]
            YY[s] += float((Rt * Rt).sum())
            Xf = xa.astype(np.float64)
            for L in names:
                rows = Xf[lays_of[s][L]]
                for t in LAGF:
                    Xs = rows[:, t:t + W]
                    Z = np.vstack([Xs, np.ones((1, W))])
                    gz[L][t] += Z @ Z.T
                    b18[L][t] += Z @ Rt.T
                    b36[L][t] += Z @ Xf[:, :W].T
        for L in names:
            for t in LAGF:
                GZ[L][t][s] = gz[L][t]; B18[L][t][s] = b18[L][t]; B36[L][t][s] = b36[L][t]
        print(f"  [gram] s={s:2d} {time.time()-t0:.0f}s", flush=True)

    per_subj = []
    for s_star in range(ns):
        train = [t for t in range(ns) if t != s_star]
        chunks = EC.chunks_of(train, 5)
        row = {"subject": s_star, "lam": {}}
        Rt_by_act, Xr = {}, {}
        for j, xa, _ in EC.iter_subject(s_star, act):
            n = xa.shape[1]
            if n - DMAX < MIN_WIN:
                continue
            Rt_by_act[j] = P.region_mass(xa, region_pos)[:, :n - DMAX]
            Xr[j] = xa.astype(np.float64)
        Wl = {j: Rt_by_act[j].shape[1] for j in Rt_by_act}

        for L in names:
            sel = lays_of[s_star][L]
            k = len(sel)
            row["lam"][L] = {"cv": {}}
            for t in LAGF:
                Gz = sum(GZ[L][t][i] for i in train)
                Bb = sum(B18[L][t][i] for i in train)
                Bf = sum(B36[L][t][i] for i in train)
                sc = float(np.trace(Gz) / Gz.shape[0])
                Gc = [sum(GZ[L][t][i] for i in ch) for ch in chunks]
                Bc = [sum(B18[L][t][i] for i in ch) for ch in chunks]
                yy = [float(sum(YY[i] for i in ch)) for ch in chunks]
                best, bl = np.inf, LAMS[3]
                for lam in LAMS:
                    sse, ok = 0.0, True
                    for ci in range(len(chunks)):
                        Gt = Gz - Gc[ci]; Bt = Bb - Bc[ci]
                        try:
                            Wm = solve(Gt, Bt, lam * sc)
                        except np.linalg.LinAlgError:
                            ok = False; break
                        sse += float((Wm * (Gc[ci] @ Wm)).sum()
                                     - 2.0 * (Wm * Bc[ci]).sum() + yy[ci])
                    if ok and sse < best:
                        best, bl = sse, lam
                row["lam"][L]["cv"][t] = float(bl)
                lam0 = row["lam"][L]["cv"][0]

                for tag, BB in (("rec", Bf), ("dir", Bb)):
                    rules = {"cv": row["lam"][L]["cv"][t], "fix": lam0,
                             "l3": 1e-3, "l1": 1e-1}
                    for rule, lam in rules.items():
                        Wz = solve(Gz, BB, lam * sc)
                        Rh = {}
                        for j in Rt_by_act:
                            sel_j = lays_of[s_star][L]
                            Xs = Xr[j][sel_j][:, t:t + Wl[j]]
                            Rh[j] = predict(Wz, Xs, tag, region_pos)
                        row[f"m|{L}|{t}|{tag}_{rule}"] = m4a(Rt_by_act, Rh)
        per_subj.append(row)
        print(f"  [fold {s_star:2d}] reg18 rec|fix0={row['m|reg18|0|rec_fix']:.4f} "
              f"rec|fix120={row['m|reg18|120|rec_fix']:.4f} "
              f"dir|fix0={row['m|reg18|0|dir_fix']:.4f} "
              f"dir|fix120={row['m|reg18|120|dir_fix']:.4f} "
              f"lam0={row['lam']['reg18']['cv'][0]:g} lam120={row['lam']['reg18']['cv'][120]:g}"
              f" {time.time()-t0:.0f}s", flush=True)

    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "authorization": "G21-1/G21-2 + 本地 CPU 拟合与科学分析（作者 R21 指令）",
           "config": {"lags": list(LAGF), "lag_s": [t / HZ for t in LAGF],
                      "lam_grid_scale_free": list(LAMS),
                      "alpha_rule": "alpha = lam * trace(G)/dim(G)（标度无关）",
                      "layouts": names,
                      "decoders": {"rec": "B3 重建 W:(K+1)x361，无非负约束（与 R21C 同口径）",
                                   "dir": "B4 直解 W:(K+1)x18，clip(·,0)"},
                      "rules": {"fix": "lam 冻结于该布局 lag0 的 CV 选择（复刻 R21C）",
                                "cv": "逐 lag 重选（内层 5 折 LOCO，SSE 准则）",
                                "l3": "lam=1e-3 固定", "l1": "lam=1e-1 固定"}},
           "lam": {}, "m4a": {}, "kendall": {}, "order": {}}

    for L in names:
        out["lam"][L] = {f"{t}": float(np.mean([r["lam"][L]["cv"][t] for r in per_subj]))
                         for t in LAGF}
    for tag in ("rec", "dir"):
        for rule in ("fix", "cv", "l3", "l1"):
            for L in names:
                out["m4a"][f"{tag}|{L}|{rule}"] = [
                    float(np.mean([r[f"m|{L}|{t}|{tag}_{rule}"] for r in per_subj]))
                    for t in LAGF]

    def kendall(x, y):
        n = len(x); s = 0
        for i in range(n):
            for j in range(i + 1, n):
                s += 1 if (x[i] < x[j]) == (y[i] < y[j]) else -1
        return s / (n * (n - 1) / 2)

    for tag in ("rec", "dir"):
        for rule in ("fix", "cv", "l3", "l1"):
            orders = []
            for li in range(nl):
                v = {L: out["m4a"][f"{tag}|{L}|{rule}"][li] for L in names}
                orders.append(sorted(names, key=lambda L: v[L]))
            out["order"][f"{tag}|{rule}"] = {f"{LAGF[li]}": orders[li] for li in range(nl)}
            out["kendall"][f"{tag}|{rule}"] = [
                float(kendall(orders[0], orders[i])) for i in range(nl)]

    out["elapsed_s"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Kendall tau(排序_T, 排序_0) ===", flush=True)
    for tag in ("rec", "dir"):
        for rule in ("fix", "cv", "l3", "l1"):
            print(f"  {tag}|{rule:4s}",
                  [round(v, 3) for v in out["kendall"][f"{tag}|{rule}"]], flush=True)
    print("\n=== lam*(tau) cv ===", flush=True)
    for L in names:
        print(f"  {L:10s}", [out["lam"][L][f"{t}"] for t in LAGF], flush=True)
    for tag in ("rec", "dir"):
        for rule in ("fix", "cv"):
            print(f"\n=== M4a {tag}|{rule} ===", flush=True)
            for L in names:
                print(f"  {L:10s}", [round(v, 4) for v in out["m4a"][f"{tag}|{L}|{rule}"]],
                      flush=True)
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

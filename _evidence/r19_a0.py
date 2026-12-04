"""R19 A0 执行器：G18-1 / G18-2 / G18-5（三件，作者已授权）。

    python _evidence/r19_a0.py --mode anchor   # 只跑两道锚定，写 R19A_ANCHOR.json
    python _evidence/r19_a0.py --mode full     # 锚定 + A0 全基线 + 逐帧事件

## 授权边界（作者原文）

> 在作者明确授权及G5准入满足后，连续执行G18-1、G18-2、G18-5本地CPU实验，
> 限现有D1、既定布局、Ridge与1-NN。

因此本文件**只**实现 B0–B7 八基线（Ridge + 1-NN 两族）、既有布局（region1/freq/dopt）、
k=18、LOSO 22 折、M4a 主指标。**不含**置乱（G18-3）、预算扫描（G18-4）、第三族模型。

## 为什么评价只需 18 区质量阵

`M4a` 的损失是 `|ĈS_r − CS_r|`，两侧都是**区质量和归一化**的结果
（`protocol.region_shares` / `region_shares_pred`）。故评价只需要预测的 18 区质量阵
`Rh (18,T)`，不需要 361 维预测本身 —— **除了** `region_mass` 里那一步
`np.maximum(pred, 0)`：负压截断发生在**逐 sensel** 上再求和，所以 B3 必须真的展开
361 维预测。

## 两道锚定（任一不过即中止，不写实验数字）

1. **布局重建 18/18**：用本文件自己的数据通路重算训练侧 `region1`（区内热度 argmax），
   与 `_runs/PB_S0_20261123/folds.json` 逐折比对。这是唯一能发现 sensel 索引错配的外部检验。
2. **原路径复现 S0**：用 `run_pb.eval_record` + `aggregate_subject` 重算 region1/B3 的
   逐受试者 `M4a`，要求与 `per_subject.json` 偏差 `< 1e-12`。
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
import run_pb as R             # noqa: E402

S0_RUN = ROOT / "_runs" / "PB_S0_20261123"
ALPHAS_S0 = (1e-2, 1e-1, 1.0, 10.0, 100.0)
RHO_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
EPS_KPA = 5.0            # R17/R18 沿用值
DELTA = 0.4              # 18 区份额的 L1 和（量纲已记入 R18，非 binding）
NN_POOL_PER_RECORD = 48  # 1-NN 训练池：每 (受试者, 活动) 等距取帧数上限
PAIR_SEED = 20261124
NREG = 18
K = P.K_BUDGET


# ----------------------------------------------------------------- 指标（质量阵版）
def _cs(Rt, Rh):
    """真值份额 / 预测份额 / 有效帧掩码。与 protocol 两函数逐条对应。"""
    tot_t = Rt.sum(axis=0)
    ok = tot_t > 0
    tot_h = Rh.sum(axis=0)
    cs_t = Rt[:, ok] / tot_t[ok]
    cs_h = np.zeros((Rh.shape[0], int(ok.sum())), dtype=np.float64)
    m = tot_h[ok] > 0
    if m.any():
        cs_h[:, m] = Rh[:, ok][:, m] / tot_h[ok][m]
    return cs_t, cs_h, ok


def m4a_of(Rt_by_act, Rh_by_act):
    """ACT-EQ 主指标 + ZFR + M2。总体定义与 `aggregate_subject` 一致。"""
    loss_by_act, nz, tot = {}, 0, 0
    all_loss = []
    for j in sorted(Rt_by_act):
        cs_t, cs_h, ok = _cs(Rt_by_act[j], Rh_by_act[j])
        if cs_t.shape[1] == 0:
            continue
        L = np.abs(cs_h - cs_t)
        loss_by_act[j] = L
        all_loss.append(L)
        tot += L.shape[1]
        nz += int((Rh_by_act[j].sum(axis=0)[ok] <= 0).sum())
    if not loss_by_act:
        return {"M4a": float("nan"), "M2": float("nan"), "ZFR": float("nan"), "n_frames": 0}
    ae = P.cvar_region_activity(loss_by_act)
    lp = np.hstack(all_loss)
    return {"M4a": ae["primary"], "M2": float(lp.mean()),
            "ZFR": float(nz / max(tot, 1)), "per_region": ae["per_region"],
            "n_frames": int(tot)}


# ----------------------------------------------------------------- 18 维目标的小型 Gram 岭
def _fit_aug(G, B, n_in, alpha, penalize=True):
    Gc = np.array(G, dtype=np.float64, copy=True)
    d = np.arange(n_in + 1) if penalize else np.arange(n_in)
    Gc[d, d] += alpha
    try:
        return np.linalg.solve(Gc, np.array(B, dtype=np.float64, copy=True))
    except np.linalg.LinAlgError:
        Gc[d, d] += 1e-9
        return np.linalg.solve(Gc, np.array(B, dtype=np.float64, copy=True))


def _sse_aug(Wb, G, B):
    """tr(WᵀGW) − 2tr(WᵀB) + tr(Σxx)。

    第三项 `tr(Σxx)` 与 Wb、α 都无关（同一折内是常数），而本函数**只用于选 α**，
    故此处省略它不影响 argmin；绝对 SSE 不用于任何报告量。
    """
    return float(np.sum((Wb.T @ G) * Wb.T) - 2.0 * np.sum(Wb * B))


def _design_gram(Aug_total, sel):
    """被测量输入（选点 sensel）的增广 Gram（19×19），含截距行/列。

    **方向必须写清**：岭方程 `(UᵀU + αI)W = UᵀT` 里的 `G` 是**输入** `U` 的 Gram。
    B4/B6 的输入是 `x_sel`（18 个读数），目标是 18 区质量 `y`，所以 `G` 取自
    `Aug_total`（361 维读数 Gram）的 `sel` 子块，而**不是** `y` 的 Gram。
    R19 首跑曾把两者对调，导致 B4 退化成"用 y 预测 x 再喂 x"，指标几乎等于常数先验
    （0.1562 vs B0 0.1555）——这类错误不会报错，只会静默给出一个看似合理的坏结果。
    """
    idx = np.append(np.asarray(sel, dtype=int), EC.DIM)
    return Aug_total[np.ix_(idx, idx)]


def _design_cross(XY_tr, Sy_tr, sel):
    """`B = [x_sel;1]ᵀ y`（19×18）：上块为 Σ x_i y_j（即 XY 的 sel 行），末行为 Σ y。"""
    B = np.zeros((NREG + 1, NREG))
    B[:NREG, :] = XY_tr[np.asarray(sel, dtype=int), :]
    B[NREG, :] = Sy_tr
    return B


def _select_alpha(G_base, chunk_grams, XY_by_subj, Sy_by_subj, Gv, chunks,
                  sel, mode="alpha"):
    """内层 5 折（受试者级）选 α，或 ρ·尺度。

    `G_base`：折级输入 Gram（19×19）；`chunk_grams` 不用，改由 `Gv` 现算，
    以保证与 `protocol` 的 `centered_scale` 同源。
    """
    idx = np.append(np.asarray(sel, dtype=int), EC.DIM)
    sel = np.asarray(sel, dtype=int)
    G = G_base
    B = _design_cross(XY_by_subj["all"], Sy_by_subj["all"], sel)
    grid = ALPHAS_S0 if mode == "alpha" else RHO_GRID
    # ρ 的尺度单位：输入侧中心化 Gram 的迹 / k（与 EC.centered_scale 同式）
    Aug = Gv["all"]
    Sy = Aug[idx, EC.DIM]
    Ntot = float(Aug[EC.DIM, EC.DIM])
    C = Aug[np.ix_(sel, sel)] - np.outer(Sy[:NREG], Sy[:NREG]) / max(Ntot, 1.0)
    scale = float(np.trace(C) / NREG)
    best_v, best_err = float("nan"), np.inf
    for v in grid:
        errs = []
        for ch in chunks:
            Gh = Gv["chunks"][ch]
            Bh = _design_cross(XY_by_subj[ch], Sy_by_subj[ch], sel)
            al = float(v) if mode == "alpha" else float(v) * scale
            Wb = _fit_aug(G - Gh, B - Bh, NREG, al)
            errs.append(_sse_aug(Wb, Gh, Bh))
        m = float(np.mean(errs))
        if m < best_err:
            best_err, best_v = m, float(v)
    return (best_v if mode == "alpha" else best_v * scale), \
           (best_v if mode == "rho" else None)


# ----------------------------------------------------------------- 一趟流式统计
def build_stats(act, region_pos, ns, na, nn_pool):
    """单趟遍历：每记录帧内均值、18 维目标充分统计量、1-NN 池、常量先验所需总和。"""
    YY_s = np.zeros((ns, NREG, NREG))
    Sy_s = np.zeros((ns, NREG))
    N_s = np.zeros(ns)
    XY_s = np.zeros((ns, EC.DIM, NREG))
    Sx_s = np.zeros((ns, EC.DIM))
    Rt_ok = np.zeros((ns, na, NREG))
    N_ok = np.zeros((ns, na))
    rec_mean = np.zeros((ns, na, EC.DIM))
    Xp, Rp, sp, jp = [], [], [], []
    for s in range(ns):
        for j, xa, _ in EC.iter_subject(s, act):
            Rt = P.region_mass(xa, region_pos)              # (18,N)，已逐 sensel 截断
            X = xa.astype(np.float64)
            YY_s[s] += Rt @ Rt.T
            Sy_s[s] += Rt.sum(axis=1)
            N_s[s] += Rt.shape[1]
            XY_s[s] += X @ Rt.T
            Sx_s[s] += X.sum(axis=1)
            rec_mean[s, j] = np.maximum(xa, 0.0).mean(axis=1)
            tot = Rt.sum(axis=0)
            ok = tot > 0
            Rt_ok[s, j] = Rt[:, ok].sum(axis=1)
            N_ok[s, j] = float(ok.sum())
            n = xa.shape[1]
            m = min(nn_pool, n)
            pick = np.linspace(0, n - 1, m).astype(int)
            Xp.append(xa[:, pick].T.copy())
            Rp.append(Rt[:, pick].T.copy())
            sp.append(np.full(m, s, dtype=np.int16))
            jp.append(np.full(m, j, dtype=np.int16))
    return {"YY_s": YY_s, "Sy_s": Sy_s, "N_s": N_s, "XY_s": XY_s, "Sx_s": Sx_s,
            "Rt_ok": Rt_ok, "N_ok": N_ok, "rec_mean": rec_mean,
            "pool": {"X": np.vstack(Xp).astype(np.float32),
                     "R": np.vstack(Rp).astype(np.float32),
                     "s": np.concatenate(sp), "j": np.concatenate(jp)}}


def fold_stats(S, train):
    return {"YY": S["YY_s"][train].sum(axis=0), "Sy": S["Sy_s"][train].sum(axis=0),
            "N": float(S["N_s"][train].sum()),
            "XY": S["XY_s"][train].sum(axis=0), "Sx": S["Sx_s"][train].sum(axis=0),
            "YY_s": S["YY_s"], "Sy_s": S["Sy_s"], "N_s": S["N_s"],
            "XY_s": S["XY_s"], "Sx_s": S["Sx_s"], "train": list(train)}


def residual_stats(S, m0):
    """把以 m0 为基线的残差统计量就地推出（m0 为折级常数，可解析搬移）。"""
    N_s, YY_s, Sy_s, XY_s, Sx_s = S["N_s"], S["YY_s"], S["Sy_s"], S["XY_s"], S["Sx_s"]
    # YY' = YY − m0 Syᵀ − Sy m0ᵀ + N m0 m0ᵀ（逐受试者广播）
    YYr_s = (YY_s
             - m0[:, None] * Sy_s[:, None, :]
             - Sy_s[:, :, None] * m0[None, None, :]
             + N_s[:, None, None] * np.outer(m0, m0))
    Syr_s = Sy_s - N_s[:, None] * m0
    XYr_s = XY_s - Sx_s[:, :, None] * m0[None, None, :]
    tr = S["train"]
    return {"YY": YYr_s[tr].sum(axis=0), "Sy": Syr_s[tr].sum(axis=0),
            "N": float(N_s[tr].sum()), "XY": XYr_s[tr].sum(axis=0),
            "Sx": Sx_s[tr].sum(axis=0),
            "YY_s": YYr_s, "Sy_s": Syr_s, "N_s": N_s, "XY_s": XYr_s, "Sx_s": Sx_s}


def knn1_predict(pool, train_mask, Xte, sel, sd=None, chunk=1024):
    """1-NN：18 维选点输入空间取最近训练帧，输出该帧的 18 区质量（≥0）。

    `sd` 为**训练池**逐特征标准差（只用训练侧，不含标签，不是拟合参数）。
    不缩放是错的：不同 sensel 的量级差两个数量级，欧氏距离会被最大的那个通道支配，
    "最近邻"退化成"该通道读数最接近"，1-NN 于是比常数先验还差（R19 首跑即如此）。
    """
    idx = np.asarray(sel, dtype=int)
    Xtr = pool["X"][train_mask][:, idx].astype(np.float64)
    Rtr = pool["R"][train_mask].astype(np.float64)
    if sd is not None:
        Xtr = Xtr / sd
        Xte = Xte / np.asarray(sd, dtype=np.float64)[:, None]
    a2 = (Xtr ** 2).sum(axis=1)
    T = Xte.shape[1]
    out = np.empty((T, NREG), dtype=np.float64)
    for i in range(0, T, chunk):
        b = Xte[:, i:i + chunk].T.astype(np.float64)
        d = (b ** 2).sum(axis=1)[:, None] + a2[None, :] - 2.0 * (b @ Xtr.T)
        out[i:i + chunk] = Rtr[np.argmin(d, axis=1)]
    return out.T


def _spear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    return float((rx @ ry) / np.sqrt((rx @ rx) * (ry @ ry)))


def vector_stats(v):
    v = np.asarray(v, dtype=np.float64)
    f = v[np.isfinite(v)]
    return {"mean": float(f.mean()) if f.size else float("nan"),
            "sd": float(f.std(ddof=1)) if f.size > 1 else float("nan"),
            "n": int(f.size)}


# ----------------------------------------------------------------- 逐帧事件（G18-5）
def frame_events(s_star, Rt_by_act, Rh_by_act, X_by_act, sel, region_pos):
    blind, loss, unc, amb = [], [], [], []
    covered = np.zeros(EC.DIM, dtype=bool)
    covered[sel] = True
    reg_cov = np.array([covered[idx].any() for idx in region_pos])
    for j in sorted(Rt_by_act):
        cs_t, cs_h, ok = _cs(Rt_by_act[j], Rh_by_act[j])
        T = cs_t.shape[1]
        if T == 0:
            continue
        y = X_by_act[j][sel, :][:, ok]
        blind.append((np.abs(y).sum(axis=0) == 0).astype(np.int8))
        loss.append(np.abs(cs_h - cs_t).mean(axis=0))
        unc.append(cs_t[~reg_cov, :].sum(axis=0) if (~reg_cov).any() else np.zeros(T))
        rng = np.random.default_rng([PAIR_SEED, s_star, j])
        perm = rng.permutation(T)
        i1, i2 = perm[0::2], perm[1::2]
        m = min(i1.size, i2.size)
        i1, i2 = i1[:m], i2[:m]
        dy = np.linalg.norm(y[:, i1] - y[:, i2], axis=0)
        dF = np.abs(cs_t[:, i1] - cs_t[:, i2]).sum(axis=0)
        ap = (dy <= 2 * EPS_KPA) & (dF >= DELTA)
        av = np.zeros(T, dtype=np.int8)
        av[i1[ap]] = 1
        av[i2[ap]] = 1
        amb.append(av)
    if not blind:
        return {"n_frames": 0}
    return {"subject": s_star, "blind": np.concatenate(blind),
            "loss": np.concatenate(loss), "unc": np.concatenate(unc),
            "amb": np.concatenate(amb),
            "n_frames": int(sum(b.size for b in blind))}


def aggregate_events(event_rec):
    """按布局池化（先拼接再相除，避免除零与比值均值）。"""
    out = {}
    for lname in sorted({e["layout"] for e in event_rec if e.get("n_frames")}):
        rows = [e for e in event_rec if e["layout"] == lname and e.get("n_frames")]
        if not rows:
            continue
        blind = np.concatenate([e["blind"] for e in rows]).astype(bool)
        amb = np.concatenate([e["amb"] for e in rows]).astype(bool)
        loss = np.concatenate([e["loss"] for e in rows])
        unc = np.concatenate([e["unc"] for e in rows])
        subj = np.concatenate([[e["subject"]] * e["blind"].size for e in rows])
        obs = ~blind
        rs = np.array([_spear(amb[subj == s_], loss[subj == s_]) for s_ in np.unique(subj)])
        rs = rs[np.isfinite(rs)]
        rsl = np.array([_spear(blind[subj == s_].astype(float), loss[subj == s_])
                        for s_ in np.unique(subj)])
        rsl = rsl[np.isfinite(rsl)]
        tail = loss >= np.quantile(loss, 0.90)
        cells, cn = {}, {}
        for b in (0, 1):
            for q in (0, 1):
                m = (blind == bool(b)) & (amb == bool(q))
                cells[f"blind{b}_amb{q}"] = float(loss[m].mean()) if m.any() else None
                cn[f"blind{b}_amb{q}"] = int(m.sum())
        out[lname] = {
            "n_frames": int(loss.size),
            "blind_rate": float(blind.mean()),
            "amb_rate_all": float(amb.mean()),
            "amb_rate_given_observed": float(amb[obs].mean()) if obs.any() else float("nan"),
            "uncov_mass_mean": float(unc.mean()),
            "loss_mean": float(loss.mean()),
            "loss_given_blind": float(loss[blind].mean()) if blind.any() else float("nan"),
            "loss_given_observed": float(loss[obs].mean()) if obs.any() else float("nan"),
            "rho_blind_loss_pooled": _spear(blind.astype(float), loss),
            "rho_blind_loss_within_subject": float(np.mean(rsl)) if rsl.size else float("nan"),
            "rho_unc_loss": _spear(unc, loss),
            "rho_amb_loss_pooled": _spear(amb.astype(float), loss),
            "rho_amb_loss_observed_pooled": _spear(amb[obs].astype(float), loss[obs])
            if obs.sum() > 3 else float("nan"),
            "rho_amb_loss_within_subject": float(np.mean(rs)) if rs.size else float("nan"),
            "n_subject_pos_amb": int((rs > 0).sum()),
            "n_subject_significant_half": int((rs > 0.1).sum()),
            "n_subject_valid": int(rs.size),
            "tail_rate_if_amb": float(tail[amb].mean()) if amb.any() else float("nan"),
            "tail_rate_if_noamb": float(tail[~amb].mean()) if (~amb).any() else float("nan"),
            "cells_mean_loss": cells, "cells_n": cn,
        }
    return out


# ----------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["anchor", "full"])
    ap.add_argument("--layouts", default="region1,freq,dopt")
    ap.add_argument("--nn-pool", type=int, default=NN_POOL_PER_RECORD)
    ap.add_argument("--out-dir", default=str(HERE))
    a = ap.parse_args()

    t0 = time.time()
    act, region_pos, ns, na = EC.load_geom()
    saved = json.loads((S0_RUN / "folds.json").read_text(encoding="utf-8"))
    saved_ps = json.loads((S0_RUN / "per_subject.json").read_text(encoding="utf-8"))
    layouts_req = [x.strip() for x in a.layouts.split(",") if x.strip()]
    print(f"[geom] ns={ns} na={na} act[:6]={act[:6].tolist()} "
          f"regions={[len(r) for r in region_pos]}", flush=True)

    print("[data] 单趟统计…", flush=True)
    ST = build_stats(act, region_pos, ns, na, a.nn_pool)
    pool = ST["pool"]
    print(f"[data] {int(ST['N_s'].sum())} frames, 1-NN pool {pool['X'].shape} "
          f"({time.time()-t0:.0f}s)", flush=True)

    # ---------------- 锚定 1：布局重建 18/18 ----------------
    ok_l, comp = 0, []
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        h = ST["rec_mean"][train].mean(axis=(0, 1))     # 记录等权 ⇒ ACTIVITY_EQUAL
        h = h / float(h.mean())
        L = P.layout_region1(h, region_pos)
        ref = np.array(saved[s_star]["layouts"]["region1"])
        same = set(L.tolist()) == set(ref.tolist())
        ok_l += int(same)
        comp.append({"held_out": s_star, "match": bool(same),
                     "computed": L.tolist(), "saved": ref.tolist()})
    print(f"[anchor1] layout {ok_l}/{ns}", flush=True)
    anchor1 = {"match": ok_l, "n": ns, "pass": ok_l == ns}
    if not anchor1["pass"]:
        (Path(a.out_dir) / "R19A_ANCHOR.json").write_text(json.dumps(
            {"anchor_layout": anchor1, "folds": comp}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print("ANCHOR-FAIL: 布局重建不一致，中止", flush=True)
        return 3

    # ---------------- 锚定 2：原路径复现 S0 M4a ----------------
    G = EC.build_grams()
    Gv, Nv, Zv = G["G_S0"], G["N_S0"], G["Z_S0"]
    dev = []
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        Aug_total = Gv[train].sum(axis=0)
        chunks = EC.chunks_of(train, 5)
        Aug_chunks = [Gv[c].sum(axis=0) for c in chunks]
        nfr = [int(Nv[c].sum()) for c in chunks]
        nt = int(Nv[train].sum())
        p95 = EC.p95_train_shortcut(int(Zv[train].sum()), EC.DIM * nt)
        sel = np.array(saved[s_star]["layouts"]["region1"])
        alpha, _, _ = EC.select_hyper(Aug_total, Aug_chunks, sel, nfr, ALPHAS_S0,
                                      mode="alpha", penalize_intercept=True)
        Wb = EC.fit_from_gram(Aug_total, sel, alpha, penalize_intercept=True)
        recs = []
        for j, xa, _ in EC.iter_subject(s_star, act):
            rec = R.eval_record(EC.predict(Wb, sel, xa), xa, region_pos)
            if rec is None:
                continue
            rec["activity"] = j
            recs.append(rec)
        ref = saved_ps[s_star]["aggregate"]["region1"]["M4a"]
        dev.append(abs(R.aggregate_subject(recs, p95)["M4a"] - ref))
    anchor2 = {"max_abs_dev": float(np.max(dev)), "n": len(dev),
               "tolerance": 1e-12, "pass": bool(np.max(dev) < 1e-12)}
    print(f"[anchor2] max|dev|={anchor2['max_abs_dev']:.3e} pass={anchor2['pass']} "
          f"({time.time()-t0:.0f}s)", flush=True)
    (Path(a.out_dir) / "R19A_ANCHOR.json").write_text(json.dumps(
        {"anchor_layout": anchor1, "anchor_layout_folds": comp,
         "anchor_metric": anchor2, "elapsed_s": round(time.time() - t0, 1)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    if not anchor2["pass"]:
        print("ANCHOR-FAIL: 指标路径未复现 S0，中止", flush=True)
        return 4
    if a.mode == "anchor":
        print(f"[done] anchor only {time.time()-t0:.0f}s", flush=True)
        return 0

    # ---------------- A0 主循环 ----------------
    per_subject, fold_rec, event_rec = [], [], []
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        Aug_total = Gv[train].sum(axis=0)
        chunks = EC.chunks_of(train, 5)
        nfr = [int(Nv[c].sum()) for c in chunks]
        S = fold_stats(ST, train)

        lay = {kk: np.array(saved[s_star]["layouts"][kk]) for kk in ("region1", "freq")}
        lay["dopt"] = EC.greedy_dopt(Aug_total[:EC.DIM, :EC.DIM], K)

        num = ST["Rt_ok"][train].sum(axis=0)
        den = ST["N_ok"][train].sum(axis=0)
        m_act = num / np.maximum(den, 1.0)[:, None]
        m_pop = num.sum(axis=0) / max(float(den.sum()), 1.0)
        m_sub = (ST["Rt_ok"][s_star].sum(axis=0)
                 / max(float(ST["N_ok"][s_star].sum()), 1.0))

        Rt_by_act, X_by_act = {}, {}
        for j, xa, _ in EC.iter_subject(s_star, act):
            Rt_by_act[j] = P.region_mass(xa, region_pos)
            X_by_act[j] = xa
        nf = {j: Rt_by_act[j].shape[1] for j in Rt_by_act}

        agg = {"B0": m4a_of(Rt_by_act, {j: np.repeat(m_pop[:, None], nf[j], 1)
                                        for j in Rt_by_act}),
               "B1": m4a_of(Rt_by_act, {j: np.repeat(m_act[j][:, None], nf[j], 1)
                                        for j in Rt_by_act}),
               "B2": m4a_of(Rt_by_act, {j: np.repeat(m_sub[:, None], nf[j], 1)
                                        for j in Rt_by_act})}

        tr_mask = pool["s"] != s_star
        for lname in layouts_req:
            sel = np.asarray(lay[lname], dtype=int)
            alpha, _, _ = EC.select_hyper(Aug_total, np.array(
                [Gv[c].sum(axis=0) for c in chunks]), sel, nfr, ALPHAS_S0,
                mode="alpha", penalize_intercept=True)
            Wb = EC.fit_from_gram(Aug_total, sel, alpha, penalize_intercept=True)
            Rh3, Xte = {}, {}
            for j in Rt_by_act:
                Rh3[j] = P.region_mass(EC.predict(Wb, sel, X_by_act[j]), region_pos)
                Xte[j] = X_by_act[j][sel, :].astype(np.float64)
            # B7：同模型、输入=训练均值（常数预测 ⇒ 区质量逐列相同，可先算一次）
            xbar = S["Sx"] / max(S["N"], 1.0)
            R7c = P.region_mass((Wb[:K].T @ xbar[sel] + Wb[K])[:, None], region_pos)
            Rh7 = {j: np.repeat(R7c, nf[j], 1) for j in Rt_by_act}
            # B4：直接回归 18 区质量（输入=选点读数，目标=区质量）
            Gbase = _design_gram(Aug_total, sel)
            XYa = {"all": S["XY"]}
            Sya = {"all": S["Sy"]}
            Gch = {}
            for c in chunks:
                key = id(c)
                cc = tuple(c)
                Gch[cc] = _design_gram(Gv[list(c)].sum(axis=0), sel)
                XYa[cc] = S["XY_s"][c].sum(axis=0)
                Sya[cc] = S["Sy_s"][c].sum(axis=0)
            chunks_key = [tuple(c) for c in chunks]
            Gvd = {"all": Aug_total, "chunks": Gch}
            a4, _ = _select_alpha(Gbase, None, XYa, Sya, Gvd, chunks_key, sel, "alpha")
            B4x = _design_cross(S["XY"], S["Sy"], sel)
            W4 = _fit_aug(Gbase, B4x, NREG, a4)
            Rh4 = {j: np.maximum(W4[:NREG].T @ Xte[j] + W4[NREG][:, None], 0.0) for j in Xte}
            # B6：对 B0 残差做收缩（目标 = y − m0，输入相同）
            m0 = m_pop
            Sr = residual_stats(S, m0)
            XYr_a = {"all": Sr["XY"]}
            Syr_a = {"all": Sr["Sy"]}
            for cc in chunks_key:
                XYr_a[cc] = Sr["XY_s"][list(cc)].sum(axis=0)
                Syr_a[cc] = Sr["Sy_s"][list(cc)].sum(axis=0)
            a6, rho6 = _select_alpha(Gbase, None, XYr_a, Syr_a, Gvd, chunks_key, sel, "rho")
            B6x = _design_cross(Sr["XY"], Sr["Sy"], sel)
            W6 = _fit_aug(Gbase, B6x, NREG, a6)
            Rh6 = {j: np.maximum(m0[:, None] + W6[:NREG].T @ Xte[j] + W6[NREG][:, None], 0.0)
                   for j in Xte}
            # B5：零参数 1-NN（特征按训练池标准差缩放；再报未缩放敏感性）
            sd = pool["X"][tr_mask][:, sel].astype(np.float64).std(axis=0)
            sd[sd <= 0] = 1.0
            Rh5 = {j: knn1_predict(pool, tr_mask, Xte[j], sel, sd) for j in Xte}
            Rh5r = {j: knn1_predict(pool, tr_mask, Xte[j], sel, None) for j in Xte}

            agg[f"B3|{lname}"] = m4a_of(Rt_by_act, Rh3)
            agg[f"B7|{lname}"] = m4a_of(Rt_by_act, Rh7)
            agg[f"B4|{lname}"] = m4a_of(Rt_by_act, Rh4)
            agg[f"B6|{lname}"] = m4a_of(Rt_by_act, Rh6)
            agg[f"B5|{lname}"] = m4a_of(Rt_by_act, Rh5)
            agg[f"B5raw|{lname}"] = m4a_of(Rt_by_act, Rh5r)

            if lname in ("region1", "freq"):
                ev = frame_events(s_star, Rt_by_act, Rh3, X_by_act, sel, region_pos)
                ev["layout"] = lname
                event_rec.append(ev)

            rec = {"held_out": s_star, "layout": lname, "sel": sel.tolist(),
                   "alpha_b3": float(alpha), "alpha_b4": float(a4),
                   "rho_b6": rho6, "alpha_b6": float(a6)}
            if lname == "dopt":
                h = ST["rec_mean"][train].mean(axis=(0, 1))
                rec["dopt_nodes_in_lowest_pressure_quartile"] = int(
                    sum(h[i] <= np.quantile(h, 0.25) for i in sel))
                rec["dopt_nodes_in_lowest_tertile"] = int(
                    sum(h[i] <= np.quantile(h, 1 / 3) for i in sel))
            fold_rec.append(rec)

        per_subject.append({"subject": s_star, "aggregate": agg})
        print(f"  fold {s_star:2d} {time.time()-t0:5.0f}s "
              + " ".join(f"{m}={agg[m]['M4a']:.4f}" for m in
                         ("B0", "B2", "B3|region1", "B4|region1", "B5|region1")),
              flush=True)

    # ---------------- 汇总 ----------------
    def vec(key):
        return np.array([p["aggregate"][key]["M4a"] for p in per_subject], dtype=np.float64)

    def delta(k1, k2):
        d = vec(k1) - vec(k2)
        st = P.paired_stats(d)
        return {"mean": float(np.nanmean(d)), **st,
                "n_pos": int((d > 0).sum()), "n": int(np.isfinite(d).sum())}

    table = {kk: vector_stats(vec(kk)) for kk in ("B0", "B1", "B2")}
    for lname in layouts_req:
        for m in ("B3", "B7", "B4", "B6", "B5", "B5raw"):
            table[f"{m}|{lname}"] = vector_stats(vec(f"{m}|{lname}"))

    dsets = {}
    for lname in layouts_req:
        dsets[lname] = {
            "d_prior_act": delta("B0", "B1"),
            "d_identity": delta("B0", "B2"),
            "d_sensing": delta("B2", f"B3|{lname}"),
            "d_sensing_vs_act": delta("B1", f"B3|{lname}"),
            "d_total": delta("B0", f"B3|{lname}"),
            "d_pipeline": delta(f"B4|{lname}", f"B3|{lname}"),
            "d_nonlin": delta(f"B4|{lname}", f"B5|{lname}"),
            "d_nonlin_recon": delta(f"B3|{lname}", f"B5|{lname}"),
            "d_prior_resid": delta(f"B6|{lname}", f"B3|{lname}"),
            "d_inclass": delta(f"B7|{lname}", f"B3|{lname}"),
        }

    out = {
        "label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
        "authorization": "g5_authorization_r19 = G18-1 + G18-2 + G18-5",
        "anchor": {"layout": f"{anchor1['match']}/{anchor1['n']}",
                   "metric_max_abs_dev": anchor2["max_abs_dev"]},
        "config": {"k": K, "cv": "LOSO 22", "layouts": layouts_req,
                   "nn_pool_per_record": a.nn_pool,
                   "nn_pool_rows": int(pool["X"].shape[0]),
                   "eps_kpa": EPS_KPA, "delta": DELTA,
                   "alpha_grid": list(ALPHAS_S0), "rho_grid": list(RHO_GRID),
                   "b1_note": "B1 用活动标签（需活动已知），参数 21×18",
                   "prior_note": "常量先验 = 有效帧上的平均区质量，再按行归一为份额",
                   "b5_note": "1-NN 训练池为每 (受试者,活动) 等距抽样，池越小 1-NN 越吃亏"},
        "table": table, "deltas": dsets, "per_subject": per_subject,
        "folds": fold_rec, "events": aggregate_events(event_rec),
        "elapsed_s": round(time.time() - t0, 1),
    }
    ob = Path(a.out_dir) / "R19A_A0.json"
    ob.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {ob} {time.time()-t0:.0f}s", flush=True)
    for kk, v in table.items():
        print(f"  {kk:<14} {v['mean']:.4f} (sd {v['sd']:.4f})", flush=True)
    for kk, v in dsets["region1"].items():
        print(f"  {kk:<18} {v['mean']:+.4f} CI[{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}] "
              f"MDD={v['mdd_ref']:.4f} pos={v['n_pos']}/{v['n']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

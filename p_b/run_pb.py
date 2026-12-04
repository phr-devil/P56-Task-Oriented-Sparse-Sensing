"""P-B 主驱动（H6A-GLOVE）

用法（仅在 preflight 通过后）：
    python p_b/preflight.py && python p_b/run_pb.py --version S0 --out _runs/<run_id>

严格性说明：
  - 导入时先跑 preflight，不通过直接退出（不写任何文件）
  - 每折的 S_k 显式落盘（§12 留痕要求）
  - 逐受试者指标与逐区分解全部落盘，不只汇总
  - 失败折记录后继续，不静默丢弃

诚实声明（代码成熟度）：
  - 本轮**未执行**，故代码未经真实数据检验；仅通过语法编译、单元测试与 preflight 拒绝测试。
  - 主循环当前只接线 `recon_ridge`；`recon_pca_ridge` 与 `recon_idw` 已实现但**未被调用**，
    首次真实运行前必须单独验证（不得假定可用）。
  - v1.4 修正（R6）：CVaR 改为严格序位尾部；新增 `freq_matched` 臂与 O2 覆盖率摘要
    （rho_min / rho_mean / n_uncovered）；区域份额对负值截断。
  - v1.5 修正（R7）：① 零质量预测不再填均匀分布，改读作 ĈS≡0，并把 `ZFR` 列为
    与 `M4a` 同表的独立指标；② CVaR 总体显式化——`M4a` 主定义为 ACTIVITY_EQUAL，
    FRAME_POOLED 降为 `M4a_pool`；`M3` 同步改为活动等权（否则两个共主落在不同总体）；
    ③ 新增 `M4a_cond` / `M2_cond` / `n_act_dropped_cond` 供"重建质量 vs 失败率"分解。
  - v1.6 修正（R8）：① 布局热度改为**记录等权（ACT-EQ）**，与 `M4a` 的评价目标一致；
    旧帧加权热度降为敏感性，只做**布局层**诊断（`folds.json.hotness.jaccard`），
    指标层重跑须另行授权。② 修正 "POOLED ≥ ACT-EQ 恒成立" 的错误表述（protocol.py 注释）。
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import protocol as P            # noqa: E402
import preflight                # noqa: E402


# ----------------------------- 数据装载 -----------------------------
def load_all(cap: bool) -> dict:
    """返回 {subject: [ (activity, xa:(361,N) ), ... ]}，xa 已按版本决定是否截断。"""
    path = ROOT / "_DATA_STAGING" / "D1_ZENODO_4607289" / "dataset.mat"
    f = h5py.File(path, "r")
    g = f["dataset"]
    ns, na = g["presRaw"].shape            # h5py: (subject, activity)

    blk = np.array(f[g["iColRegion"][0, 0]])
    regions = []
    for k in range(blk.shape[0]):
        v = blk[k, 0]
        v = np.array(f[v]).ravel() if not isinstance(v, np.ndarray) or v.dtype == object else np.atleast_1d(v)
        regions.append(np.sort(np.atleast_1d(np.array(v)).astype(int).ravel()))

    x0 = np.array(f[g["presRaw"][0, 0]])
    act = np.where(~np.all(x0 == -1, axis=1))[0]
    raw2pos = {int(c) + 1: p for p, c in enumerate(act)}
    region_pos = [np.array([raw2pos[int(c)] for c in r]) for r in regions]

    data = {i: [] for i in range(ns)}
    for i in range(ns):
        for j in range(na):
            x = np.array(f[g["presRaw"][i, j]], dtype=np.float32)
            xa = x[act]                                     # (361,N)
            if cap:
                xa = np.minimum(xa, P.CAP_KPA)
            data[i].append((j, xa))
    f.close()
    return {"data": data, "region_pos": region_pos, "n_subjects": ns, "n_act": na}


# ----------------------------- 重建器 -----------------------------
def recon_ridge_fit(x_tr, y_tr, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0), inner_folds=5):
    """训练侧拟合：返回 `(W, b, {"alpha": best})`。**与测试记录无关。**

    R12 拆分说明（纯记忆化，不改任何数值）：
    `y_tr` 只依赖 `x_tr`（折决定）与 `y_tr` 的选中行（臂决定），**不依赖测试记录**。
    原实现把这一步塞在逐记录循环里，于是同一折同一臂的常数选择被重算了 21 次
    （22 折 × 21 活动 × 3 臂 = 1386 次，其中只有 66 次是唯一的），实测 6.3 小时里
    约 95% 是同一个算术。拆出来后 W/b/alpha 完全不变，只是不再重复。
    """
    subs = sorted(x_tr.keys())
    order = np.array(subs)
    chunks = np.array_split(order, inner_folds)
    best, best_err = alphas[0], np.inf
    for a in alphas:
        errs = []
        for c in chunks:
            hold = set(c.tolist())
            fit_s = [s for s in subs if s not in hold]
            if not fit_s or not hold:
                continue
            X = np.hstack([x_tr[s] for s in fit_s])
            Y = np.hstack([y_tr[s] for s in fit_s])
            W, b = P.fit_ridge(Y, X, a)
            se, sn = 0.0, 0
            for s in hold:
                pr = P.apply_ridge(y_tr[s], W, b)
                se += float(((pr - x_tr[s]) ** 2).sum())
                sn += x_tr[s].size
            errs.append(se / max(sn, 1))
        m = float(np.mean(errs)) if errs else np.inf
        if m < best_err:
            best, best_err = a, m
    X = np.hstack([x_tr[s] for s in subs])
    Y = np.hstack([y_tr[s] for s in subs])
    W, b = P.fit_ridge(Y, X, best)
    return W, b, {"alpha": best}


def recon_ridge(x_tr, y_tr, y_te, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0), inner_folds=5):
    """岭回归，alpha 用**训练受试者内部**的折选（§6 T5/T7）。"""
    W, b, info = recon_ridge_fit(x_tr, y_tr, alphas, inner_folds)
    return P.apply_ridge(y_te, W, b), info


def recon_pca_ridge(x_tr, y_tr, y_te, ms=(5, 10, 20, 40, 80), alphas=(1.0, 10.0, 100.0), inner_folds=5):
    """PCA + 岭，m 与 alpha 均在训练受试者内部选（§6 T6/T7）。"""
    subs = sorted(x_tr.keys())
    X = np.hstack([x_tr[s] for s in subs])
    Y = np.hstack([y_tr[s] for s in subs])
    chunks = np.array_split(np.array(subs), inner_folds)
    best = (None, None, np.inf)
    mu, comp = P.fit_pca(X, max(ms))
    Zall = comp @ (X - mu[:, None])                    # (mmax, Ntot) 预先算好
    for m in ms:
        for a in alphas:
            errs = []
            for c in chunks:
                hold = set(c.tolist())
                fit_s = [s for s in subs if s not in hold]
                if not fit_s or not hold:
                    continue
                bounds, pos = {}, 0
                for s in subs:
                    n = x_tr[s].shape[1]
                    bounds[s] = (pos, pos + n)
                    pos += n
                tr_cols = np.concatenate([np.arange(*bounds[s]) for s in fit_s])
                Z = Zall[:m, tr_cols]
                A = np.vstack([Y[:, tr_cols], np.ones((1, tr_cols.size))])
                G = A @ A.T
                G.flat[:: m + 2] += a
                B = A @ Z.T
                Wz = np.linalg.solve(G, B)             # (k+1, m)
                se, sn = 0.0, 0
                for s in hold:
                    lo, hi = bounds[s]
                    Zte = Zall[:m, lo:hi]
                    Ate = np.vstack([Y[:, lo:hi], np.ones((1, hi - lo))])
                    pred = (Wz[:Y.shape[0]].T @ Ate[:Y.shape[0]]).T @ comp[:m] + mu
                    ref = X[:, lo:hi]
                    se += float(((pred - ref) ** 2).sum())
                    sn += ref.size
                errs.append(se / max(sn, 1))
            mm = float(np.mean(errs)) if errs else np.inf
            if mm < best[2]:
                best = (m, a, mm)
    m, a, _ = best
    Z = Zall[:m]
    A = np.vstack([Y, np.ones((1, Y.shape[1]))])
    G = A @ A.T
    G.flat[:: m + 2] += a
    B = A @ Z.T
    Wz = np.linalg.solve(G, B)
    Ate = np.vstack([y_te, np.ones((1, y_te.shape[1]))])
    pred = (Wz[: y_te.shape[0]].T @ Ate[: y_te.shape[0]]).T @ comp[:m] + mu
    return pred, {"m": int(m), "alpha": float(a)}


GRID_RC = {}


def make_layout(arm: str, score: np.ndarray, region_pos: list[np.ndarray],
                freq_ref: np.ndarray | None = None) -> np.ndarray:
    """按臂名构造布局。`freq_ref` 允许 freq_matched 复用同一热度口径下的 freq 布局。"""
    if arm == "region1":
        return P.layout_region1(score, region_pos)
    if arm == "freq":
        return P.layout_freq(score)
    if arm == "freq_matched":
        base = freq_ref if freq_ref is not None else P.layout_freq(score)
        return P.layout_freq_matched(score, region_pos, P.counts_per_region(base, region_pos))
    raise SystemExit(f"unknown arm {arm}")


def build_layouts(arms, score: np.ndarray, region_pos: list[np.ndarray]) -> dict:
    out = {}
    for arm in arms:
        out[arm] = make_layout(arm, score, region_pos, out.get("freq"))
    return out


def fold_hotness(cells_tr: list[np.ndarray], region_pos: list[np.ndarray], arms) -> tuple:
    """折内热度与布局（Z-11）。

    返回 `(score, layouts, layouts_fw, diag)`：
      - `score` 为 **ACT-EQ 记录等权**热度（主，用于全部主结果布局）；
      - `layouts_fw` 为帧加权热度下的同族布局，**只用于诊断**（不训练、不评价）；
      - `diag` 记录逐臂 Jaccard 与逐区节点数差，`status` 按预注册阈值 0.90 判定。
    `cells_tr` 必须是**每条记录一个元素**；传拼接矩阵会静默退化为帧加权（有单测锁定）。
    """
    score = P.train_hotness(cells_tr, mode=P.HOTNESS_PRIMARY)
    score_fw = P.train_hotness(cells_tr, mode=P.HOTNESS_SENSITIVITY)
    layouts = build_layouts(arms, score, region_pos)
    layouts_fw = build_layouts(arms, score_fw, region_pos)
    jac = {a: P.layout_jaccard(layouts[a], layouts_fw[a]) for a in arms}
    diag = {
        "primary": P.HOTNESS_PRIMARY,
        "sensitivity": P.HOTNESS_SENSITIVITY,
        "jaccard": {a: float(v) for a, v in jac.items()},
        "min_jaccard": float(min(jac.values())) if jac else float("nan"),
        "n_per_region_delta": {a: [int(u - v) for u, v in zip(
            P.counts_per_region(layouts_fw[a], region_pos),
            P.counts_per_region(layouts[a], region_pos))] for a in arms},
        "status": ("HOTNESS_ROBUST" if jac and min(jac.values()) >= P.HOTNESS_SENSITIVITY_MIN_JACCARD
                   else "HOTNESS_SENSITIVE_PENDING_RUN"),
    }
    return score, layouts, layouts_fw, diag


def recon_idw(y_te, sel, region_pos, grid_rc):
    """反距离加权：只用格点索引距离，均匀 pitch 在归一化中约掉（无需 mm）。"""
    rc = grid_rc[sel]                                   # (k,2)
    allrc = grid_rc                                  # (361,2)
    d = np.sqrt(((allrc[:, None, :] - rc[None, :, :]) ** 2).sum(-1))   # (361,k)
    d = np.maximum(d, 1e-6)
    w = 1.0 / (d ** 2)
    w = w / w.sum(axis=1, keepdims=True)
    return w @ y_te


# ----------------------------- 评估 -----------------------------
def eval_record(pred, xa, region_pos):
    """单条记录的逐帧中间量（一行 = 一个受试者 × 一个活动）。

    不在此处求 CVaR：CVaR 的统计总体由 `aggregate_subject` 决定（Z-8），逐记录先算
    再平均会暗中固定一种（错误的）总体定义。
    """
    cs_t = P.region_shares(xa, region_pos)          # (18,T)，全零真值帧为 NaN 列
    cs_h, zero = P.region_shares_pred(pred, region_pos)   # Z-7：零质量帧读作 ĈS≡0
    ok = np.isfinite(cs_t).all(axis=0)              # 只保留真值定义良好的帧
    if not ok.any():
        return None
    return {
        "loss": np.abs(cs_h[:, ok] - cs_t[:, ok]),  # (18,T')
        "cs_t": cs_t[:, ok],
        "cs_h": cs_h[:, ok],
        "zero": zero[ok],                           # 已评价帧上的零质量掩码
        "sse": float(((pred[:, ok] - xa[:, ok]) ** 2).sum()),
        "n_scalar": float(pred[:, ok].size),
        "n_frames": int(ok.sum()),
        "n_frames_raw": int(cs_t.shape[1]),
        "n_zero_mass_pred": int(zero[ok].sum()),
        "M2_rec": float(np.abs(cs_h[:, ok] - cs_t[:, ok]).mean()),
    }


def aggregate_subject(records, p95_train):
    """受试者级聚合（Z-7 零质量语义 + Z-8 统计总体）。

    主指标 `M4a`   = ACTIVITY_EQUAL：每活动内 18 区等权 CVaR，再对活动等权平均。
    敏感性 `M4a_pool` = FRAME_POOLED：全部帧拼接后逐区 CVaR，再 18 区等权。
    敏感性 `M4a_cond` = ACTIVITY_EQUAL，但仅在**非零质量帧**上（与 ZFR 联读，用于区分
                        "重建质量"与"重建失败率"，不得单独用于主张）。
    """
    if not records:
        return None
    loss_by_act = {r["activity"]: r["loss"] for r in records}
    loss_pool = np.hstack([r["loss"] for r in records])
    cs_t = np.hstack([r["cs_t"] for r in records])
    cs_h = np.hstack([r["cs_h"] for r in records])
    zero = np.concatenate([r["zero"] for r in records])
    R = loss_pool.shape[0]

    acteq = P.cvar_region_activity(loss_by_act)
    pooled = P.cvar_pooled(loss_pool)

    # 条件版（仅非零质量帧）：每个活动内部先剔除失败帧
    cond_by_act = {}
    for r in records:
        keep = ~r["zero"]
        if keep.any():
            cond_by_act[r["activity"]] = r["loss"][:, keep]
    cond = P.cvar_region_activity(cond_by_act)
    n_cond = int((~zero).sum())

    m3_pool = P.equal_weight_mean(P.key_miss(cs_t, cs_h, np.ones(R, dtype=bool)))
    # M3 是主指标之一，必须与 M4a 用**同一总体**（Z-8）。否则两个主指标落在不同总体定义上，
    # 判读时会自相矛盾。逐活动算漏检率 → 活动等权；池化版降为敏感性。
    m3_by_act = {}
    for r in records:
        nreg = r["cs_t"].shape[0]
        m3_by_act[r["activity"]] = P.equal_weight_mean(
            P.key_miss(r["cs_t"], r["cs_h"], np.ones(nreg, dtype=bool)))
    m3_vals = np.array([v for v in m3_by_act.values() if np.isfinite(v)])
    M3 = float(m3_vals.mean()) if m3_vals.size else float("nan")

    sse = sum(r["sse"] for r in records)
    nsc = sum(r["n_scalar"] for r in records)
    return {
        "M4a": acteq["primary"],                     # 主指标：活动等权
        "M4a_pool": pooled["primary"],               # 敏感性：帧池化
        "M4a_cond": cond["primary"],                 # 敏感性：仅非零质量帧
        "M4b": P.cvar_tail(loss_pool.ravel()),       # 诊断：跨区合并，无区域语义
        "M3": M3,                                    # 主指标：与 M4a 同总体（活动等权）
        "M3_pool": m3_pool,                          # 敏感性：帧池化
        "M2": float(loss_pool.mean()),
        "M2_cond": float(loss_pool[:, ~zero].mean()) if n_cond else float("nan"),
        "M1": float(np.sqrt(sse / max(nsc, 1.0)) / max(p95_train, 1e-9)),
        "ZFR": P.zero_mass_rate(zero),               # 零质量失败率，必须与 M4a 同表
        "per_region_M4a": acteq["per_region"],
        "per_region_M4a_pool": pooled["per_region"],
        "per_activity_M4a": acteq["per_activity"],
        "per_activity_M3": {int(k): (None if not np.isfinite(v) else float(v))
                            for k, v in m3_by_act.items()},
        "n_act_valid": len(acteq["per_activity"]),
        "n_act_dropped_cond": len(records) - len(cond_by_act),
        "n_region_M4a_valid": int(np.isfinite(
            np.array([v if v is not None else np.nan for v in acteq["per_region"]])).sum()),
        "n_frames_pooled": int(loss_pool.shape[1]),
        "n_frames_cond": n_cond,
        "n_zero_mass_pred": int(zero.sum()),
        "M4a_recmean": float(np.nanmean([r["M2_rec"] for r in records])),
    }



def _json_default(o):
    """落盘兜底：只把 numpy 标量/数组转成原生类型；其他类型仍然抛错。

    刻意**不**用 `str(o)` 兜底——那会把"忘了转类型"变成静默的字符串，
    产物看起来正常但数值已不可用。
    """
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"不可序列化类型：{type(o).__name__}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="S0", choices=list(P.VERSIONS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="region1,freq,freq_matched",
                    help="region1 | freq | freq_matched（freq_matched 依赖 freq，须同时或在其后给出）")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    # 门禁在**解析出将要运行的配置之后**执行：G5 的授权范围必须覆盖本次的 version 与 arms，
    # 而不是笼统地"授予 P-B"。
    fails = preflight.check(version=args.version, arms=tuple(arms))
    if fails:
        print("PREFLIGHT: REFUSED — P-B 未执行")
        for f in fails:
            print("  -", f)
        return 2

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)

    cfgv = P.VERSIONS[args.version]
    bundle = load_all(cap=cfgv["cap"])
    data, region_pos = bundle["data"], bundle["region_pos"]
    ns, na = bundle["n_subjects"], bundle["n_act"]

    # ---- S3 帧级去截断（R10 修正） ------------------------------------------------------
    # 此前 `drop_clipped_frames` 只写在 VERSIONS 里，run_pb **从不读取**：S3 会静默等于 S0，
    # 即"报告了一个并不存在的敏感性分析"。现按记录预算掩码（与折无关，只算一次）。
    # 语义：一帧只要有一个 sensel 达到 CAP，整帧剔除；输入与目标共用同一掩码。
    # 布局热度仍按**全集**计算（TASKSPEC §7 只要求"重算 M2–M4"，不动选点），故此处不筛 cells。
    keep_frames = None
    s3_stat = {"enabled": False, "frames_in": 0, "frames_kept": 0, "records_dropped": 0}
    if cfgv["drop_clipped_frames"]:
        keep_frames = {s: [P.frames_within_cap(xa) for (_, xa) in data[s]] for s in range(ns)}
        s3_stat["enabled"] = True

    # 格点坐标（用于 IDW），结构性常量
    f = h5py.File(ROOT / "_DATA_STAGING" / "D1_ZENODO_4607289" / "dataset.mat", "r")
    sc = np.array(f["senselCol"]).T                    # (29,25) MATLAB 顺序
    # R12 修复：此处原为 `np.array(f["dataset"]["presRaw"][0,0])`，少了外层 `f[...]`，
    # 得到的是 0 维对象数组（HDF5 引用未解引用），随后 `np.all(..., axis=1)` 抛 AxisError。
    # 即：执行器此前**从未**端到端跑通过一次（与 PREPARED_NOT_RUN 状态一致）。
    x0 = np.array(f[f["dataset"]["presRaw"][0, 0]])
    act = np.where(~np.all(x0 == -1, axis=1))[0]
    raw2rc = {}
    for r in range(sc.shape[0]):
        for c in range(sc.shape[1]):
            raw2rc[int(sc[r, c])] = (r, c)
    grid_rc = np.array([raw2rc[int(c) + 1] for c in act], dtype=float)   # (361,2)
    f.close()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    per_subject = []
    fold_info = []

    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        if keep_frames is None:
            x_tr = {s: np.hstack([xa for (_, xa) in data[s]]) for s in train}
        else:
            x_tr = {s: np.hstack([xa[:, keep_frames[s][k]]
                                  for k, (_, xa) in enumerate(data[s])]) for s in train}
            x_tr = {s: v for s, v in x_tr.items() if v.shape[1] >= P.CVAR_MIN_N}
            train = [s for s in train if s in x_tr]      # 全帧被剔净的受试者退出本折训练集
        # 热度必须按**记录**喂入（每个 (受试者×活动) 一个元素），不能喂拼接后的大矩阵，
        # 否则帧数信息已丢失、无论怎么归一化都退回帧加权（Z-11）。
        cells_tr = [xa for s in train for (_, xa) in data[s]]
        p95 = float(np.percentile(np.concatenate([x.ravel() for x in x_tr.values()]), 95))

        _, layouts, layouts_fw, hot_diag = fold_hotness(cells_tr, region_pos, arms)

        # 测试受试者：逐记录累积，受试者级池化后再算官方指标
        subj_res = {a: [] for a in arms}
        # 每折每臂只需拟合一次：`y_tr` 与测试记录无关（R12）。数值与逐记录调用完全一致。
        fitted = {arm: recon_ridge_fit(x_tr, {s: x_tr[s][sel, :] for s in train})
                  for arm, sel in layouts.items()}
        for (j, xa_te) in data[s_star]:
            if (s_star, j) == P.FULLY_CLIPPED_RECORD and cfgv["drop_full_clipped"]:
                continue
            if keep_frames is not None:
                m = keep_frames[s_star][j]
                s3_stat["frames_in"] += int(xa_te.shape[1])
                xa_te = xa_te[:, m]
                s3_stat["frames_kept"] += int(xa_te.shape[1])
                if xa_te.shape[1] < P.CVAR_MIN_N:       # 剔净的记录无法定义 CVaR，整条丢弃并计数
                    s3_stat["records_dropped"] += 1
                    continue
            for arm, sel in layouts.items():
                W, b, info = fitted[arm]
                y_te = xa_te[sel, :]
                pred = P.apply_ridge(y_te, W, b)
                rec = eval_record(pred, xa_te, region_pos)
                if rec is None:
                    continue
                rec["activity"] = j
                rec["arm"] = arm
                rec["hparams"] = info
                subj_res[arm].append(rec)
        agg = {a: aggregate_subject(subj_res[a], p95) for a in arms}
        for a in arms:                      # 逐条诊断落盘（去掉大数组后仍可追溯）
            subj_res[a] = [{k: v for k, v in r.items()
                            if k not in ("loss", "cs_t", "cs_h", "zero")}
                           for r in subj_res[a]]
        per_subject.append({"subject": s_star, "aggregate": agg,
                            "per_record": {a: subj_res[a] for a in arms}})
        fold_info.append({"held_out": s_star,
                          "layouts": {a: sel.tolist() for a, sel in layouts.items()},
                          "layouts_frame_weighted": {a: sel.tolist() for a, sel in layouts_fw.items()},
                          "hotness": hot_diag,
                          "coverage": {a: P.coverage_stats(sel, region_pos)
                                       for a, sel in layouts.items()},
                          "alpha_selected": [r["hparams"] for r in subj_res.get(arms[0], [])][:1]})

    # 配对检验（所有臂两两比较）
    # R12 修复：`prov` 原先在 summary 里被引用、却在 manifest 段才定义——S0 一旦跑完
    # 就会在构造 summary 时抛 UnboundLocalError，即"执行器从未真正走通过这一行"。
    prov = preflight.provenance_of_disk()
    summary = {"version": args.version, "arms": arms,
               "provenance": prov["label"],
               "provenance_authenticated": bool(prov["authenticated"]),
               "primary_metric": "M4a",
               "primary_population": P.CVAR_POPULATION_PRIMARY,
               "sensitivity_metrics": ["M4a_pool", "M4a_cond", "M3", "M2", "M1", "M4b"],
               "cvar_definition": "strict_top_k (k = ceil(n/10), 整数运算)",
               "zero_mass_convention": "ZERO_FILL（ĈS≡0，禁用均匀填充；ZFR 单列报告）",
               "layout_hotness_primary": P.HOTNESS_PRIMARY,
               "layout_hotness_sensitivity": P.HOTNESS_SENSITIVITY,
               "population_ordering_note": "不主张 POOLED 与 ACT-EQ 的任何普遍大小关系（R8/Z-10）"}
    # 热度口径敏感性汇总：逐折 Jaccard 的最小值决定是否需要额外授权的指标层重跑
    jm = np.array([f["hotness"]["min_jaccard"] for f in fold_info], dtype=float)
    jm = jm[np.isfinite(jm)]
    summary["layout_hotness_min_jaccard"] = {
        "mean": float(jm.mean()) if jm.size else float("nan"),
        "min": float(jm.min()) if jm.size else float("nan"),
        "n_folds": int(jm.size),
    }
    summary["layout_hotness_status"] = (
        "HOTNESS_ROBUST" if jm.size and float(jm.min()) >= P.HOTNESS_SENSITIVITY_MIN_JACCARD
        else "HOTNESS_SENSITIVE_PENDING_RUN")
    metrics = ("M4a", "M4a_pool", "M4a_cond", "M3", "M3_pool", "M2", "M1", "M4b", "ZFR")
    for a, b in itertools.combinations(arms, 2):
        for m in metrics:
            d = np.array([row["aggregate"][a][m] - row["aggregate"][b][m]
                          for row in per_subject
                          if row["aggregate"].get(a) and row["aggregate"].get(b)])
            summary[f"{a}_minus_{b}_{m}"] = P.paired_stats(d)
        # 总体敏感性守卫：主指标与帧池化版的符号若相反，不得择一报告
        p = summary[f"{a}_minus_{b}_M4a"]["mean"]
        q = summary[f"{a}_minus_{b}_M4a_pool"]["mean"]
        if np.isfinite(p) and np.isfinite(q) and np.sign(p) != np.sign(q):
            summary[f"{a}_vs_{b}_population_flag"] = "POPULATION_SENSITIVE"
        # 零质量守卫：任一臂失败率过高时，M4a 的优势不得单独作为结论
        zfr = max(float(np.nanmean([row["aggregate"][x]["ZFR"] for row in per_subject]))
                  for x in (a, b))
        if np.isfinite(zfr) and zfr > 0.05:
            summary[f"{a}_vs_{b}_zero_mass_flag"] = f"ZFR_HIGH({zfr:.3f})"

    manifest = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "provenance": prov["label"],
        "provenance_authenticated": bool(prov["authenticated"]),
        "provenance_note": prov["note"],
        "python": platform.python_version(), "numpy": np.__version__,
        "data_md5": preflight.EXPECTED_MD5,
        "protocol_sha256": hashlib.sha256((ROOT / "TASKSPEC_v1.md").read_bytes()).hexdigest(),
        "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in [HERE / "protocol.py", HERE / "run_pb.py"]},
        "constants": {"K": P.K_BUDGET, "THR": P.THR_KEY, "CAP": P.CAP_KPA,
                      "CVAR": P.CVAR_ALPHA, "SEEDS": P.SEEDS_RAND,
                      "HOTNESS": P.HOTNESS_PRIMARY,
                      "HOTNESS_SENS_MIN_JACCARD": P.HOTNESS_SENSITIVITY_MIN_JACCARD,
                      "BOOTSTRAP": [P.BOOTSTRAP_N, P.BOOTSTRAP_SEED]},
        "elapsed_s": round(time.time() - t0, 1),
        "s3_frame_filter": s3_stat,
        "frames_note": ("真值全零帧（Σ_R=0）剔除，未计入任何指标；预测零质量帧按 ZERO_FILL "
                        "计入（ℓ_r=CS_r），其频率单列为 ZFR"),
    }

    for name, obj in (("per_subject.json", per_subject), ("summary.json", summary),
                      ("folds.json", fold_info), ("manifest.json", manifest)):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                           default=_json_default), encoding="utf-8")
    print(f"DONE {out}  elapsed={manifest['elapsed_s']}s")
    # R12 修复：原循环对所有 dict 值套用配对统计的键（`ci_lo`/`ci_hi`），
    # 而 `layout_hotness_min_jaccard` 也是 dict（键为 mean/min/n_folds），
    # 于是跑到收尾打印时 KeyError——**文件已写盘但进程以异常退出**，
    # 一个成功的运行会被误判为失败。改为只打印真的是配对统计的块。
    for k, v in summary.items():
        if isinstance(v, dict) and {"mean", "ci_lo", "ci_hi", "n"} <= set(v):
            print(f"  {k}: Δ={v['mean']:+.4f} "
                  f"CI=[{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}] n={v['n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

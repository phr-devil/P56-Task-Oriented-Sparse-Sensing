"""R14 探索性执行核心（E1/E2/E3）：增广 Gram 充分统计量。

## 为什么可以这样做，而不是"近似"或"偷工减料"

`protocol.fit_ridge` 的全部输入只是 `Y = [y; 1]` 的**增广 Gram**：

    G = YᵀY,  G.flat[::k+2] += α,  B = Yᵀx,  Wb = G⁻¹B

而 Gram 对**帧**与对**受试者**都可加：

    G(fold) = Σ_{s∈train} G(s),     G(fit) = G(fold) − G(held chunk)

所以一次遍历得到 22 个 (362×362) 的逐受试者 Gram 之后，任何
（折, 臂, α）组合都只是 19×19 求解 + 19×361 回代，不必再扫帧。
R12 的记忆化（1386→66 次拟合）是这个恒等式的弱形式；这里是它的完全形式。

**这不是近似**：`Wb` 与逐帧实现只差浮点求和顺序。验证闸门是 `--mode repro`：
必须逐受试者复现 R12 的 S0（容差见 `REPRO_TOL`），否则后续结果一律不得采信。

## 一处必须显式记录的实现事实（R14 发现）

`protocol.fit_ridge` 的注释写"不惩罚截距"，但 `G.flat[:: k + 2]` 在 (k+1)×(k+1)
矩阵上的步长**恰好等于主对角线步长**，因此它把 α 加到了**全部 k+1 个对角元**上，
包括截距。已在 `_evidence/r14a_intercept_penalty.py` 中逐索引验证。

- 在 S0 的 α≤100 下：α/N ≈ 100/3.1e5 = 3e-4，对 M4a 的影响可忽略（已量化）；
- 在 E3 的尺度归一化网格下：α 可达 1e7 量级，α/N ≫ 1，**截距会被压向 0**，
  预测整体塌缩为 0。这是纯粹的实现伪影，不是正则化的科学含义。

故本模块 `penalize_intercept` 显式可配：E1/E2 复刻原行为（保证与 S0 可比），
E3 主结果用"按意图不惩罚截距"，并把"照代码惩罚"作为并列的敏感性列。
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import protocol as P  # noqa: E402

MAT = ROOT / "_DATA_STAGING" / "D1_ZENODO_4607289" / "dataset.mat"
DIM = 361
AUG = DIM + 1
CACHE = ROOT / "_evidence" / "r14_subject_grams_v2.npz"
REPRO_TOL = 1e-9          # 单受试者 M4a 的复现容差（绝对）


# ----------------------------------------------------------------- 数据与几何
def load_geom():
    """与 `run_pb.load_all` 同构地解出有效列与 18 区索引。"""
    with h5py.File(MAT, "r") as f:
        g = f["dataset"]
        blk = np.array(f[g["iColRegion"][0, 0]])
        regions = []
        for k in range(blk.shape[0]):
            v = blk[k, 0]
            v = (np.array(f[v]).ravel()
                 if (not isinstance(v, np.ndarray) or v.dtype == object)
                 else np.atleast_1d(v))
            regions.append(np.sort(np.atleast_1d(np.array(v)).astype(int).ravel()))
        x0 = np.array(f[g["presRaw"][0, 0]])
        act = np.where(~np.all(x0 == -1, axis=1))[0]
        ns, na = g["presRaw"].shape
    raw2pos = {int(c) + 1: p for p, c in enumerate(act)}
    region_pos = [np.array([raw2pos[int(c)] for c in r]) for r in regions]
    return act, region_pos, ns, na


def clip_mask(x_raw: np.ndarray) -> np.ndarray:
    """S3 帧掩码：该帧**有任何 sensel 触顶**则为 False（要剔除）。

    必须用**未封顶**的原始值判定，理由是一个在真实执行时才会暴露的浮点事实：

        np.float32(517.11) = 517.1099853515625  <  517.11

    而 `protocol.frames_within_cap` 判的是 `max(x) < cap`。一旦先 `np.minimum(x, CAP)`
    再判定，触顶帧的 max 恰为 517.1099853515625，**永远小于** 517.11 ⇒ 掩码恒真 ⇒
    S3 静默退化为 S0。R14 首跑即命中此情形（`frames_kept == frames_in`），
    由 R10 写下的中止条件拦下，未产生任何"敏感性结论"。

    本函数按 TASKSPEC §5 的**语义**（触顶即剔）在原始值上判定，不复用那个被判错的谓词。
    `protocol.py` 未作任何修改（冻结件），缺陷记入 `RESEARCH_RECORD.md` R14。
    """
    return np.max(np.asarray(x_raw, dtype=np.float64), axis=0) < P.CAP_KPA


def iter_subject(s, act):
    """产出 `(activity, xa_capped:(361,N) float32, keep_mask:(N,) bool)`。

    `xa_capped` 与 `run_pb.load_all(cap=True)` 逐位一致；`keep_mask` 由**原始值**算出
    （见 `clip_mask` 的理由）。
    """
    with h5py.File(MAT, "r") as f:
        g = f["dataset"]
        na = g["presRaw"].shape[1]
        for j in range(na):
            raw = np.array(f[g["presRaw"][s, j]], dtype=np.float32)[act]
            keep = clip_mask(raw)
            yield j, np.minimum(raw, P.CAP_KPA), keep


# ----------------------------------------------------------------- 逐受试者 Gram
def _aug_block(X: np.ndarray) -> np.ndarray:
    """(361, N) → (362,362) = [X;1]ᵀ[X;1]。最后一行/列是 [Σx, N]。"""
    C = X @ X.T
    ssum = X.sum(axis=1)
    N = X.shape[1]
    G = np.empty((AUG, AUG), dtype=np.float64)
    G[:DIM, :DIM] = C
    G[:DIM, DIM] = ssum
    G[DIM, :DIM] = ssum
    G[DIM, DIM] = float(N)
    return G


def build_grams(force: bool = False) -> dict:
    """构建/读取逐受试者增广 Gram（S0 与 S3 两版）。

    落盘缓存 `_evidence/r14_subject_grams_v1.npz`，并用 dataset.mat 的 md5
    做失效判定——数据一改，缓存立即作废，不会静默复用旧 Gram。
    """
    md5 = hashlib.md5(MAT.read_bytes()).hexdigest() if not CACHE.exists() else None
    if CACHE.exists() and not force:
        d = np.load(CACHE)
        if str(d["data_md5"]) == hashlib.md5(MAT.read_bytes()).hexdigest():
            return {k: d[k] for k in d.files}
    act, region_pos, ns, na = load_geom()
    G0 = np.zeros((ns, AUG, AUG))
    G3 = np.zeros((ns, AUG, AUG))
    N0 = np.zeros(ns, dtype=np.int64)
    N3 = np.zeros(ns, dtype=np.int64)
    Z0 = np.zeros(ns, dtype=np.int64)     # 非零值个数（供 p95 的精确判据）
    Z3 = np.zeros(ns, dtype=np.int64)
    for i in range(ns):
        for j, x, keep in iter_subject(i, act):
            X = x.astype(np.float64)
            G0[i] += _aug_block(X)
            N0[i] += X.shape[1]
            Z0[i] += int((X > 0).sum())
            X3 = X[:, keep]
            G3[i] += _aug_block(X3)
            N3[i] += X3.shape[1]
            Z3[i] += int((X3 > 0).sum())
    out = {"G_S0": G0, "G_S3": G3, "N_S0": N0, "N_S3": N3, "Z_S0": Z0, "Z_S3": Z3,
           "data_md5": np.array(hashlib.md5(MAT.read_bytes()).hexdigest())}
    np.savez_compressed(CACHE, **out)
    return {k: v for k, v in out.items()}


# ----------------------------------------------------------------- 拟合（Gram 版）
def _sub_idx(sel: np.ndarray) -> np.ndarray:
    return np.append(np.asarray(sel, dtype=int), DIM)


def fit_from_gram(Aug: np.ndarray, sel, alpha: float,
                  penalize_intercept: bool = True) -> np.ndarray:
    """`Wb`（(k+1)×361），与 `protocol.fit_ridge` 同一方程。

    `penalize_intercept=True` 复刻 `G.flat[::k+2] += alpha` 的**实际**行为
    （该切片命中的是全部 k+1 个对角元，含截距）；`False` 是代码注释所声明的意图。
    """
    idx = _sub_idx(sel)
    k = len(sel)
    G = Aug[np.ix_(idx, idx)].copy()
    B = Aug[np.ix_(idx, np.arange(DIM))]
    d = np.arange(k + 1) if penalize_intercept else np.arange(k)
    G[d, d] += alpha
    return np.linalg.solve(G, B)


def predict(Wb: np.ndarray, sel, xa: np.ndarray) -> np.ndarray:
    """与 `protocol.apply_ridge` 同式：`W @ y + b`。"""
    k = len(sel)
    return Wb[:k].T @ xa[np.asarray(sel, dtype=int), :] + Wb[k][:, None]


def sse_from_gram(Wb: np.ndarray, Aug_h: np.ndarray, sel) -> float:
    """留出块上的 SSE，**完全由 Gram 算出**（不重建预测）。

    ||WbᵀA − X||² = tr(Wbᵀ Ĝ Wb) − 2 tr(Wbᵀ B̂) + tr(M)，
    其中 Ĝ/B̂/M 是留出块增广 Gram 的子块。三项都是同一个 Gram 的不同切片，
    因此内层 CV 不需要持有留出块的帧。
    """
    idx = _sub_idx(sel)
    Gh = Aug_h[np.ix_(idx, idx)]
    Bh = Aug_h[np.ix_(idx, np.arange(DIM))]
    tr = float(np.trace(Aug_h[:DIM, :DIM]))
    WtG = Wb.T @ Gh
    return float(np.sum(WtG * Wb.T) - 2.0 * np.sum(Wb * Bh) + tr)


def centered_scale(Aug: np.ndarray, sel) -> float:
    """`trace(ycᵀyc)/k`——正则化强度的尺度单位（仅用训练侧量）。"""
    idx = np.asarray(sel, dtype=int)
    yy = Aug[np.ix_(idx, idx)]
    sy = Aug[idx, DIM]
    N = float(Aug[DIM, DIM])
    C = yy - np.outer(sy, sy) / max(N, 1.0)
    return float(np.trace(C) / len(idx))


def select_hyper(Aug_total: np.ndarray, Aug_chunks: list[np.ndarray], sel,
                 n_frames: list[int], grid, mode: str = "alpha",
                 penalize_intercept: bool = True) -> tuple[float, float, list[float]]:
    """内层 5 折（受试者级）选 α 或 ρ。返回 `(alpha, value, curve)`。

    与 `run_pb.recon_ridge_fit` 的判定顺序完全一致：按 grid 顺序遍历，
    **严格更小**才更新（并列时保留靠前者）。
    `mode="rho"` 时 `alpha = ρ · trace(ycᵀyc)/k`，逐折（逐 fit 集）重算尺度，
    使各臂的**相对**正则强度可比——S0 的绝对 α 网格恰恰在这一点上是不公平的
    （C 的 Gram 迹只有 B 的 0.118 倍，同一个 α 对 C 意味着 8 倍强的相对正则）。
    """
    best_val = float(grid[0])
    best_alpha = float("nan")
    best_err = np.inf
    curve = []
    for v in grid:
        errs = []
        for c, Aug_h in enumerate(Aug_chunks):
            G_fit = Aug_total - Aug_h
            if mode == "rho":
                a = float(v) * centered_scale(G_fit, sel)
            else:
                a = float(v)
            Wb = fit_from_gram(G_fit, sel, a, penalize_intercept)
            se = sse_from_gram(Wb, Aug_h, sel)
            errs.append(se / max(DIM * n_frames[c], 1))
        m = float(np.mean(errs)) if errs else np.inf
        curve.append(m if np.isfinite(m) else None)
        if m < best_err:
            best_val, best_err = float(v), m
            best_alpha = (float(v) * centered_scale(Aug_total, sel)) if mode == "rho" else float(v)
    return best_alpha, best_val, curve


def greedy_dopt(G361: np.ndarray, k: int = P.K_BUDGET) -> np.ndarray:
    """贪心主元（= 列主元 QR 的前 k 个主元）。与 `_evidence/r13f_dopt_layout.py` 同算法。

    纯选点：只做 Schur 补与 argmax，不解方程、不预测、不产生指标。
    """
    A = np.array(G361, dtype=np.float64, copy=True)
    order = []
    for _ in range(k):
        j = int(np.argmax(np.diag(A)))
        order.append(j)
        d = A[j, j]
        if d <= 0:
            break
        p = A[:, j].copy()
        A -= np.outer(p, p) / d
        A[j, :] = 0.0
        A[:, j] = 0.0
    return np.sort(np.array(order, dtype=int))


def p95_train_shortcut(nz: int, n: int) -> float:
    """`P95_train` 的**精确**快路径。

    数据非负（-1 间隙已在有效列外剔除）⇒ `p95 = 0 ⟺ 非零元占比 ≤ 5%`。
    该分支在 22 折上恒成立（R13 已证 3.376%–3.690%），故不必真的排序 1.1 亿个数。
    不成立时**报错**而不是近似——M1 的分母是有定义的量，不能猜。
    """
    frac = nz / max(n, 1)
    if frac <= 0.05:
        return 0.0
    raise RuntimeError(f"p95 快路径不适用（非零占比 {frac:.4f} > 0.05）；"
                       "需显式实现精确分位数，不得用近似替代")


def chunks_of(subjects: list[int], inner_folds: int = 5) -> list[list[int]]:
    """与 `run_pb.recon_ridge_fit` 同一切分：`np.array_split(sorted(subs), 5)`。"""
    return [c.tolist() for c in np.array_split(np.array(sorted(subjects)), inner_folds)]

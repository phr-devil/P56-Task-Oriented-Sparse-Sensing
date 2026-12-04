"""P-B 协议常量与算子（H6A-GLOVE）

严格对应 G4_PROTOCOL_REVIEW_v1.5.md 的 §2–§6（v1.5 变更：Z-10 总体表述、Z-11 热度口径）。
本模块只定义，不执行任何拟合；导入即安全。

设计约束（不可放宽）:
  - 真值单帧、不做时间对齐、不使用 presInterpSync / GF / CGF
  - 目标泛函 CS_r = R_r / sum_r R_r，与真值使用同一算子
  - 所有 train-only 操作只在训练受试者上估计（§6 T1–T12）
  - 归一化只能用 y_t 可算量或训练集常数（T9）
"""
from __future__ import annotations

import numpy as np

# ---------------- 固定常量（预声明，不得随折变化） ----------------
CAP_KPA = 517.11          # 75.0 psi，作者派生表示的硬上限
THR_KEY = 0.10            # 关键区域阈值，先验固定（T10）
K_BUDGET = 18             # 等预算主对比
CVAR_ALPHA = 0.90
# 尾部比例 = (1-alpha) = NUM/DEN。用整数算术算 k，避免 ceil(0.1*100)=11 这类浮点误差。
CVAR_TAIL_NUM, CVAR_TAIL_DEN = 1, 10
CVAR_MIN_N = 100          # 每评价单元最少有效帧数，保证尾部 k >= 10
BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 20261123
SEEDS_RAND = [11, 23, 37, 41, 53, 67, 79, 83, 97, 101,
              113, 127, 139, 149, 157, 163, 179, 191, 199, 211]  # 20 个预声明种子

# 超量程敏感性版本（§5）
VERSIONS = {
    "S0": dict(cap=True, drop_full_clipped=False, drop_clipped_frames=False),
    "S1": dict(cap=False, drop_full_clipped=False, drop_clipped_frames=False),
    "S2": dict(cap=True, drop_full_clipped=True, drop_clipped_frames=False),
    "S3": dict(cap=True, drop_full_clipped=False, drop_clipped_frames=True),
}
FULLY_CLIPPED_RECORD = (14, 0)   # (subject, activity) 0-based，R4 实测 100% 帧触顶


# ---------------- 指标算子 ----------------
def tail_size(n: int) -> int:
    """严格尾部样本数 k = ceil(n * NUM/DEN)，整数运算，无浮点误差。"""
    return max(1, (int(n) * CVAR_TAIL_NUM + CVAR_TAIL_DEN - 1) // CVAR_TAIL_DEN)


def cvar_tail(x: np.ndarray, min_n: int = CVAR_MIN_N) -> float:
    """CVaR_0.90 = 严格最差 10% 尾部均值：排序后取最大的 k=tail_size(n) 个值的平均。

    为什么不用"阈值法"（x >= quantile(.90)）：
      并列值会让阈值法纳入远超 10% 的样本。若误差分布大量为 0（本任务常见：
      区域内无接触时 |CS_hat-CS|=0，且 2.79% 帧为全零帧），quantile(.90) 恰为 0，
      整个样本都会被纳入尾部 → CVaR 被稀释到接近均值，而不是最差 10%。
      序位法按名次取定 k 个值，对并列不敏感，且对并列的打破方式不变（同值互换不影响均值）。

    边界约定：
      - 全零输入 → 0.0（不是 NaN）。"误差恒为 0"是有效的完美结果。
      - n < min_n → NaN（尾部样本过少，估计不稳）。默认 min_n=100 ⇒ k>=10。
      - NaN/inf 先剔除再计数；若剔除后不足 min_n 同样返回 NaN。
    """
    a = np.asarray(x, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    n = a.size
    if n < min_n:
        return float("nan")
    k = tail_size(n)
    a = np.sort(a)                      # 升序，末尾 k 个即最差
    return float(a[n - k:].mean())


def cvar_quantile_threshold_DEPRECATED(x: np.ndarray, alpha: float = CVAR_ALPHA) -> float:
    """【已废弃，仅用于量化旧实现的偏差，不得进入任何主结果】

    旧定义 mean{x_i : x_i >= quantile(x, alpha)}。保留是为了在审计中并列展示
    "旧定义 vs 严格定义"的差距，证明该修正不是形式主义。
    """
    a = np.asarray(x, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    q = np.quantile(a, alpha, method="linear")
    tail = a[a >= q]
    return float(tail.mean()) if tail.size else float("nan")



def region_mass(xa: np.ndarray, region_pos: list[np.ndarray]) -> np.ndarray:
    """`R_r(t) = Σ_{c∈r} max(x,0)` → (18,T)。负值截断在此处统一完成。

    压强为负在物理上不可能，但岭回归输出可以为负；不截断则负值会**反向计入**该区域
    份额，使 ĈS 偏离单纯形而虚增 |ĈS−CS|。真值侧本就非负（-1 间隙已在外部剔除），
    截断对真值无影响。
    """
    X = np.maximum(xa, 0.0)
    return np.vstack([X[idx, :].sum(axis=0) for idx in region_pos])


def region_shares(xa: np.ndarray, region_pos: list[np.ndarray]) -> np.ndarray:
    """真值侧区域占比 CS（(18,T)）。全零帧返回 NaN 列，由调用方按规则剔除。

    仅用于真值。预测侧必须走 `region_shares_pred`——两者对"全零"的语义不同（Z-7）。
    """
    R = region_mass(xa, region_pos)
    tot = R.sum(axis=0)
    out = np.full_like(R, np.nan, dtype=np.float64)
    ok = tot > 0
    out[:, ok] = R[:, ok] / tot[ok]
    return out


def region_shares_pred(pred: np.ndarray, region_pos: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """预测侧区域占比（Z-7 修正）：零质量帧**不填均匀分布**，按模型的字面声明读出。

    返回 `(cs_hat, zero_mask)`。

    为什么禁用均匀填充：`Σ_r R̂_r = 0` 意味着该重建宣称"处处无接触"，是一次**完全漏检**，
    不是"无效帧"。填 1/18 会用一个任意的最大熵先验把它伪装成一次合法预测，而且在真值
    本身接近均匀的那些帧上，均匀填充的 L1 误差接近 0 —— **完全失败反而得分接近满分**。
    这就是"用均匀分布掩盖完全漏检"。

    本实现读作 `ĈS_r ≡ 0`：模型声称每个区域的份额都是 0。于是
      - `ℓ_r = |0 − CS_r| = CS_r`，`Σ_r ℓ_r = 1`（当 Σ_r CS_r = 1），即"猜空"的固定代价；
      - 若真值集中（如 CS_17 = 0.85），代价立刻反映为 0.85，不会被摊薄；
      - `M3` 中所有关键区域自动计为漏检（`0 < 0.10`），语义一致。

    **必须同时报告零质量失败率 ZFR**（见 `zero_mass_rate`）。理由：任何填充规则都不是
    中性的 —— 均匀填充在集中真值上更狠、在弥散真值上更松；零填充恒为 1。既然不存在
    "正确"的插补，失败就必须作为一个**独立的率**被测量，而不能只折进损失里。
    """
    R = region_mass(pred, region_pos)               # 已截断，故 R >= 0
    tot = R.sum(axis=0)
    ok = tot > 0
    out = np.zeros_like(R, dtype=np.float64)        # 失败帧留 0，且**故意不归一化**
    out[:, ok] = R[:, ok] / tot[ok]
    return out, ~ok


def zero_mass_rate(zero_mask: np.ndarray) -> float:
    """ZFR = 零质量预测帧 / 已评价帧。分母为真值有效的帧（全零真值帧已被剔除）。"""
    z = np.asarray(zero_mask, dtype=bool).ravel()
    return float(z.mean()) if z.size else float("nan")


def key_miss(cs_true: np.ndarray, cs_hat: np.ndarray, region_valid: np.ndarray) -> np.ndarray:
    """每区关键接触漏检率（§3.3 M3）。分母为关键帧数；无关键帧的区返回 NaN。"""
    miss = np.full(cs_true.shape[0], np.nan)
    for r in range(cs_true.shape[0]):
        if not region_valid[r]:
            continue
        k = cs_true[r] >= THR_KEY
        n_key = int(k.sum())
        if n_key < 10:                     # 关键事件太少，不估
            continue
        miss[r] = float(((cs_hat[r] < THR_KEY) & k).sum() / n_key)
    return miss


def equal_weight_mean(values: np.ndarray) -> float:
    """L2：18 区等权平均，忽略 NaN（§3.2）。"""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


# ---------------- CVaR 的统计总体（Z-8，R8/Z-10 修正表述） ----------------
# 两种估计量指向**不同的目标**，不是同一目标的两种算法：
#   ACT-EQ（主）：每活动内先算 CVaR（区内 18 区等权），再对 21 个活动等权平均。
#                 目标 = "从 21 种 ADL 中均匀抽一种，其最差 10% 帧的区域份额误差"。
#   POOLED（敏感性）：受试者全部活动帧拼接后算 CVaR。
#                 目标 = "该受试者全部录制时间上的最差 10% 帧"。
# 主定义取 ACT-EQ 的理由是**目标**而非精度：活动时长 N ∈ [181,2561]（14 倍）是录制协议
# 的产物，不是 ADL 的重要性；POOLED 会让一个长活动独占受试者的尾部定义，等于按一个
# 无关变量加权。两者必须同时报告；若符号相反则判 POPULATION_SENSITIVE，不得择一。
#
# 【R8/Z-10 修正】**没有任何普遍大小关系**。R7 曾写 "POOLED ≥ ACT-EQ 恒成立，与帧数无关"，
# 这是错的，已撤回。CVaR 对混合**不是线性**的：POOLED 是把各活动按**帧数**混合后的尾部均值，
# 不等于各活动尾部均值的等权平均。两个方向都可实现（见
# `tests/test_protocol.py::TestCVaRPopulation::test_no_universal_ordering_counterexample`）：
#   - 短而差的活动（长度份额远小于尾部份额）→ 其尾部被长活动**稀释** ⇒ POOLED < ACT-EQ；
#   - 长而差的活动 → 独占池化尾部 ⇒ POOLED > ACT-EQ。
# 还需注意：**长度相同并不保证相等**。200/200、其一全失明时 ACT-EQ = 0.25 而 POOLED = 0.50，
# 因为池化尾部按数值取前 k，会把更差活动的全部帧吸进来。两者只在**各活动损失分布彼此相同**
# 时重合（那时按任何逻辑取尾都是同一批数值）。
# 因此"总体不同"这一点的正当性来自**目标不同**，不来自任何不等式；实测的
# 0.1898 vs 0.2837 是**描述性**结果，不是该不等式的证据。
CVAR_POPULATION_PRIMARY = "ACTIVITY_EQUAL"
CVAR_POPULATION_SENSITIVITY = "FRAME_POOLED"


def cvar_region_activity(loss_by_act: dict[int, np.ndarray],
                         min_n: int = CVAR_MIN_N) -> dict:
    """ACT-EQ 估计量。

    `loss_by_act[a]` 形状 (18, T_a)。返回
      `primary`      = mean_a ( mean_r CVaR_r,a )        主指标
      `per_region`   = mean_a CVaR_r,a                    逐区分解（18）
      `per_activity` = mean_r CVaR_r,a                    逐活动值（用于诊断活动异质性）
      `valid_cells`  有效 (a,r) 单元数
    两级平均都是**等权**；NaN 单元在各自层级剔除，不补值。
    """
    if not loss_by_act:
        return {"primary": float("nan"), "per_region": [], "per_activity": {},
                "valid_cells": 0}
    acts = sorted(loss_by_act)
    n_reg = max(loss_by_act[a].shape[0] for a in acts)
    M = np.full((len(acts), n_reg), np.nan, dtype=np.float64)
    for i, a in enumerate(acts):
        L = loss_by_act[a]
        for r in range(L.shape[0]):
            M[i, r] = cvar_tail(L[r], min_n)
    per_act = np.array([equal_weight_mean(M[i, :]) for i in range(len(acts))])
    finite = per_act[np.isfinite(per_act)]
    per_reg = np.array([equal_weight_mean(M[:, r]) for r in range(M.shape[1])])
    return {
        "primary": float(finite.mean()) if finite.size else float("nan"),
        "per_region": [None if not np.isfinite(v) else float(v) for v in per_reg],
        "per_activity": {int(a): (None if not np.isfinite(per_act[i]) else float(per_act[i]))
                         for i, a in enumerate(acts)},
        "valid_cells": int(np.isfinite(M).sum()),
    }


def cvar_pooled(loss_pooled: np.ndarray, min_n: int = CVAR_MIN_N) -> dict:
    """POOLED 估计量（敏感性）：受试者全部活动帧拼接后，逐区 CVaR，再 18 区等权。"""
    L = np.asarray(loss_pooled, dtype=np.float64)
    v = np.array([cvar_tail(L[r, :], min_n) for r in range(L.shape[0])])
    return {
        "primary": equal_weight_mean(v),
        "per_region": [None if not np.isfinite(x) else float(x) for x in v],
    }


def paired_stats(delta: np.ndarray, seed: int = BOOTSTRAP_SEED) -> dict:
    """受试者级配对差 + 百分位 bootstrap 95% CI（§3.4）。"""
    d = np.asarray(delta, dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size < 3:
        return {"n": int(d.size), "mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(d, size=d.size, replace=True).mean() for _ in range(BOOTSTRAP_N)])
    return {
        "n": int(d.size),
        "mean": float(d.mean()),
        "ci_lo": float(np.quantile(boots, 0.025)),
        "ci_hi": float(np.quantile(boots, 0.975)),
        "mdd_ref": float(2.80 * d.std(ddof=1) / np.sqrt(d.size)),
    }


# ---------------- 布局（全部 train-only，§6 T1–T4） ----------------
# 节点热度（R8/Z-11：布局选择必须与 ACT-EQ 评价目标一致）
HOTNESS_PRIMARY = "ACTIVITY_EQUAL"
HOTNESS_SENSITIVITY = "FRAME_WEIGHTED"
HOTNESS_SENSITIVITY_MIN_JACCARD = 0.90     # 低于此值 ⇒ 布局选择对热度口径敏感，须单独授权后跑臂


def train_hotness(cells: list[np.ndarray],
                  mode: str = HOTNESS_PRIMARY,
                  normalize: bool = True) -> np.ndarray:
    """节点热度 `h_i`（i = 1..361 个有效 sensel），**只用训练受试者**。

    参数
    ----
    `cells` : `[(361, N_{s,a}), ...]`，**每个元素必须是一条记录**（一个受试者 × 一个活动），
              而不是把某受试者的 21 个活动先横向拼接成 (361, ΣN)。这个区分就是本函数的
              全部要点：拼成一个大矩阵后，帧数信息已经丢失，无论再怎么除都会退回帧加权。

    定义（两种口径，均为明确写出的公式，不留隐含默认）
    --------------------------------------------------
    记录内热度 `m_{s,a,i} = (1/N_{s,a}) Σ_t max(x_{s,a,i,t}, 0)`   （kPa，帧内均值）

    * `ACTIVITY_EQUAL`（主）：`h_i = (1/|C|) Σ_{(s,a)∈C} m_{s,a,i}`
      即**每条记录等权** ⇒ 同一受试者内 21 个活动等权（与 `M4a` 的目标一致），
      且各受试者等权（每受试者记录数相同，462/22 = 21）。
    * `FRAME_WEIGHTED`（敏感性）：`h_i = Σ_{(s,a)} Σ_t max(x_{s,a,i,t},0) / Σ_{(s,a)} N_{s,a}`
      即旧 `train_scores` 的行为：长记录按其帧数占比获得权重。

    **为什么主口径必须是记录等权**：评价层的 `M4a` 对 21 个活动等权，若布局选择用帧加权，
    则"选点"与"评分"对同一个活动赋予不同权重（长活动既决定选点、又被高权重评价），
    形成口径错配：布局会被系统性推向长活动的热点，而指标并不按该权重评价。

    归一化规则（`normalize=True`）
    ------------------------------
    `h̃_i = h_i / mean_j(h_j)`（分母为 361 个有效 sensel 的算术均值，逐折在训练侧重算）。
    这使热度成为**无量纲相对量**（均值 = 1），可跨折比较。三点必须写清：
      1. **不改变任何布局**——三种布局只依赖 `argmax` / 全局 top-k / 区内名次，全部对正常数
         缩放不变（单测锁定）；
      2. **禁止逐区归一化**：区内除以区均值会把冷区的小值放大成"热"，直接破坏 `L_freq`
         "全局最热"的定义；
      3. 归一化只用训练侧常数，**不使用测试受试者的任何量**（含其最大值、分位数）。
    若 `mean_j h_j = 0`（全零训练数据，实际不可能）则原样返回，不做除法。
    """
    cells = list(cells)
    if not cells:
        return np.zeros(0)
    if mode == HOTNESS_PRIMARY:
        acc, m = 0.0, 0
        for xa in cells:
            acc = acc + np.maximum(xa, 0.0).mean(axis=1)
            m += 1
        h = acc / max(m, 1)
    elif mode == HOTNESS_SENSITIVITY:
        tot, n = 0.0, 0
        for xa in cells:
            tot = tot + np.maximum(xa, 0.0).sum(axis=1)
            n += xa.shape[1]
        h = tot / max(n, 1)
    else:
        raise ValueError(f"unknown hotness mode {mode!r}")
    h = np.asarray(h, dtype=np.float64).ravel()
    if normalize:
        mu = float(h.mean()) if h.size else 0.0
        if mu > 0:
            h = h / mu
    return h


def train_scores(x_train: list[np.ndarray]) -> np.ndarray:
    """【DEPRECATED，仅作敏感性】旧帧加权热度：参数是按受试者拼接后的大矩阵。

    等价于 `train_hotness(x_train, mode=FRAME_WEIGHTED, normalize=False)`（单测锁定），
    保留是因为它把 N 个活动拼成 (361, ΣN) 后仍能复现旧数值，便于与 R7 之前的记录对齐。
    **不得再用于主布局选择**（R8/Z-11）。
    """
    return train_hotness(x_train, mode=HOTNESS_SENSITIVITY, normalize=False)


def layout_freq(score: np.ndarray, k: int = K_BUDGET) -> np.ndarray:
    return np.argsort(-score)[:k]


def layout_region1(score: np.ndarray, region_pos: list[np.ndarray]) -> np.ndarray:
    """每区 1 节点，区内取训练接触质量最大者（§6 T2）。"""
    return np.array([int(idx[np.argmax(score[idx])]) for idx in region_pos])


def layout_freq_matched(score: np.ndarray, region_pos: list[np.ndarray],
                        n_vec: np.ndarray) -> np.ndarray:
    """O1（作者采纳）：节点数向量与 L_freq 完全相同，但区内取**中位热度** sensel。

    目的：让 rho_r = n_r/|A_r| 与 L_freq 逐区一致，把"区内位置"从"区域节点数"中分离。

    **能力边界（必须与结果一起报告）**：本臂只匹配 n_r 这一个量。它**不**匹配
      - 区内节点的空间离散度（freq 臂的节点聚集在最热 sensel 上，本臂分散在中位带）；
      - 传感器贴附/解剖变异；
      - 关键帧出现的位置。
    因此本臂出现差异 ≠ "存在独立机制"；它只排除"差别仅由各区域节点计数造成"这一
    个特定替代解释。反之，若本臂无差异，则可以有力地降级为纯覆盖率结论。
    """

    sel = []
    for r, idx in enumerate(region_pos):
        want = int(n_vec[r])
        if want <= 0:
            continue
        n_r = idx.size
        # 防御性截断：调用方给的 n_vec 应恒可行（源自 freq 布局的区内计数）。
        # 若仍超界，宁可取该区全部节点，也不得用负索引静默少取（R6 静态检查发现的缺陷）。
        want = min(want, n_r)
        order = idx[np.argsort(score[idx], kind="stable")]      # 区内按训练热度升序
        start = (n_r - want) // 2                               # 以中位名次为中心的窗口
        picks = order[start:start + want]
        sel.extend(int(v) for v in picks)
    return np.array(sorted(set(sel)))


def counts_per_region(sel: np.ndarray, region_pos: list[np.ndarray]) -> np.ndarray:
    return np.array([len(set(sel.tolist()) & set(idx.tolist())) for idx in region_pos])


def layout_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    """两个布局的节点集合 Jaccard 系数 |A∩B| / |A∪B|。用于热度口径敏感性诊断（Z-11）。"""
    sa, sb = set(np.asarray(a).ravel().tolist()), set(np.asarray(b).ravel().tolist())
    u = sa | sb
    return float(len(sa & sb) / len(u)) if u else float("nan")


def frames_within_cap(xa: np.ndarray, cap: float = CAP_KPA) -> np.ndarray:
    """S3 专用：返回"该帧无任何 sensel 达到 cap"的布尔掩码（长度 N）。

    S3 的语义是"在未截断帧子集上重算 M2–M4"。一帧只要有一个 sensel 触顶，该帧的
    区域份额就可能被削顶改变，因此整帧剔除——**输入与目标必须用同一个掩码**，
    否则 x 与 y 不是同一批帧。此函数此前不存在：`VERSIONS["S3"]["drop_clipped_frames"]`
    在 run_pb 中从未被读取，S3 会静默退化为 S0（假敏感性）。R10 修正。
    """
    X = np.asarray(xa, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"frames_within_cap 需要 (n_sensel, N)，实得 {X.shape}")
    return np.max(X, axis=0) < cap


def coverage_stats(sel: np.ndarray, region_pos: list[np.ndarray]) -> dict:
    """O2：覆盖率摘要。rho_r = n_r / |A_r|，不涉及任何拟合。

    三个量分别对应三种"覆盖如何进入"的假设：
      rho_min     —— 最差区覆盖（"木桶"假设：损失由最欠覆盖的区决定）
      rho_mean    —— 平均覆盖（"总量"假设）
      n_uncovered —— 完全无节点的区数（"是否观测得到"这一硬门槛）
    """
    n = counts_per_region(sel, region_pos)
    size = np.array([len(r) for r in region_pos], dtype=float)
    rho = n / np.maximum(size, 1.0)
    return {
        "n_per_region": [int(v) for v in n],
        "rho": [float(v) for v in rho],
        "rho_min": float(rho.min()),
        "rho_mean": float(rho.mean()),
        "n_uncovered": int((n == 0).sum()),
    }



def layout_rand(rng: np.random.Generator, n_active: int, k: int = K_BUDGET) -> np.ndarray:
    return np.sort(rng.choice(n_active, size=k, replace=False))


# ---------------- 重建器（§6 T5–T7） ----------------
def fit_ridge(y: np.ndarray, x: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """y:(k,N) x:(361,N) -> (W:(361,k), b:(361,))"""
    k = y.shape[0]
    Y = np.hstack([y.T, np.ones((y.shape[1], 1))])          # (N,k+1)
    G = Y.T @ Y
    G.flat[:: k + 2] += alpha                                # 不惩罚截距
    B = Y.T @ x.T                                            # (k+1,361)
    Wb = np.linalg.solve(G, B)
    return Wb[:k, :].T, Wb[k, :]


def apply_ridge(y: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return W @ y + b[:, None]


def fit_pca(x: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """返回 (mean:(361,), components:(m,361))。"""
    mu = x.mean(axis=1, keepdims=True)
    Xc = x - mu
    # 用 SVD 于 (361,N) 的协方差的特征分解，N 很大，取经济路径
    C = (Xc @ Xc.T) / max(x.shape[1] - 1, 1)
    w, V = np.linalg.eigh(C)
    idx = np.argsort(-w)[:m]
    return mu.ravel(), V[:, idx].T

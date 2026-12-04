"""E7 分割器（**纯分割逻辑，不含任何拟合**）。

R16 设计的两条分割路线：

1. **活动级留出（主）**：21 个活动按帧数均衡分成 3 折（每折 7 个），
   测试活动**保持全长** ⇒ `CVaR` 的 `k = ceil(N/10)` 与 `TASKSPEC` 注册定义完全一致
   （`N ∈ [181, 2561]` ⇒ `k ∈ [19, 257]`，`CVAR_MIN_N=100` 永不触发）。
   另有留一活动（LOAO，21 折）作为预注册稳健性。

2. **时间块 60/40（辅）**：每条记录内 5 个连续块，测试块 {0,2,4}，
   校准块 {1,3}；5 个循环平移产生 5 个不同划分。
   注意：测试单元帧数变为 `0.6N`，`k` 随之变小（`N=181` 时 11 vs 19），
   **这是同一目标的另一个估计量，不是同一个数**，只允许做符号级稳健性。

本模块只做「哪些帧/活动属于哪一侧」的划分，不读数据、不建 Gram、不拟合任何模型。
真实数据上的 E7 需要 G5 扩权，本模块的 `--selftest` 只跑合成用例。
"""
from __future__ import annotations

import numpy as np

N_ACT = 21
N_FOLDS = 3
ACTS_PER_FOLD = N_ACT // N_FOLDS          # 7
BLOCKS = 5
TEST_BLOCKS = (0, 2, 4)                   # 60%
CALIB_BLOCKS = (1, 3)                     # 40%
CVAR_MIN_N = 100


# --------------------------------------------------------------------------
# 活动级留出
# --------------------------------------------------------------------------
def balanced_activity_folds(durations, n_folds: int = N_FOLDS) -> tuple:
    """把活动按总帧数做 LPT 均衡分配，返回 `n_folds` 个升序活动元组。

    `durations[j]` 是活动 `j`（0-based）在全库上的总帧数。只用帧数（形状层面的
    协变量），不使用任何结果量，因此可预注册。平局按活动索引升序打破。
    """
    d = np.asarray(durations, dtype=np.int64)
    n = d.size
    if n % n_folds:
        raise ValueError(f"活动数 {n} 不能被 {n_folds} 整除")
    cap = n // n_folds
    order = sorted(range(n), key=lambda j: (-int(d[j]), j))
    folds = [[] for _ in range(n_folds)]
    sums = [0] * n_folds
    for j in order:
        open_folds = [f for f in range(n_folds) if len(folds[f]) < cap]
        f = min(open_folds, key=lambda f: (sums[f], f))
        folds[f].append(j)
        sums[f] += int(d[j])
    return tuple(tuple(sorted(j + 1 for j in f)) for f in folds)


def loao_folds(n_act: int = N_ACT) -> tuple:
    """留一活动：21 折，每折只有 1 个测试活动。零划分自由度。"""
    return tuple((j + 1,) for j in range(n_act))


# --------------------------------------------------------------------------
# 时间块（辅助）
# --------------------------------------------------------------------------
def _block_edges(n: int, n_blocks: int = BLOCKS) -> np.ndarray:
    """等长块边界；末块吸收余数。返回长度 n_blocks+1 的边界数组。"""
    if n < n_blocks:
        raise ValueError(f"帧数 {n} < 块数 {n_blocks}")
    base = n // n_blocks
    edges = [i * base for i in range(n_blocks)] + [n]
    return np.asarray(edges, dtype=np.int64)


def block_split(n: int, shift: int = 0, n_blocks: int = BLOCKS,
                test_blocks=TEST_BLOCKS):
    """返回 `(test_idx, calib_idx)`，两者互补且并集为全部帧。

    先对帧序做循环平移 `shift`，再按位置切块，使 5 个 `shift` 给出 5 个不同划分。
    """
    if not (0 <= shift < n):
        raise ValueError("shift 必须落在 [0, n)")
    order = np.roll(np.arange(n, dtype=np.int64), -shift)
    e = _block_edges(n, n_blocks)
    test = np.zeros(n, dtype=bool)
    for b in test_blocks:
        test[order[e[b]:e[b + 1]]] = True
    return np.flatnonzero(test), np.flatnonzero(~test)


def block_shifts(n: int, n_shifts: int = 5) -> tuple:
    """预注册的 5 个平移量：`round(r * n / (5 * n_shifts))`。"""
    return tuple(sorted({int(round(r * n / (BLOCKS * n_shifts)))
                         for r in range(n_shifts)}))


# --------------------------------------------------------------------------
# 一致性检查（供设计期与执行期共用）
# --------------------------------------------------------------------------
def cvar_tail_size(n: int) -> int:
    """与 `protocol.tail_size` 同式，便于在不 import protocol 的场景下核对。"""
    return max(1, (int(n) + 9) // 10)


def check_full_length_cvar(n_min: int, n_max: int) -> dict:
    """活动级留出下的 k 区间；用于证明 `CVAR_MIN_N` 不触发。"""
    return {
        "n_range": [int(n_min), int(n_max)],
        "k_at_min_n": cvar_tail_size(n_min),
        "k_at_max_n": cvar_tail_size(n_max),
        "min_n_ge_cvar_min_n": bool(n_min >= CVAR_MIN_N),
    }


def check_block_cvar(n_min: int, share: float = 0.6) -> dict:
    """时间块辅助路线下的 k 区间；显式暴露它与注册定义的偏离。"""
    n_test_min = int(np.floor(n_min * share))
    return {
        "n_test_at_min_n": n_test_min,
        "k_at_min_n": cvar_tail_size(n_test_min),
        "k_full_record": cvar_tail_size(n_min),
        "k_ratio": round(cvar_tail_size(n_test_min) / cvar_tail_size(n_min), 4),
        "ge_cvar_min_n": bool(n_test_min >= CVAR_MIN_N),
        "note": "非 NaN 不等于同一定义：k 由 19 变 11，尾部更噪且更浅。",
    }


# --------------------------------------------------------------------------
# 合成自检
# --------------------------------------------------------------------------
def _selftest() -> int:
    fails = []
    total = [0]

    def chk(name, cond):
        total[0] += 1
        print(("PASS " if cond else "FAIL ") + name)
        if not cond:
            fails.append(name)

    # 用真实活动帧数（由 h5 形状只读得到）验证 LPT 的输出等于钉住的划分
    durations = [15864, 11352, 6735, 42044, 10328, 17013, 22463, 16478, 12842,
                 16541, 21479, 16775, 7889, 15149, 22477, 18050, 8342, 15723,
                 8971, 11962, 6270]
    folds = balanced_activity_folds(durations)
    chk("3 折各 7 个活动", [len(f) for f in folds] == [7, 7, 7])
    chk("并集恰为 1..21", sorted(sum((list(f) for f in folds), [])) == list(range(1, 22)))
    chk("互不相交", sum(len(f) for f in folds) == len(set(sum((list(f) for f in folds), []))))
    shares = [sum(durations[j - 1] for j in f) / sum(durations) for f in folds]
    chk("帧份额极差 < 2.5pp", max(shares) - min(shares) < 0.025)
    chk("确定性", balanced_activity_folds(durations) == folds)
    chk("LOAO 21 折且每折 1 个", len(loao_folds()) == 21 and all(len(f) == 1 for f in loao_folds()))

    # 时间块
    t, c = block_split(181, shift=0)
    chk("块划分互补且全覆盖", len(t) + len(c) == 181 and len(np.intersect1d(t, c)) == 0)
    chk("最短记录测试侧 >= CVAR_MIN_N", len(t) >= CVAR_MIN_N)
    chk("最短记录测试侧/全长 = 109/181", (len(t), 181) == (109, 181))
    parts = {tuple(block_split(181, s)[0].tolist()) for s in block_shifts(181)}
    chk("5 个平移给出 5 个不同划分", len(parts) == 5)
    chk("平移后仍互补", all(len(a) + len(b) == 181 for a, b in
                          (block_split(181, s) for s in block_shifts(181))))

    # k 的一致性
    full = check_full_length_cvar(181, 2561)
    chk("活动级留出 k 下界 19", full["k_at_min_n"] == 19)
    chk("活动级留出不触发 CVAR_MIN_N", full["min_n_ge_cvar_min_n"])
    blk = check_block_cvar(181)
    chk("时间块 k 由 19 降为 11", (blk["k_at_min_n"], blk["k_full_record"]) == (11, 19))

    print(f"\n{len(fails)} failed / {total[0]} checks")
    return 0 if not fails else 1


if __name__ == "__main__":
    import sys
    sys.exit(_selftest())

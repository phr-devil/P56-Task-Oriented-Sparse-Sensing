"""E7 分割器的合成单测（不读真实数据，不拟合任何模型）。

锁定 R16 设计的三条硬约束：
1. 活动级留出必须全长评估 —— `k` 与 `TASKSPEC` 注册定义一致（`CVAR_MIN_N` 不触发）；
2. 时间块辅助必须显式承认 `k` 变小（同一目标的另一个估计量）；
3. 划分必须互补、无重叠、确定性、且 5 个平移互不相同。
"""
import numpy as np
import pytest

import e7_split as E

# 真实活动总帧数（h5 形状只读所得），用于钉住折划分
DUR = [15864, 11352, 6735, 42044, 10328, 17013, 22463, 16478, 12842, 16541,
       21479, 16775, 7889, 15149, 22477, 18050, 8342, 15723, 8971, 11962, 6270]


def test_pinned_folds_match_rule():
    assert E.balanced_activity_folds(DUR) == (
        (1, 2, 3, 4, 9, 12, 21),
        (6, 8, 14, 15, 16, 17, 19),
        (5, 7, 10, 11, 13, 18, 20),
    )


def test_folds_partition_all_activities():
    folds = E.balanced_activity_folds(DUR)
    flat = [a for f in folds for a in f]
    assert sorted(flat) == list(range(1, 22))
    assert len(flat) == len(set(flat))
    assert all(len(f) == 7 for f in folds)


def test_fold_frame_shares_balanced():
    folds = E.balanced_activity_folds(DUR)
    shares = [sum(DUR[j - 1] for j in f) / sum(DUR) for f in folds]
    assert max(shares) - min(shares) < 0.025


def test_fold_rule_is_deterministic():
    assert E.balanced_activity_folds(DUR) == E.balanced_activity_folds(list(DUR))


def test_loao_covers_every_activity_exactly_once():
    folds = E.loao_folds()
    assert len(folds) == 21
    assert [f[0] for f in folds] == list(range(1, 22))
    assert all(len(f) == 1 for f in folds)


def test_activity_holdout_never_triggers_cvar_min_n():
    """主设计的关键性质：测试活动保持全长，k 由 ceil(N/10) 决定且 >= 19。"""
    info = E.check_full_length_cvar(181, 2561)
    assert info["min_n_ge_cvar_min_n"] is True
    assert info["k_at_min_n"] == 19
    assert info["k_at_min_n"] >= 10          # protocol 声称的 k>=10 保证


def test_block_split_is_complementary_and_total():
    t, c = E.block_split(181, shift=0)
    assert len(t) + len(c) == 181
    assert len(np.intersect1d(t, c)) == 0
    assert sorted(np.concatenate([t, c]).tolist()) == list(range(181))


def test_block_split_keeps_min_record_above_cvar_min_n():
    for n in (181, 197, 261, 2561):
        t, _ = E.block_split(n, shift=0)
        assert len(t) >= E.CVAR_MIN_N


def test_block_split_shifts_are_distinct():
    parts = {tuple(E.block_split(181, s)[0].tolist()) for s in E.block_shifts(181)}
    assert len(parts) == 5


def test_block_split_documents_k_change():
    """辅助路线的 k 由 19 降到 11 —— 这不是同一个数值，必须显式暴露。"""
    info = E.check_block_cvar(181)
    assert info["k_full_record"] == 19
    assert info["k_at_min_n"] == 11
    assert info["ge_cvar_min_n"] is True
    assert "k" in info["note"]


def test_short_record_raises():
    with pytest.raises(ValueError):
        E.block_split(4, n_blocks=5)
    with pytest.raises(ValueError):
        E.block_split(181, shift=181)

"""P-B 最小单元测试（合成数据，不触碰真实数据集，不涉及任何拟合）

运行：
    python -m unittest discover -s p_b/tests -v
或：
    python p_b/tests/test_protocol.py

覆盖重点（对应 R6 的两项科学修正）：
  - CVaR 严格序位尾部：零误差、并列值、整数 k、最小样本量
  - 旧阈值法的偏差被显式量化（证明该修正不是形式主义）
  - 布局覆盖统计与 freq_matched 的"同 n_r"性质
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import protocol as P  # noqa: E402


class TestTailSize(unittest.TestCase):
    """k = ceil(n/10)，必须用整数运算，不能被浮点误差带偏。"""

    def test_exact_tenth(self):
        self.assertEqual(P.tail_size(100), 10)
        self.assertEqual(P.tail_size(1000), 100)

    def test_rounds_up(self):
        self.assertEqual(P.tail_size(101), 11)
        self.assertEqual(P.tail_size(110), 11)
        self.assertEqual(P.tail_size(99), 10)

    def test_never_zero(self):
        self.assertEqual(P.tail_size(1), 1)
        self.assertEqual(P.tail_size(9), 1)

    def test_no_float_overshoot(self):
        # 0.1*100 == 10.000000000000002，用 np.ceil 会得到 11；整数运算必须给 10
        self.assertEqual(P.tail_size(100), int(100 * P.CVAR_TAIL_NUM / P.CVAR_TAIL_DEN))
        self.assertLessEqual(P.tail_size(100), 10)


class TestCVaRTail(unittest.TestCase):
    def test_min_samples(self):
        n = P.CVAR_MIN_N
        self.assertTrue(np.isnan(P.cvar_tail(np.zeros(n - 1))))
        self.assertFalse(np.isnan(P.cvar_tail(np.zeros(n))))

    def test_all_zero_gives_zero_not_nan(self):
        """误差恒为 0 是完美结果，不是缺失值。"""
        self.assertEqual(P.cvar_tail(np.zeros(500)), 0.0)

    def test_known_sequence(self):
        x = np.arange(1, 101, dtype=float)          # n=100, k=10
        self.assertAlmostEqual(P.cvar_tail(x), np.mean(np.arange(91, 101)), places=12)

    def test_zero_dominated_tie_not_diluted(self):
        """95 个 0 + 5 个大值：真正的最差 10%（10 个样本）应含 5 个大值 + 5 个 0。"""
        x = np.concatenate([np.zeros(95), np.array([1.0] * 5)])
        got = P.cvar_tail(x)                        # k=10 → (5*1 + 5*0)/10
        self.assertAlmostEqual(got, 0.5, places=12)
        # 旧阈值法：quantile(.90)=0 → 纳入全部 100 个 → 0.05，低估 10 倍
        legacy = P.cvar_quantile_threshold_DEPRECATED(x)
        self.assertAlmostEqual(legacy, 0.05, places=12)
        self.assertGreater(got, legacy * 5)

    def test_plateau_ties_are_rank_based(self):
        """并列值不改变结果：按名次取 k 个，同值互换不影响均值。"""
        x = np.concatenate([np.ones(95), np.full(5, 2.0)])
        self.assertAlmostEqual(P.cvar_tail(x), (5 * 2.0 + 5 * 1.0) / 10, places=12)

    def test_all_equal(self):
        self.assertAlmostEqual(P.cvar_tail(np.full(200, 3.0)), 3.0, places=12)

    def test_permutation_invariance(self):
        rng = np.random.default_rng(0)
        x = rng.random(997)
        base = P.cvar_tail(x)
        for _ in range(5):
            self.assertAlmostEqual(P.cvar_tail(rng.permutation(x)), base, places=12)

    def test_dominates_max_and_mean(self):
        rng = np.random.default_rng(1)
        x = rng.random(1000)
        c = P.cvar_tail(x)
        self.assertGreaterEqual(c, x.mean())
        self.assertLessEqual(c, x.max())

    def test_nan_and_inf_are_dropped_before_counting(self):
        x = np.concatenate([np.arange(1, 101, dtype=float), [np.nan, np.inf]])
        self.assertAlmostEqual(P.cvar_tail(x), np.mean(np.arange(91, 101)), places=12)

    def test_insufficient_after_drop(self):
        x = np.concatenate([np.arange(50, dtype=float), np.full(60, np.nan)])
        self.assertTrue(np.isnan(P.cvar_tail(x)))


class TestRegionShares(unittest.TestCase):
    def setUp(self):
        self.region_pos = [np.array([0, 1]), np.array([2]), np.array([3, 4, 5])]

    def test_sums_to_one(self):
        xa = np.array([[1.0, 2.0], [3.0, 0.0], [0.0, 1.0],
                       [1.0, 1.0], [1.0, 2.0], [2.0, 1.0]])
        cs = P.region_shares(xa, self.region_pos)
        np.testing.assert_allclose(cs.sum(axis=0), np.ones(2), atol=1e-12)

    def test_zero_frame_is_nan(self):
        xa = np.zeros((6, 2))
        cs = P.region_shares(xa, self.region_pos)
        self.assertTrue(np.isnan(cs).all())

    def test_negative_values_clipped(self):
        """岭回归可输出负值；负压强不得反向计入区域份额。"""
        xa = np.array([[1.0], [-5.0], [0.0], [0.0], [0.0], [0.0]])
        cs = P.region_shares(xa, self.region_pos)
        # 区0 只剩 1.0（-5 被截断），区1=0，区2=0
        self.assertAlmostEqual(cs[0, 0], 1.0, places=12)
        self.assertAlmostEqual(cs[1, 0], 0.0, places=12)

    def test_all_negative_is_zero_mass(self):
        xa = -np.ones((6, 1))
        self.assertTrue(np.isnan(P.region_shares(xa, self.region_pos)).all())

    def test_pred_zero_mass_not_uniform_filled(self):
        """Z-7：零质量预测读作 ĈS≡0，**不得**用均匀分布填充。

        均匀填充会掩盖完全漏检：真值本身接近均匀时，均匀填充的误差接近 0，
        于是一次彻底的失败反而得分接近满分。
        """
        cs, zm = P.region_shares_pred(-np.ones((6, 3)), self.region_pos)
        self.assertTrue(zm.all())
        self.assertEqual(float(np.abs(cs).max()), 0.0)
        self.assertEqual(cs.shape[1], 3)

    def test_zero_mass_loss_equals_truth_share(self):
        """Z-7 的实质：失败帧上 ℓ_r = CS_r，Σ_r ℓ_r = 1，与真值集中度无关地恒定。"""
        cs_t = np.array([0.85, 0.10, 0.05])[:, None]        # 三个区域，和为 1
        cs_h, zm = P.region_shares_pred(-np.ones((6, 1)), self.region_pos)
        self.assertTrue(zm.all())
        loss = np.abs(cs_h - cs_t)[:, 0]
        np.testing.assert_allclose(loss, cs_t[:, 0], atol=1e-15)
        self.assertAlmostEqual(float(loss.sum()), 1.0, places=12)

    def test_uniform_fill_would_mask_total_failure(self):
        """反例锁定：真值恰好均匀时，均匀填充的 L1 = 0（满分），零填充 = 1（总失败）。"""
        n_reg = len(self.region_pos)
        cs_t = np.full((n_reg, 1), 1.0 / n_reg)
        cs_h, zm = P.region_shares_pred(-np.ones((6, 1)), self.region_pos)
        zf = float(np.abs(cs_h[:, 0] - cs_t[:, 0]).sum())
        uf = float(np.abs(np.full(n_reg, 1.0 / n_reg) - cs_t[:, 0]).sum())
        self.assertAlmostEqual(uf, 0.0, places=12)      # 旧行为：完全失败 → 零误差
        self.assertAlmostEqual(zf, 1.0, places=12)      # 新行为：完全失败 → 满额代价
        self.assertGreater(zf, uf)

    def test_pred_normal_frames_not_counted(self):
        rng = np.random.default_rng(3)
        cs, zm = P.region_shares_pred(rng.random((6, 5)), self.region_pos)
        self.assertFalse(zm.any())
        np.testing.assert_allclose(cs.sum(axis=0), np.ones(5), atol=1e-12)

    def test_zero_mass_rate(self):
        self.assertAlmostEqual(P.zero_mass_rate(np.array([True, False, False])), 1 / 3, places=12)
        self.assertTrue(np.isnan(P.zero_mass_rate(np.zeros(0, dtype=bool))))
        self.assertEqual(P.zero_mass_rate(np.array([True, True])), 1.0)


class TestCVaRPopulation(unittest.TestCase):
    """Z-8：ACTIVITY_EQUAL（主）与 FRAME_POOLED（敏感性）指向不同目标，不得互换。"""

    def test_population_constants(self):
        self.assertEqual(P.CVAR_POPULATION_PRIMARY, "ACTIVITY_EQUAL")
        self.assertEqual(P.CVAR_POPULATION_SENSITIVITY, "FRAME_POOLED")

    def test_long_activity_does_not_dominate_primary(self):
        """一个长而差的活动 + 一个短而好的活动。

        POOLED 被长活动吞掉（≈0.8+），ACTIVITY_EQUAL 落在两者中间（≈0.5）。
        这正是选择 ACT-EQ 作为主定义的实质理由：时长是录制协议产物，不是任务重要性。
        """
        bad = np.full((2, 1000), 0.9)      # 长活动，误差大
        good = np.full((2, 100), 0.0)      # 短活动，误差 0
        acteq = P.cvar_region_activity({0: bad, 1: good})["primary"]
        pooled = P.cvar_pooled(np.hstack([bad, good]))["primary"]
        self.assertAlmostEqual(acteq, 0.45, places=12)
        self.assertGreater(pooled, 0.8)
        self.assertGreater(pooled - acteq, 0.3)

    def test_activity_equal_is_mean_of_activity_cvars(self):
        a = np.full((3, 200), 0.2)
        b = np.full((3, 200), 0.6)
        out = P.cvar_region_activity({7: a, 9: b})
        self.assertAlmostEqual(out["primary"], 0.4, places=12)
        self.assertAlmostEqual(out["per_activity"][7], 0.2, places=12)
        self.assertAlmostEqual(out["per_activity"][9], 0.6, places=12)
        np.testing.assert_allclose(out["per_region"], [0.4, 0.4, 0.4], atol=1e-12)

    def test_short_activity_dropped_not_zeroed(self):
        """样本不足的活动返回 NaN 并被剔除，**不得**当作 0 计入平均。"""
        short = np.full((1, P.CVAR_MIN_N - 1), 0.0)
        good = np.full((1, 500), 0.8)
        out = P.cvar_region_activity({0: short, 1: good})
        self.assertAlmostEqual(out["primary"], 0.8, places=12)
        self.assertIsNone(out["per_activity"][0])

    def test_pooled_uses_all_frames(self):
        x = np.hstack([np.full((1, 900), 0.0), np.full((1, 100), 1.0)])   # 10% 为 1
        self.assertAlmostEqual(P.cvar_pooled(x)["primary"], 1.0, places=12)

    def test_no_universal_ordering_counterexample(self):
        """R8/Z-10 最小反例：POOLED 与 ACT-EQ **没有**普遍大小关系。

        全部为单区（1 维），故 CVaR 就是尾部均值，排除区域结构的干扰。尾部 k = ceil(n/10)。

          (a) 稀释：短而差 100 帧全 1.0 + 长而好 5000 帧全 0
              → ACT-EQ = 0.5，POOLED = 100/510 ≈ 0.196  ⇒ POOLED < ACT-EQ
          (b) 独占：长而差 900 帧全 1.0 + 短而好 100 帧全 0
              → ACT-EQ = 0.5，POOLED = 1.0            ⇒ POOLED > ACT-EQ
          (c) 等长（200/200）**也不保证相等**：ACT-EQ = 0.5，POOLED = 1.0

        R7 的 "POOLED ≥ ACT-EQ 恒成立，且与帧数是否相等无关" 由 (a) 直接推翻。
        """
        bad_short, good_long = np.full((1, 100), 1.0), np.zeros((1, 5000))
        acteq_a = P.cvar_region_activity({0: bad_short, 1: good_long})["primary"]
        pooled_a = P.cvar_pooled(np.hstack([bad_short, good_long]))["primary"]
        self.assertAlmostEqual(acteq_a, 0.5, places=12)
        self.assertAlmostEqual(pooled_a, 100.0 / 510.0, places=12)
        self.assertLess(pooled_a, acteq_a)

        bad_long, good_short = np.full((1, 900), 1.0), np.zeros((1, 100))
        acteq_b = P.cvar_region_activity({0: bad_long, 1: good_short})["primary"]
        pooled_b = P.cvar_pooled(np.hstack([bad_long, good_short]))["primary"]
        self.assertAlmostEqual(acteq_b, 0.5, places=12)
        self.assertAlmostEqual(pooled_b, 1.0, places=12)
        self.assertGreater(pooled_b, acteq_b)

        zero, one = np.zeros((1, 200)), np.ones((1, 200))
        acteq_c = P.cvar_region_activity({0: zero, 1: one})["primary"]
        pooled_c = P.cvar_pooled(np.hstack([zero, one]))["primary"]
        self.assertAlmostEqual(acteq_c, 0.5, places=12)
        self.assertAlmostEqual(pooled_c, 1.0, places=12)   # 等长也不相等

    def test_empty(self):
        self.assertTrue(np.isnan(P.cvar_region_activity({})["primary"]))



class TestHotness(unittest.TestCase):
    """Z-11：布局热度必须与评价目标（ACT-EQ）一致，且不使用测试受试者的任何量。"""

    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_activity_equal_does_not_let_long_recording_dominate(self):
        long_rec = np.zeros((10, 1000)); long_rec[0, :] = 1.0
        short_rec = np.zeros((10, 100)); short_rec[1, :] = 1.0
        h = P.train_hotness([long_rec, short_rec], mode=P.HOTNESS_PRIMARY, normalize=False)
        self.assertAlmostEqual(h[0], 0.5, places=12)
        self.assertAlmostEqual(h[1], 0.5, places=12)
        f = P.train_hotness([long_rec, short_rec], mode=P.HOTNESS_SENSITIVITY, normalize=False)
        self.assertAlmostEqual(f[0], 1000 / 1100, places=12)
        self.assertAlmostEqual(f[1], 100 / 1100, places=12)

    def test_frame_mode_equals_legacy_train_scores(self):
        """敏感性口径必须与旧 `train_scores` 数值一致（求和次序不同，容差 1e-12）。"""
        cells = [self.rng.random((5, 37)), self.rng.random((5, 91))]
        legacy = P.train_scores([np.hstack(cells)])
        new = P.train_hotness(cells, mode=P.HOTNESS_SENSITIVITY, normalize=False)
        np.testing.assert_allclose(new, legacy, rtol=1e-12, atol=0)

    def test_concatenating_cells_destroys_activity_weighting(self):
        """把一条受试者的 21 个活动拼成矩阵后喂进来，ACT-EQ 会静默退化为帧加权。"""
        long_rec = np.zeros((6, 1000)); long_rec[0, :] = 1.0
        short_rec = np.zeros((6, 100)); short_rec[1, :] = 1.0
        by_cell = P.train_hotness([long_rec, short_rec], mode=P.HOTNESS_PRIMARY, normalize=False)
        by_concat = P.train_hotness([np.hstack([long_rec, short_rec])],
                                    mode=P.HOTNESS_PRIMARY, normalize=False)
        self.assertAlmostEqual(by_cell[0], 0.5, places=12)
        self.assertGreater(by_concat[0], 0.9)      # 已退化成 1000/1100

    def test_normalization_is_mean_one_and_rank_preserving(self):
        cells = [self.rng.random((9, 50)), self.rng.random((9, 20))]
        raw = P.train_hotness(cells, normalize=False)
        norm = P.train_hotness(cells, normalize=True)
        self.assertAlmostEqual(float(norm.mean()), 1.0, places=12)
        np.testing.assert_array_equal(np.argsort(-raw), np.argsort(-norm))

    def test_normalization_does_not_change_layouts(self):
        """归一化只是正数缩放，三种布局都必须不变（否则它不是"表示"而是"设计"）。"""
        region_pos = [np.arange(0, 4), np.arange(4, 10), np.arange(10, 20)]
        raw = self.rng.random(20) + 1e-6
        norm = raw / raw.mean()
        for score in (raw, norm):
            freq = P.layout_freq(score, k=9)
            nvec = P.counts_per_region(freq, region_pos)
            out = (P.layout_region1(score, region_pos), freq,
                   P.layout_freq_matched(score, region_pos, nvec))
            if score is raw:
                ref = out
            else:
                for u, v in zip(ref, out):
                    np.testing.assert_array_equal(u, v)

    def test_empty(self):
        self.assertEqual(P.train_hotness([]).size, 0)


class TestCoverage(unittest.TestCase):
    def setUp(self):
        self.region_pos = [np.arange(0, 4), np.arange(4, 10), np.arange(10, 20)]

    def test_rho_and_uncovered(self):
        sel = np.array([0, 1, 4, 10, 11, 12, 13, 14])   # 区0:2/4, 区1:1/6, 区2:5/10
        st = P.coverage_stats(sel, self.region_pos)
        self.assertEqual(st["n_per_region"], [2, 1, 5])
        np.testing.assert_allclose(st["rho"], [0.5, 1 / 6, 0.5], atol=1e-12)
        self.assertAlmostEqual(st["rho_min"], 1 / 6, places=12)
        self.assertAlmostEqual(st["rho_mean"], (0.5 + 1 / 6 + 0.5) / 3, places=12)
        self.assertEqual(st["n_uncovered"], 0)

    def test_uncovered_counted(self):
        st = P.coverage_stats(np.array([0, 1, 4]), self.region_pos)
        self.assertEqual(st["n_uncovered"], 1)


class TestFreqMatched(unittest.TestCase):
    """O1 核心性质：节点数向量与 freq 完全相同，仅区内位置不同。"""

    def setUp(self):
        self.region_pos = [np.arange(0, 4), np.arange(4, 10), np.arange(10, 20)]
        rng = np.random.default_rng(42)
        self.score = rng.random(20)

    def test_same_counts_per_region(self):
        freq = P.layout_freq(self.score, k=9)
        nvec = P.counts_per_region(freq, self.region_pos)
        matched = P.layout_freq_matched(self.score, self.region_pos, nvec)
        np.testing.assert_array_equal(P.counts_per_region(matched, self.region_pos), nvec)

    def test_rho_identical(self):
        freq = P.layout_freq(self.score, k=9)
        nvec = P.counts_per_region(freq, self.region_pos)
        matched = P.layout_freq_matched(self.score, self.region_pos, nvec)
        a = P.coverage_stats(freq, self.region_pos)["rho"]
        b = P.coverage_stats(matched, self.region_pos)["rho"]
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_positions_differ(self):
        """若两臂选点完全一致，则该臂不提供任何额外信息，测试应失败。"""
        freq = P.layout_freq(self.score, k=9)
        nvec = P.counts_per_region(freq, self.region_pos)
        matched = P.layout_freq_matched(self.score, self.region_pos, nvec)
        self.assertFalse(np.array_equal(np.sort(freq), np.sort(matched)))

    def test_selection_size_is_budget(self):
        freq = P.layout_freq(self.score, k=9)
        nvec = P.counts_per_region(freq, self.region_pos)
        matched = P.layout_freq_matched(self.score, self.region_pos, nvec)
        self.assertEqual(len(matched), 9)

    def test_infeasible_request_is_clamped_not_silently_short(self):
        """请求 9 个但区内仅 6 个：应取满 6 个，而不是因负索引只取 3 个。

        R6 静态检查在此处发现原实现的真实缺陷（order[len(order)-want:] 负索引），
        该缺陷位于一条从未运行过的代码路径上。
        """
        nvec = np.array([0, 9, 0])
        matched = P.layout_freq_matched(self.score, self.region_pos, nvec)
        self.assertEqual(len(matched), 6)
        self.assertTrue(set(matched.tolist()) <= set(self.region_pos[1].tolist()))
        st = P.coverage_stats(matched, self.region_pos)
        self.assertEqual(st["n_uncovered"], 2)


class TestKeyMiss(unittest.TestCase):
    def test_all_missed(self):
        cs_t = np.full((1, 200), 0.2)
        cs_h = np.full((1, 200), 0.0)
        self.assertAlmostEqual(P.key_miss(cs_t, cs_h, np.array([True]))[0], 1.0)

    def test_no_miss(self):
        cs_t = np.full((1, 200), 0.2)
        self.assertAlmostEqual(P.key_miss(cs_t, cs_h := cs_t.copy(), np.array([True]))[0], 0.0)

    def test_too_few_key_frames_is_nan(self):
        cs_t = np.full((1, 200), 0.0)
        cs_t[0, :5] = 0.2                          # 仅 5 个关键帧 < 10
        self.assertTrue(np.isnan(P.key_miss(cs_t, np.zeros_like(cs_t), np.array([True]))[0]))


class TestS3FrameFilter(unittest.TestCase):
    """S3 的帧级去截断（R10 修正）。

    修正前 `VERSIONS["S3"]["drop_clipped_frames"]` 从未被 run_pb 读取，S3 静默等于 S0，
    等于报告了一个不存在的敏感性分析。这些测试锁定"掩码真的会剔除触顶帧"。
    """

    def test_all_below_cap_keeps_every_frame(self):
        x = np.full((4, 10), 100.0)
        self.assertTrue(P.frames_within_cap(x).all())

    def test_single_clipped_sensel_drops_whole_frame(self):
        x = np.full((4, 10), 100.0)
        x[2, 7] = P.CAP_KPA                       # 恰好触顶
        m = P.frames_within_cap(x)
        self.assertFalse(m[7])
        self.assertEqual(int((~m).sum()), 1)

    def test_above_cap_also_dropped(self):
        x = np.full((4, 5), 100.0)
        x[0, 0] = P.CAP_KPA + 1e-9                # 未截断版本（S1 数据）也可能超过 cap
        self.assertFalse(P.frames_within_cap(x)[0])

    def test_mask_matches_manual_max(self):
        rng = np.random.default_rng(11)
        x = rng.random((7, 50)) * P.CAP_KPA
        np.testing.assert_array_equal(P.frames_within_cap(x),
                                      np.max(x, axis=0) < P.CAP_KPA)

    def test_rejects_wrong_rank(self):
        with self.assertRaises(ValueError):
            P.frames_within_cap(np.zeros(10))

    def test_only_s3_enables_frame_filter(self):
        """三个版本不得意外打开该开关——否则 S0 主分析会被悄悄改掉。"""
        on = [k for k, v in P.VERSIONS.items() if v["drop_clipped_frames"]]
        self.assertEqual(on, ["S3"])
        self.assertTrue(P.VERSIONS["S0"]["cap"] and not P.VERSIONS["S1"]["cap"])
        self.assertTrue(P.VERSIONS["S2"]["drop_full_clipped"])
        self.assertEqual(P.FULLY_CLIPPED_RECORD, (14, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)

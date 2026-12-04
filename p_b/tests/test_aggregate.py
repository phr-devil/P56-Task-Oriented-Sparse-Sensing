"""聚合层测试（Z-7 零质量语义 / Z-8 统计总体 / Z-11 布局热度）——合成记录，不读数据、不拟合

测试 `run_pb.aggregate_subject` 与 `run_pb.fold_hotness` 的**集成行为**，而不是单个算子：
  - 活动等权（主）与帧池化（敏感性）在长短活动不均时给出不同答案，且**方向不固定**（Z-10）；
  - `M3` 必须与 `M4a` 同总体（否则两个主指标互相矛盾）；
  - 零质量帧按 ZF 计入损失，且 `ZFR` 独立可读；
  - 折内布局由 ACT-EQ 记录等权热度决定，帧加权只作布局层诊断（Z-11）。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import run_pb  # noqa: E402
import protocol as P  # noqa: E402

NREG = 2


def rec(activity: int, cs_t: np.ndarray, cs_h: np.ndarray):
    """构造一条最小可用记录；loss 由份额差直接导出（与协议定义一致）。"""
    loss = np.abs(cs_h - cs_t)
    zero = (cs_h.sum(axis=0) == 0)
    return {"activity": activity, "loss": loss, "cs_t": cs_t, "cs_h": cs_h,
            "zero": zero, "sse": 0.0, "n_scalar": float(loss.size),
            "n_frames": int(loss.shape[1]), "n_frames_raw": int(loss.shape[1]),
            "n_zero_mass_pred": int(zero.sum()), "M2_rec": float(loss.mean())}


def build(per_act_lengths, per_act_miss):
    """per_act_miss[j]=True → 该活动完全不命中（cs_h=0），False → 完全命中。"""
    recs = []
    for j, n in enumerate(per_act_lengths):
        cs_t = np.full((NREG, n), 0.5)
        cs_h = np.zeros((NREG, n)) if per_act_miss[j] else np.full((NREG, n), 0.5)
        recs.append(rec(j, cs_t, cs_h))
    return recs


class TestPopulationIntegration(unittest.TestCase):
    def test_activity_equal_vs_pooled_differs(self):
        """900 帧命中 + 100 帧全漏：活动等权 0.25，帧池化 0.5。"""
        out = run_pb.aggregate_subject(build([900, 100], [False, True]), p95_train=1.0)
        self.assertAlmostEqual(out["M4a"], 0.25, places=12)        # (0 + 0.5)/2
        self.assertAlmostEqual(out["M4a_pool"], 0.5, places=12)    # 尾部 100 帧全来自坏活动
        self.assertGreater(out["M4a_pool"], out["M4a"])

    def test_m3_uses_same_population_as_m4a(self):
        """M3 若不与 M4a 同总体，两个主指标会互相矛盾。"""
        out = run_pb.aggregate_subject(build([900, 100], [False, True]), p95_train=1.0)
        self.assertAlmostEqual(out["M3"], 0.5, places=12)          # 活动等权
        self.assertAlmostEqual(out["M3_pool"], 0.1, places=12)     # 帧池化
        self.assertGreater(out["M3"], out["M3_pool"])

    def test_no_universal_ordering_between_populations(self):
        """R8/Z-10：POOLED 与 ACT-EQ **没有**普遍大小关系，两个方向都可实现。

        R7 曾断言 "POOLED ≥ ACT-EQ 恒成立"；该断言已撤回。机制是：POOLED 把各活动按
        **帧数**混合后取尾部，长度份额远小于尾部份额的差活动会被稀释。

          - 长而差（900/1000 帧漏检）→ 差活动独占尾部 ⇒ POOLED > ACT-EQ
          - 短而差（100/5100 帧漏检）→ 被长活动稀释   ⇒ POOLED < ACT-EQ
        """
        long_bad = run_pb.aggregate_subject(build([100, 900], [False, True]), p95_train=1.0)
        self.assertAlmostEqual(long_bad["M4a"], 0.25, places=12)
        self.assertAlmostEqual(long_bad["M4a_pool"], 0.5, places=12)
        self.assertGreater(long_bad["M4a_pool"], long_bad["M4a"])

        short_bad = run_pb.aggregate_subject(build([5000, 100], [False, True]), p95_train=1.0)
        self.assertAlmostEqual(short_bad["M4a"], 0.25, places=12)
        self.assertAlmostEqual(short_bad["M4a_pool"], 50 / 510, places=12)   # 被稀释
        self.assertLess(short_bad["M4a_pool"], short_bad["M4a"])

    def test_identical_distributions_agree(self):
        """各活动分布完全相同时两口径才相等（用作上一条的对照）。"""
        out = run_pb.aggregate_subject(build([200, 300], [True, True]), p95_train=1.0)
        self.assertAlmostEqual(out["M4a"], out["M4a_pool"], places=12)

    def test_per_activity_breakdown_persisted(self):
        out = run_pb.aggregate_subject(build([900, 100], [False, True]), p95_train=1.0)
        self.assertAlmostEqual(out["per_activity_M4a"][0], 0.0, places=12)
        self.assertAlmostEqual(out["per_activity_M4a"][1], 0.5, places=12)
        self.assertEqual(out["n_act_valid"], 2)


class TestZeroMassIntegration(unittest.TestCase):
    def test_zfr_and_cond(self):
        """一条活动含 20 个零质量帧：ZFR 可读，cond 版剔除这些帧。"""
        n = 200
        cs_t = np.full((NREG, n), 0.5)
        cs_h = np.zeros((NREG, n))              # 全部零质量
        cs_h[:, :180] = 0.5                    # 前 180 帧正常
        out = run_pb.aggregate_subject([rec(0, cs_t, cs_h)], p95_train=1.0)
        self.assertAlmostEqual(out["ZFR"], 20 / 200, places=12)
        self.assertEqual(out["n_zero_mass_pred"], 20)
        # 条件版只看正常帧 → 误差 0；主版必须包含失败帧的代价
        self.assertAlmostEqual(out["M4a_cond"], 0.0, places=12)
        self.assertGreater(out["M4a"], 0.4)     # 失败帧 ℓ=CS=0.5，占 10% 尾部

    def test_cond_excludes_all_failed_activity_and_says_so(self):
        """整条活动全失败时 cond 版会把它丢掉 —— 必须计数，否则 cond 版被乐观化。

        这正是 `M4a_cond` 不得单独主张、必须与 `ZFR` 联读的原因：丢掉最坏的活动后，
        cond 值可以低到 0，而主指标 `M4a` 仍是 0.25。
        """
        out = run_pb.aggregate_subject(build([200, 200], [False, True]), p95_train=1.0)
        self.assertAlmostEqual(out["M4a_cond"], 0.0, places=12)
        self.assertEqual(out["n_act_dropped_cond"], 1)
        self.assertAlmostEqual(out["M4a"], 0.25, places=12)
        self.assertGreater(out["M4a"], out["M4a_cond"])


class TestFoldHotness(unittest.TestCase):
    """Z-11：折内布局必须由 ACT-EQ 记录等权热度决定，帧加权仅作诊断。"""

    REGION_POS = None

    def _case(self):
        n = 20
        prof = 0.30 - 0.01 * np.arange(n)          # 递减背景，保证名次确定
        long_rec = np.tile(prof[:, None], (1, 1000)); long_rec[1, :] = 1.0
        short_rec = np.tile(prof[:, None], (1, 100)); short_rec[0, :] = 1.0
        region_pos = [np.arange(0, 4), np.arange(4, 10), np.arange(10, 20)]
        arms = ("region1", "freq", "freq_matched")
        return [long_rec, short_rec], region_pos, arms

    def test_activity_equal_and_frame_weighted_pick_different_nodes(self):
        cells, region_pos, arms = self._case()
        _, lay, lay_fw, diag = run_pb.fold_hotness(cells, region_pos, arms)
        # 区 0 的 argmax：短记录（活动等权下与长记录等权）选 0 号；帧加权被长记录拉走选 1 号
        self.assertEqual(int(lay["region1"][0]), 0)
        self.assertEqual(int(lay_fw["region1"][0]), 1)
        self.assertEqual(diag["primary"], "ACTIVITY_EQUAL")
        self.assertEqual(diag["sensitivity"], "FRAME_WEIGHTED")
        self.assertTrue(0.0 <= diag["min_jaccard"] <= 1.0)
        self.assertIn(diag["status"], ("HOTNESS_ROBUST", "HOTNESS_SENSITIVE_PENDING_RUN"))

    def test_matched_arm_shares_counts_within_each_scoring_mode(self):
        cells, region_pos, arms = self._case()
        _, lay, lay_fw, _ = run_pb.fold_hotness(cells, region_pos, arms)
        for group in (lay, lay_fw):
            np.testing.assert_array_equal(P.counts_per_region(group["freq"], region_pos),
                                          P.counts_per_region(group["freq_matched"], region_pos))

    def test_identical_recordings_are_hotness_robust(self):
        """两条记录分布相同时两种热度口径给出同一布局 → Jaccard = 1（口径无关基线）。"""
        n = 20
        prof = 0.30 - 0.01 * np.arange(n)
        a = np.tile(prof[:, None], (1, 400)); a[0, :] = 1.0
        b = np.tile(prof[:, None], (1, 900)); b[0, :] = 1.0
        region_pos = [np.arange(0, 4), np.arange(4, 10), np.arange(10, 20)]
        _, _, _, diag = run_pb.fold_hotness([a, b], region_pos, ("region1", "freq", "freq_matched"))
        self.assertAlmostEqual(diag["min_jaccard"], 1.0, places=12)
        self.assertEqual(diag["status"], "HOTNESS_ROBUST")


class TestRidgeFitMemoization(unittest.TestCase):
    """R12：把常数选择从逐记录循环里提出来，必须**逐位相同**，否则不是记忆化而是换了模型。

    动机：`y_tr` 只依赖折（`x_tr`）与臂（`sel`），与测试记录无关。原实现对每条测试记录
    重跑同一个 alpha 选择，22×21×3 = 1386 次调用里只有 66 次唯一，实测 6.3 小时中约
    95% 是重复算术。拆分后必须证明：同一 (x_tr, y_tr) 下 W/b/alpha 不变。
    """

    def _fit_case(self, seed=0, n_sub=6, n_in=4, n_g=12, n_frames=400):
        rng = np.random.default_rng(seed)
        x_tr = {s: rng.random((n_g, n_frames), dtype=np.float32) for s in range(n_sub)}
        sel = np.arange(n_in)
        y_tr = {s: x_tr[s][sel, :] for s in x_tr}
        return x_tr, y_tr, sel

    def test_memoized_fit_equals_direct_call(self):
        x_tr, y_tr, sel = self._fit_case()
        y_te = np.random.default_rng(7).random((len(sel), 123), dtype=np.float32)

        pred_ref, info_ref = run_pb.recon_ridge(x_tr, y_tr, y_te)

        W, b, info = run_pb.recon_ridge_fit(x_tr, y_tr)
        pred_new = P.apply_ridge(y_te, W, b)

        np.testing.assert_array_equal(pred_new, pred_ref)      # 逐位，不是 allclose
        self.assertEqual(info, info_ref)

    def test_fit_is_independent_of_test_record(self):
        """同一 (x_tr, y_tr) 下重复拟合，结果必须完全一致——记忆化的前提。"""
        x_tr, y_tr, _ = self._fit_case(seed=3)
        W1, b1, i1 = run_pb.recon_ridge_fit(x_tr, y_tr)
        W2, b2, i2 = run_pb.recon_ridge_fit(x_tr, y_tr)
        np.testing.assert_array_equal(W1, W2)
        np.testing.assert_array_equal(b1, b2)
        self.assertEqual(i1, i2)

    def test_fit_never_touches_held_out_subject(self):
        """折内拟合只看训练受试者：往"测试受试者"里注入极端值，W/b 不得改变。"""
        x_tr, y_tr, _ = self._fit_case(seed=5)
        W1, b1, _ = run_pb.recon_ridge_fit(x_tr, y_tr)

        poisoned = dict(x_tr)
        poisoned[99] = np.full((12, 500), 1e6, dtype=np.float32)   # 模拟被误传入的测试受试者
        W2, b2, _ = run_pb.recon_ridge_fit(poisoned, {**y_tr, 99: poisoned[99][:4, :]})
        self.assertNotEqual(float(np.abs(W1 - W2).max()), 0.0)     # 反证：真传进去就会变
        # 而只传训练受试者时，结果与第一次完全相同
        W3, b3, _ = run_pb.recon_ridge_fit(x_tr, y_tr)
        np.testing.assert_array_equal(W1, W3)


if __name__ == "__main__":
    unittest.main(verbosity=2)

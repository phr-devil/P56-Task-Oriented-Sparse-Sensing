"""AATS 形式定义的自检封装（只跑合成，不接触真实数据）。"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import aats_core as AC  # noqa: E402


def test_radial_invariance():
    groups = [np.arange(0, 3), np.arange(3, 6), np.arange(6, 9)]
    assert AC.radial_invariance_check(groups) < 1e-12


def test_functional_is_simplex():
    groups = [np.arange(0, 2), np.arange(2, 4)]
    x = np.array([[1.0, 0.0, 0.0], [1.0, 5.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    F = AC.functional(x, groups)
    assert np.all(np.isfinite(F[:, :2]))
    assert np.allclose(F[:, :2].sum(axis=0), 1.0)
    assert np.isnan(F[0, 2])          # 零质量列必须是 NaN，不得填均匀


def test_collision_bound_sign():
    """碰撞对上一半功能差必被某个解码器吃掉（三角不等式的可执行形式）。"""
    rng = np.random.default_rng(0)
    groups = [np.arange(0, 3), np.arange(3, 6)]
    sel = np.array([0, 3])
    x = np.zeros((6, 64))
    x[0] = rng.uniform(5, 20, 64)
    x[3] = rng.uniform(5, 20, 64)
    xt = x.copy()
    xt[1] = rng.uniform(5, 20, 64)     # 未观测位置加接触 ⇒ F 变、观测不变
    F0, F1 = AC.functional(x, groups), AC.functional(xt, groups)
    d = np.abs(F0 - F1).sum(axis=0)
    assert np.abs(x[sel] - xt[sel]).max() == 0.0
    A = rng.normal(size=(2, 2))
    g0 = np.maximum(A @ x[sel], 0)
    g0 /= np.maximum(g0.sum(0, keepdims=True), 1e-9)
    g1 = np.maximum(A @ xt[sel], 0)
    g1 /= np.maximum(g1.sum(0, keepdims=True), 1e-9)
    e = np.maximum(np.abs(g0 - F0).sum(0), np.abs(g1 - F1).sum(0))
    assert np.all(e - 0.5 * d >= -1e-9)


def test_pair_tail_bound_range():
    dy = np.array([0.0, 1.0, 100.0])
    dF = np.array([1.0, 1.0, 1.0])
    b = AC.pair_tail_bound(dy, dF, eps=1.0, delta=0.4)
    assert 0.0 <= b["p"] <= 1.0
    assert b["err_lower"] == pytest.approx(0.2)
    assert b["cvar_lower"] == pytest.approx(0.2 * b["p"] / 0.1)


def test_power_law_exponent():
    pl = AC.fit_power_law([3, 6, 12, 24], [0.7, 0.5, 0.36, 0.25])
    assert pl["exponent"] == pytest.approx(-0.5, abs=0.08)
    assert pl["r2"] > 0.95


def test_greedy_discriminate_beats_random():
    rng = np.random.default_rng(3)
    groups = [np.arange(0, 4), np.arange(4, 8)]
    X = np.zeros((8, 400))
    F = np.zeros((2, 400))
    for t in range(400):
        if t % 2 == 0:
            X[rng.integers(0, 2), t] = 10
            F[0, t] = 1.0
        else:
            X[rng.integers(4, 6), t] = 10
            F[1, t] = 1.0
    iu = np.repeat(np.arange(200), 200)
    jj = np.tile(np.arange(200, 400), 200)
    w = np.abs(F[:, iu] - F[:, jj]).sum(axis=0)
    ch, resolved = AC.greedy_discriminate(X, F, (iu, jj), kmax=2, w=w)
    assert resolved.mean() > 0.5
    assert ch.size == 2

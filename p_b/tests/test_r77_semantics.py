# -*- coding: utf-8 -*-
"""R77 语义与拓扑测试（无数据、无权重，CI 可跑）。"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "_evidence"))

import r77_semantics as SEM          # noqa: E402

OFFICIAL = ["R_Ankle", "R_Knee", "R_Hip", "L_Hip", "L_Knee", "L_Ankle",
            "R_Wrist", "R_Elbow", "R_Shoulder", "L_Shoulder", "L_Elbow",
            "L_Wrist", "Thorax", "Head"]


def test_joint_names_are_official_slp_order():
    assert SEM.JOINT_NAMES == OFFICIAL
    assert len(SEM.JOINT_NAMES) == 14
    assert SEM.OFFICIAL_INDEX_1B["R_Ankle"] == 1
    assert SEM.OFFICIAL_INDEX_1B["Head"] == 14


def test_legacy_table_kept_for_history_only():
    assert SEM.LEGACY_NAMES[0] == "Head"          # 旧名的 ch0
    assert SEM.LEGACY_NAMES[-1] == "?"
    assert SEM.LEGACY_TO_OFFICIAL["Head"] == "R_Ankle"
    assert SEM.LEGACY_TO_OFFICIAL["LShin"] == "R_Wrist"


def test_anatomical_tree_structure():
    c = SEM.TOPO_CHECKS["anatomical"]
    assert c["n_nodes"] == 14
    assert c["n_edges"] == 13
    assert c["n_roots"] == 1
    assert c["root"] == "Thorax"
    assert c["connected"] and c["acyclic"] and c["parent_before_child"]


def test_legacy_structure_is_also_a_tree_but_not_anatomical():
    c = SEM.TOPO_CHECKS["legacy"]
    assert c["n_edges"] == 13 and c["n_roots"] == 1
    edges = set((SEM.JOINT_NAMES[j], SEM.JOINT_NAMES[SEM.TOPO["legacy"][1][j]])
                for j in range(14) if SEM.TOPO["legacy"][1][j] >= 0)
    # 明确跨身体的错误连接确实存在（R75 §5）
    for bad in (("R_Wrist", "L_Ankle"), ("L_Wrist", "R_Hip"),
                ("R_Shoulder", "L_Knee"), ("Head", "L_Hip")):
        assert bad in edges, bad
    # 只有少数边与解剖树重合
    anat = {(ca, pa) for ca, pa, _k in SEM.ANATOMICAL_EDGES}
    assert len(edges & anat) <= 7


def test_anatomical_edges_are_all_adjacent():
    adj = {("Head", "Thorax"), ("R_Shoulder", "Thorax"), ("R_Elbow", "R_Shoulder"),
           ("R_Wrist", "R_Elbow"), ("L_Shoulder", "Thorax"), ("L_Elbow", "L_Shoulder"),
           ("L_Wrist", "L_Elbow"), ("R_Hip", "Thorax"), ("R_Knee", "R_Hip"),
           ("R_Ankle", "R_Knee"), ("L_Hip", "Thorax"), ("L_Knee", "L_Hip"),
           ("L_Ankle", "L_Knee")}
    got = {(c, p) for c, p, _k in SEM.ANATOMICAL_EDGES}
    assert got == adj
    kinds = {k for _c, _p, k in SEM.ANATOMICAL_EDGES}
    assert kinds == {"direct", "spine_proxy"}
    assert sum(1 for _c, _p, k in SEM.ANATOMICAL_EDGES if k == "spine_proxy") == 2


def test_true_distal_and_symmetry():
    assert SEM.DISTAL_TRUE == [0, 5, 6, 11]
    assert [SEM.JOINT_NAMES[i] for i in SEM.DISTAL_TRUE] == \
        ["R_Ankle", "L_Ankle", "R_Wrist", "L_Wrist"]
    pairs = {tuple(p) for p in SEM.SYMMETRIC_PAIRS}
    assert (0, 5) in pairs and (6, 11) in pairs and (8, 9) in pairs
    # 每个对称对必须是同一条链上的同名关节
    for a, b in SEM.SYMMETRIC_PAIRS:
        assert SEM.JOINT_NAMES[a].split("_", 1)[1] == SEM.JOINT_NAMES[b].split("_", 1)[1]


def test_chirality_is_explicitly_unverified():
    assert SEM.CHIRALITY_VERIFIED is False
    assert "未" in SEM.CHIRALITY_NOTE


def test_topology_modes_are_distinct_and_complete():
    for m in ("legacy", "anatomical", "independent"):
        order, parent, grand = SEM.TOPO[m]
        assert sorted(order) == list(range(14))
        assert set(parent) == set(range(14))
    assert SEM.TOPO["legacy"][0] != SEM.TOPO["anatomical"][0]
    assert all(v < 0 for v in SEM.TOPO["independent"][1].values())


def test_grand_is_parent_of_parent_for_anatomical():
    _o, parent, grand = SEM.TOPO["anatomical"]
    for j in range(14):
        p = parent[j]
        assert grand[j] == (parent[p] if p >= 0 else -1)


def test_legacy_grand_has_known_inconsistency_preserved():
    """legacy 的 GRAND 不是严格 parent-of-parent（R63 手写遗留）。

    这些值必须**逐字保留**：改它等于改前向，会破坏冻结权重的可复现性。
    本测试固定住这三处，防止"顺手修复"。
    """
    _o, parent, grand = SEM.TOPO["legacy"]
    bad = [j for j in range(14)
           if grand[j] != (parent[parent[j]] if parent[j] >= 0 else -1)]
    assert bad == [2, 4, 13]
    assert all(grand[j] == 3 for j in bad)
    assert SEM.LEGACY_GRAND[2] == 3 and SEM.LEGACY_GRAND[4] == 3 and SEM.LEGACY_GRAND[13] == 3


def test_describe_is_json_serialisable():
    import json
    d = SEM.describe()
    s = json.dumps(d, ensure_ascii=False)
    assert len(s) > 1000
    assert d["n_joints"] == 14
    assert d["distal_true"] == [0, 5, 6, 11]


def test_japi_wrapper_exposes_three_modes_without_weights():
    # importorskip 必须在 import r63_japi3 之前：后者在模块级 import torch，
    # 而 CI 门禁按设计不安装 torch。
    torch = pytest.importorskip("torch")
    import r63_japi3 as J3
    nets = {}
    for m in ("legacy", "anatomical", "independent"):
        net = J3.JAPI(w=8, ablate="ionly", rgrid=3, topo=m)
        nets[m] = net
        assert net.topo == m
        assert list(net.order) == list(SEM.TOPO[m][0])
    # 参数形状完全一致 ⇒ 同一 state_dict 可载入任一模式
    keys = [k for k, _ in nets["legacy"].named_parameters()]
    for m in ("anatomical", "independent"):
        assert [k for k, _ in nets[m].named_parameters()] == keys
        for k, v in nets["legacy"].state_dict().items():
            assert nets[m].state_dict()[k].shape == v.shape
    # legacy 必须与冻结常量逐项一致
    assert nets["legacy"].order == J3.ORDER
    assert nets["legacy"].parent == J3.PARENT
    assert nets["legacy"].grand == J3.GRAND
    assert nets["legacy"].distal == J3.DISTAL
    assert nets["legacy"].dirj == J3.DIRJ


def test_independent_mode_ignores_parent_table():
    torch = pytest.importorskip("torch")
    import r63_japi3 as J3
    net = J3.JAPI(w=8, ablate="ionly", rgrid=3, topo="independent")
    net.refine = False
    net.eval()
    x = torch.zeros(2, 2, J3.R, J3.C)
    rr = torch.zeros(2, 72)
    rr[:, :4] = 1.0
    bv = rr.sum(1) / 72.0
    prior = torch.zeros(14, 2)
    with torch.no_grad():
        y1, _, _, _ = net(x, bv, rr, prior)
    net.parent = {j: (j + 1) % 14 for j in range(14)}
    net.grand = {j: (j + 2) % 14 for j in range(14)}
    with torch.no_grad():
        y2, _, _, _ = net(x, bv, rr, prior)
    assert torch.equal(y1, y2)

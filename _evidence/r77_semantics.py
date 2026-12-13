# -*- coding: utf-8 -*-
"""R77 · 唯一权威关节语义模块（single source of truth）。

背景（R75 勘误）：缓存 `slp_cache.npz` 的 `J[:, c, :]` 严格等于官方 SLP
`joints_gt` 的第 c 个关节（`SLP_RD.joints_name[:14]`, `joint_num_ori=14`）。
R55–R76 使用的 `JOINT_NAMES = [Head, Neck, Thorax, ...]` 是自拟表，**把身体轴倒置**，
导致逐关节结论、拓扑链、远端集合、骨段监督集全部标错。R75 只做文档重标，
模型内的 `ORDER/PARENT/GRAND/DISTAL/DIRJ` 未改（改索引 = 改前向 = 必须重训）。

本模块把"名字 / 索引 / 拓扑 / 分组"集中一处，供 R77 之后所有代码与绘图引用。
**不改动任何已冻结权重**：legacy 拓扑原样保留为一种模式（`mode="legacy"`）。

官方来源
--------
`/d/Research-Datasets/SLP/code-bf849fb/data/SLP_RD.py`
sha256 = 7daadca9…（见 `_evidence/r62_out/R75MAP.json[official]`）
`joint_num_ori = 14`；`joints_name` 前 14 项即下表。

用法
----
>>> import r77_semantics as SEM
>>> SEM.JOINT_NAMES[0], SEM.JOINT_NAMES[13]
('R_Ankle', 'Head')
>>> SEM.TOPO["anatomical"]["order"]        # 父先于子
[12, 13, 8, 7, 6, 9, 10, 11, 2, 1, 0, 3, 4, 5]
>>> SEM.TOPO["legacy"]["order"]            # == r63_japi3.ORDER（冻结）
[3, 2, 1, 0, 11, 12, 4, 5, 6, 7, 8, 9, 10, 13]
"""
import json
import os

NJ = 14

# ------------------------------------------------------------------ 官方名序
JOINT_NAMES = [
    "R_Ankle", "R_Knee", "R_Hip",       # 0,1,2  右下肢（踝→膝→髋）
    "L_Hip", "L_Knee", "L_Ankle",       # 3,4,5  左下肢（髋→膝→踝）
    "R_Wrist", "R_Elbow", "R_Shoulder",  # 6,7,8  右上肢（腕→肘→肩）
    "L_Shoulder", "L_Elbow", "L_Wrist",  # 9,10,11 左上肢（肩→肘→腕）
    "Thorax", "Head",                    # 12,13 躯干、头
]

# 官方序号（1-based），便于与数据集文档/代码逐字对照
OFFICIAL_INDEX_1B = {name: i + 1 for i, name in enumerate(JOINT_NAMES)}
IDX = {name: i for i, name in enumerate(JOINT_NAMES)}

# 中文名（仅用于文档与图注；不参与计算）
CN = {
    "R_Ankle": "右踝", "R_Knee": "右膝", "R_Hip": "右髋",
    "L_Hip": "左髋", "L_Knee": "左膝", "L_Ankle": "左踝",
    "R_Wrist": "右腕", "R_Elbow": "右肘", "R_Shoulder": "右肩",
    "L_Shoulder": "左肩", "L_Elbow": "左肘", "L_Wrist": "左腕",
    "Thorax": "胸（躯干）", "Head": "头",
}

# ------------------------------------------------------- R55–R76 旧名（错，勿用于新代码）
# 只保留映射，供历史产物重标与"旧档核对"使用。
LEGACY_NAMES = ["Head", "Neck", "Thorax", "Waist", "Hip", "LThigh", "LShin",
                "LFoot", "RThigh", "RShin", "RFoot", "LHand", "RHand", "?"]
LEGACY_TO_OFFICIAL = {old: JOINT_NAMES[i] for i, old in enumerate(LEGACY_NAMES)}

# ------------------------------------------------------------------ 解剖树
# 14 个关节点、13 条边构成一棵树。SLP 的 14 关节**不含骨盆/腰椎通道**，
# 因此 Thorax→Hip 两条边是"经脊柱/骨盆的代理边"（spine_proxy），
# 其余 11 条为直接骨段边（direct）。这不是假设真实骨长，只是选一个
# 与解剖不矛盾、且能定义父/祖父的连通结构。
ANATOMICAL_EDGES = [
    # (child, parent, kind)
    ("Head", "Thorax", "direct"),
    ("R_Shoulder", "Thorax", "direct"),
    ("R_Elbow", "R_Shoulder", "direct"),
    ("R_Wrist", "R_Elbow", "direct"),
    ("L_Shoulder", "Thorax", "direct"),
    ("L_Elbow", "L_Shoulder", "direct"),
    ("L_Wrist", "L_Elbow", "direct"),
    ("R_Hip", "Thorax", "spine_proxy"),
    ("R_Knee", "R_Hip", "direct"),
    ("R_Ankle", "R_Knee", "direct"),
    ("L_Hip", "Thorax", "spine_proxy"),
    ("L_Knee", "L_Hip", "direct"),
    ("L_Ankle", "L_Knee", "direct"),
]
ROOT = "Thorax"

# 拓扑序：父必须先于子。手工固定顺序，不靠排序算法（便于审计）。
ANATOMICAL_ORDER_NAMES = [
    "Thorax", "Head",
    "R_Shoulder", "R_Elbow", "R_Wrist",
    "L_Shoulder", "L_Elbow", "L_Wrist",
    "R_Hip", "R_Knee", "R_Ankle",
    "L_Hip", "L_Knee", "L_Ankle",
]

# ------------------------------------------------------------- Legacy（冻结）
# 逐字来自 _evidence/r63_japi3.py（R63 冻结）。按旧名构造时它是自洽的手部/
# 躯干链；但按官方名解释时 13 条边只有 7 条解剖相邻（R75 §5）。
LEGACY_ORDER = [3, 2, 1, 0, 11, 12, 4, 5, 6, 7, 8, 9, 10, 13]
LEGACY_PARENT = {3: -1, 2: 3, 1: 2, 0: 1, 11: 2, 12: 2, 4: 3, 5: 4, 6: 5, 7: 6,
                 8: 4, 9: 8, 10: 9, 13: 3}
LEGACY_GRAND = {3: -1, 2: 3, 1: 3, 0: 2, 11: 3, 12: 3, 4: 3, 5: 3, 6: 4, 7: 5,
                8: 3, 9: 4, 10: 8, 13: 3}
LEGACY_DISTAL = [7, 10, 11, 12]
LEGACY_DIRJ = [6, 7, 9, 10, 11, 12]


def _build(mode):
    """构造某模式的 (order, parent, grand) 三元组，并做结构自检。"""
    if mode == "legacy":
        return list(LEGACY_ORDER), dict(LEGACY_PARENT), dict(LEGACY_GRAND)
    if mode == "independent":
        # 无父/无祖父：逐关节独立预测；顺序仅决定计算次序（互不依赖）
        return list(range(NJ)), {j: -1 for j in range(NJ)}, {j: -1 for j in range(NJ)}
    if mode != "anatomical":
        raise ValueError("unknown topology mode: %r" % (mode,))
    parent = {IDX[ROOT]: -1}
    for child, par, _kind in ANATOMICAL_EDGES:
        parent[IDX[child]] = IDX[par]
    order = [IDX[n] for n in ANATOMICAL_ORDER_NAMES]
    grand = {}
    for j in range(NJ):
        p = parent[j]
        grand[j] = parent[p] if p >= 0 else -1
    return order, parent, grand


def check_tree(mode, parent):
    """结构自检：连通、无环、单根、父先于子、13 条边。返回 dict。"""
    roots = [j for j in range(NJ) if parent[j] < 0]
    seen = set()
    for j in range(NJ):
        path, cur = [], j
        while cur >= 0:
            if cur in path:
                raise AssertionError("%s: cycle at %d" % (mode, cur))
            path.append(cur)
            cur = parent[cur]
        seen.update(path)
    n_edge = sum(1 for j in range(NJ) if parent[j] >= 0)
    order, par, grand = TOPO[mode]
    pos = {j: i for i, j in enumerate(order)}
    for j in range(NJ):
        if par[j] >= 0 and pos[par[j]] >= pos[j]:
            raise AssertionError("%s: parent %d after child %d" % (mode, par[j], j))
    ok = {
        "mode": mode,
        "n_nodes": NJ,
        "n_edges": n_edge,
        "n_roots": len(roots),
        "root": JOINT_NAMES[roots[0]] if len(roots) == 1 else roots,
        "connected": len(seen) == NJ,
        "acyclic": True,
        "parent_before_child": True,
    }
    if mode != "independent" and not (ok["connected"] and ok["n_roots"] == 1
                                      and n_edge == NJ - 1):
        raise AssertionError("%s: not a tree: %r" % (mode, ok))
    return ok


TOPO = {}
for _m in ("legacy", "anatomical", "independent"):
    _o, _p, _g = _build(_m)
    TOPO[_m] = (_o, _p, _g)
TOPO_CHECKS = {m: check_tree(m, TOPO[m][1]) for m in TOPO}

# ------------------------------------------------------------------ 关节分组
# 真正远端：双踝 + 双腕（R75 R2 口径）
DISTAL_TRUE = [IDX["R_Ankle"], IDX["L_Ankle"], IDX["R_Wrist"], IDX["L_Wrist"]]  # [0,5,6,11]
# 左右对称对（官方名）
SYMMETRIC_PAIRS = [(IDX["R_Ankle"], IDX["L_Ankle"]),
                   (IDX["R_Knee"], IDX["L_Knee"]),
                   (IDX["R_Hip"], IDX["L_Hip"]),
                   (IDX["R_Wrist"], IDX["L_Wrist"]),
                   (IDX["R_Elbow"], IDX["L_Elbow"]),
                   (IDX["R_Shoulder"], IDX["L_Shoulder"])]
# 骨段方向监督集合：所有有父节点的关节（即除根以外的 13 个）。
# 注意：R63 的 DIRJ=[6,7,9,10,11,12] 是"腕/踝/小腿"按旧名的子集，且实际
# 指向 R_Wrist/R_Elbow/L_Shoulder/L_Elbow/L_Wrist/Thorax（R75 §5）。新口径
# 只在 `anatomical` 模式启用，且不改变冻结权重（权重不含这些头以外的参数
# 之外的语义）。
BONE_SUPERVISION = [j for j in range(NJ) if TOPO["anatomical"][1][j] >= 0]

# 身体分区（文档与图注用）
GROUPS = {
    "lower_right": [IDX["R_Ankle"], IDX["R_Knee"], IDX["R_Hip"]],
    "lower_left": [IDX["L_Ankle"], IDX["L_Knee"], IDX["L_Hip"]],
    "upper_right": [IDX["R_Wrist"], IDX["R_Elbow"], IDX["R_Shoulder"]],
    "upper_left": [IDX["L_Wrist"], IDX["L_Elbow"], IDX["L_Shoulder"]],
    "trunk_head": [IDX["Thorax"], IDX["Head"]],
    "distal_true": list(DISTAL_TRUE),
    "proximal": [IDX["R_Hip"], IDX["L_Hip"], IDX["R_Shoulder"],
                 IDX["L_Shoulder"], IDX["Thorax"]],
}

# 手性核证状态：**未核证**。R75 §3/§9 明确：左右行差 0.76 px 只是几何旁证，
# 不足以支撑"左右差异"的解剖学推断。R77 保持该状态，不做左右差异结论。
CHIRALITY_VERIFIED = False
CHIRALITY_NOTE = ("左右手性未独立核证（需官方成像/坐标约定或独立标注核验）。"
                  "在此状态解除前，禁止输出具解剖意义的左右差异结论。")


def names(idx):
    return [JOINT_NAMES[int(i)] for i in idx]


def cn(idx):
    return [CN[JOINT_NAMES[int(i)]] for i in idx]


def order_names(mode="anatomical"):
    return names(TOPO[mode][0])


def parent_names(mode="anatomical"):
    _o, p, _g = TOPO[mode]
    return {JOINT_NAMES[j]: (JOINT_NAMES[p[j]] if p[j] >= 0 else None) for j in range(NJ)}


def grand_names(mode="anatomical"):
    _o, _p, g = TOPO[mode]
    return {JOINT_NAMES[j]: (JOINT_NAMES[g[j]] if g[j] >= 0 else None) for j in range(NJ)}


def edge_table(mode="anatomical"):
    """返回 [(child_name, parent_name, kind)]；legacy/independent 无 kind 概念。"""
    if mode != "anatomical":
        _o, p, _g = TOPO[mode]
        return [(JOINT_NAMES[j], JOINT_NAMES[p[j]] if p[j] >= 0 else None, "legacy")
                for j in range(NJ)]
    return list(ANATOMICAL_EDGES)


def describe():
    """一次性导出全部语义，供文档生成与测试比对。"""
    return {
        "source": "SLP_RD.py joints_name[:14] (sha256 7daadca9...)",
        "n_joints": NJ,
        "joint_names": list(JOINT_NAMES),
        "official_index_1based": dict(OFFICIAL_INDEX_1B),
        "cn": dict(CN),
        "legacy_names": list(LEGACY_NAMES),
        "legacy_to_official": dict(LEGACY_TO_OFFICIAL),
        "topology": {m: {"order": list(TOPO[m][0]),
                         "order_names": order_names(m),
                         "parent": dict(TOPO[m][1]),
                         "parent_names": parent_names(m),
                         "grand": dict(TOPO[m][2]),
                         "grand_names": grand_names(m),
                         "check": TOPO_CHECKS[m]}
                     for m in TOPO},
        "edges": {"anatomical": [list(e) for e in ANATOMICAL_EDGES],
                  "legacy": [list(e) for e in edge_table("legacy")]},
        "distal_true": list(DISTAL_TRUE),
        "distal_true_names": names(DISTAL_TRUE),
        "symmetric_pairs": [list(p) for p in SYMMETRIC_PAIRS],
        "symmetric_pairs_names": [[JOINT_NAMES[a], JOINT_NAMES[b]] for a, b in SYMMETRIC_PAIRS],
        "bone_supervision": list(BONE_SUPERVISION),
        "bolt": {"legacy_distal": list(LEGACY_DISTAL), "legacy_dirj": list(LEGACY_DIRJ)},
        "groups": {k: list(v) for k, v in GROUPS.items()},
        "chirality_verified": CHIRALITY_VERIFIED,
        "chirality_note": CHIRALITY_NOTE,
    }


def dump(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(describe(), f, ensure_ascii=False, indent=1)
    return path


if __name__ == "__main__":
    import sys
    d = describe()
    print("joints:", ", ".join("%d=%s" % (i, n) for i, n in enumerate(JOINT_NAMES)))
    for m in ("legacy", "anatomical", "independent"):
        c = d["topology"][m]["check"]
        print("%-12s edges=%d roots=%d connected=%s  order=%s"
              % (m, c["n_edges"], c["n_roots"], c["connected"], TOPO[m][0]))
    print("distal_true:", d["distal_true"], d["distal_true_names"])
    print("symmetric:", d["symmetric_pairs_names"])
    print("chirality_verified:", d["chirality_verified"])
    if len(sys.argv) > 1:
        print("wrote", dump(sys.argv[1]))

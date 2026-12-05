# -*- coding: utf-8 -*-
r"""R75 · 勘误：14 通道映射溯源（SLP 官方索引 → 缓存 → 冻结模型 → 图表）

只读脚本。不训练、不改权重、不改缓存、不改 p_b/。

做的事：
  1. 从 SLP 官方代码读 14 关节的**权威名序**（`SLP_RD.joints_name[:14]`）；
  2. 从原始 joints_gt_RGB.mat + align_PTr_RGB.npy 重算若干受试者的 J / V / P，
     与 `_data_staging/R55/slp_cache.npz` 逐元素比对（判定"缓存没做过置换"）；
  3. 从缓存算每通道的几何统计（均值行/列、可视野率），做两条判据：
       ① 四链单调性（踝→膝→髋→胸→头 行号必须递减）
       ② 左右同名关节的行差（官方顺序下应 ≈0）
     对"官方顺序"与"历史自拟顺序"分别打分；
  4. 从 `r63_japi3.py` 用 AST 取 ORDER / PARENT / DISTAL / DIRJ，映射到官方关节名，
     逐边判断是否解剖相邻（冻结权重不动，只判语义）；
  5. 把 `JOINT67.json` 的逐关节误差重标为官方名，重算"远端 4 关节占比"。
  6. 两种校验机制分开登记：
       M-A 原归档核对（npz sha256 vs DATA_SPLITS 记录）
       M-B 重建核对（数组逐元素；本轮只重建 3/102 受试者 ⇒ 全量标"未验证"）

产物：_evidence/r62_out/R75MAP.json
"""
import argparse
import hashlib
import io
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "_evidence", "r62_out")
NPZ = os.path.join(ROOT, "_data_staging", "R55", "slp_cache.npz")
DATA_SPLITS = os.path.join(ROOT, "_release", "DATA_SPLITS.json")

# 历史自拟标签（r55_data.JOINT_NAMES 与 r63_japi3.JN 逐字相同）。只用于对照，不是事实。
LEGACY = ["Head", "Neck", "Thorax", "Waist", "Hip", "LThigh", "LShin",
          "LFoot", "RThigh", "RShin", "RFoot", "LHand", "RHand", "?"]
# R67 的告警原文（REGION67.json[chain_rows] 的 caveat），本轮要判定它错在哪
R67_CAVEAT = ("数据集 14 通道标签不构成一致的运动链（示例：Head 行 153 > Neck 123 > Thorax 96，"
              "但 Hip 122 > LThigh 152 > LShin 61 非单调）")

TOL = 1.0  # px，单调判据的容差（float16 缓存 + 102 人均值）


def sha(p, blocks=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(blocks)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def jd(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with io.open(p, "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- 1) 官方名序
def official_joints(code_path):
    """从 SLP 官方代码里抠 joints_name 的前 14 项；找不到就返回 None（→ 未验证）。"""
    if not os.path.exists(code_path):
        return None
    txt = open(code_path, encoding="utf-8", errors="replace").read()
    m = re.search(r"joints_name\s*=\s*\((.*?)\)", txt, re.S)
    if not m:
        return None
    names = re.findall(r'"([^"]+)"', m.group(1))
    k = re.search(r"joint_num_ori\s*=\s*(\d+)", txt)
    n_ori = int(k.group(1)) if k else 14
    fp = re.search(r"flip_pairs_name\s*=\s*\((.*?)\)", txt, re.S)
    flips = re.findall(r"\('([^']+)',\s*'([^']+)'\)", fp.group(1)) if fp else []
    sk = re.search(r"skels_name\s*=\s*\((.*?)\)\s*dct_clrMap", txt, re.S)
    skels = re.findall(r"\('([^']+)',\s*'([^']+)'\)", sk.group(1)) if sk else []
    return {"source_file": code_path, "sha256": sha(code_path),
            "joints_name_all": names, "joint_num_ori": n_ori,
            "joints_14": names[:n_ori], "flip_pairs": flips, "skels": skels}


# ---------------------------------------------------------------- 2) 缓存溯源
def rows_of(ds, sid):
    return np.where(ds["sid"] == sid)[0]


def rebuild_subject(slp_root, sid):
    """严格照 `_data_staging/tools/r32_slp_cache.py::one()` 重算单个受试者。"""
    import scipy.io as sio
    base = os.path.join(slp_root, "danaLab", "%05d" % sid)
    if not os.path.isdir(base):
        return None
    T = np.load(os.path.join(base, "align_PTr_RGB.npy"))
    j = sio.loadmat(os.path.join(base, "joints_gt_RGB.mat"))["joints_gt"]
    n = j.shape[2]
    xy = np.concatenate([j[:2].astype(np.float64), np.ones((1, j.shape[1], n))], 0)
    q = np.einsum("ij,jkn->ikn", T, xy)
    col = q[0] / np.maximum(q[2], 1e-9)
    row = q[1] / np.maximum(q[2], 1e-9)
    J = np.stack([col, row], -1).transpose(1, 0, 2).astype(np.float16)
    inb = (col >= 0) & (col < 84) & (row >= 0) & (row < 192)
    V = ((j[2] < 0.5) & inb).transpose(1, 0).astype(np.uint8)
    J = np.where(V[..., None] > 0, J, 0.0).astype(np.float16)
    P = []
    for cov in ("uncover", "cover1", "cover2"):
        d = os.path.join(base, "PMarray", cov)
        fs = sorted(os.listdir(d))[:n]
        for f in fs:
            P.append(np.load(os.path.join(d, f)).astype(np.uint8))
    return J, V, np.stack(P)


def trace_cache(slp_root, subjects, official):
    z = np.load(NPZ)
    ds = {k: z[k] for k in z.files}
    rep = {"npz": os.path.relpath(NPZ, ROOT).replace("\\", "/"),
           "sha256": sha(NPZ), "size": os.path.getsize(NPZ),
           "n": int(len(ds["P"])), "dtypes": {k: str(ds[k].dtype) for k in ds},
           "shapes": {k: list(ds[k].shape) for k in ds}}

    ch = []
    for c in range(14):
        m = ds["V"][:, c] > 0
        ch.append({"channel": c,
                   "official_index_1based": c + 1,
                   "official_name": official[c] if official and c < len(official) else None,
                   "legacy_name": LEGACY[c],
                   "n_visible": int(m.sum()),
                   "vis_rate": float(m.mean()),
                   "mean_row_px": float(ds["J"][m, c, 1].astype(np.float64).mean()),
                   "mean_col_px": float(ds["J"][m, c, 0].astype(np.float64).mean())})
    rep["channels"] = ch

    # 逐受试者重建比对（P / J / V 三个数组）
    rb = {"subjects": [], "j_exact": 0, "j_total": 0, "v_exact": 0, "v_total": 0,
          "p_exact": 0, "p_total": 0, "max_abs_diff_j": 0.0}
    for sid in subjects:
        out = rebuild_subject(slp_root, sid)
        if out is None:
            rb["subjects"].append({"sid": sid, "status": "原始数据缺失"})
            continue
        J, V, P = out
        r = rows_of(ds, sid)
        if len(r) != 135:
            rb["subjects"].append({"sid": sid, "status": "缓存行数异常 %d" % len(r)})
            continue
        cJ = ds["J"][r][:45].astype(np.float32)
        cV = ds["V"][r][:45]
        cP = ds["P"][r]
        dj = np.abs(cJ - J.astype(np.float32))
        ok_j = int((dj == 0).sum())
        ok_v = int((cV == V).sum())
        ok_p = int((cP == P).sum())
        rb["j_exact"] += ok_j
        rb["j_total"] += J.size
        rb["v_exact"] += ok_v
        rb["v_total"] += V.size
        rb["p_exact"] += ok_p
        rb["p_total"] += P.size
        rb["max_abs_diff_j"] = max(rb["max_abs_diff_j"], float(dj.max()))
        rb["subjects"].append({"sid": sid,
                               "n_rows": int(len(r)),
                               "J_exact": "%d/%d" % (ok_j, J.size),
                               "V_exact": "%d/%d" % (ok_v, V.size),
                               "P_exact": "%d/%d" % (ok_p, P.size),
                               "max_abs_diff_J_px": float(dj.max()),
                               "status": "一致" if (ok_j == J.size and ok_v == V.size
                                                   and ok_p == P.size) else "不一致"})
    rep["rebuild"] = rb
    return rep, ds


# ---------------------------------------------------------------- 3) 两条判据
def chain_violations(rows, chains, tol=TOL):
    """rows: {ch: mean_row}；链条上相邻两步行号必须递减 > tol。"""
    bad = []
    for ch in chains:
        for a, b in zip(ch, ch[1:]):
            d = rows[b] - rows[a]
            if not (d < -tol):
                bad.append({"from": a, "to": b, "d_row": round(d, 2)})
    return bad


def pair_rows(rows, pairs):
    out = []
    for a, b in pairs:
        out.append({"pair": [a, b], "abs_d_row": round(abs(rows[a] - rows[b]), 2),
                    "abs_d_col": None})
    return out


def geometry(ds, official):
    rows = {c: float(ds["J"][ds["V"][:, c] > 0, c, 1].astype(np.float64).mean())
            for c in range(14)}
    cols = {c: float(ds["J"][ds["V"][:, c] > 0, c, 0].astype(np.float64).mean())
            for c in range(14)}
    # 官方四链：踝→膝→髋→胸→头；腕→肘→肩→胸→头
    off_chains = [[0, 1, 2, 12, 13], [5, 4, 3, 12, 13],
                  [6, 7, 8, 12, 13], [11, 10, 9, 12, 13]]
    # 历史自拟标签下的"应然"链：Head→Neck→Thorax→Waist；Hip→LThigh→LShin→LFoot；RThigh→RShin→RFoot
    leg_chains = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10], [11, 12, 13]]
    off_pairs = [(0, 5), (1, 4), (2, 3), (6, 11), (7, 10), (8, 9)]
    leg_pairs = [(5, 8), (6, 9), (7, 10), (11, 12)]   # L/RThigh, L/RSShin, L/RFoot, L/RHand
    o_bad = chain_violations(rows, off_chains)
    l_bad = chain_violations(rows, leg_chains)
    o_pairs = pair_rows(rows, off_pairs)
    l_pairs = pair_rows(rows, leg_pairs)
    for d in o_pairs + l_pairs:
        d["abs_d_col"] = round(abs(cols[d["pair"][0]] - cols[d["pair"][1]]), 2)
    return {
        "mean_row_px": {str(k): round(v, 2) for k, v in rows.items()},
        "mean_col_px": {str(k): round(v, 2) for k, v in cols.items()},
        "official": {"chains": off_chains,
                     "n_steps": sum(len(c) - 1 for c in off_chains),
                     "violations": o_bad,
                     "lr_pairs": o_pairs,
                     "lr_mean_abs_d_row": round(float(np.mean([d["abs_d_row"] for d in o_pairs])), 2)},
        "legacy": {"chains": leg_chains,
                   "n_steps": sum(len(c) - 1 for c in leg_chains),
                   "violations": l_bad,
                   "lr_pairs": l_pairs,
                   "lr_mean_abs_d_row": round(float(np.mean([d["abs_d_row"] for d in l_pairs])), 2)},
    }


# ---------------------------------------------------------------- 4) 模型接线
def model_wiring(official):
    import ast
    p = os.path.join(ROOT, "_evidence", "r63_japi3.py")
    tree = ast.parse(open(p, encoding="utf-8").read())
    got = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            nm = n.targets[0].id
            if nm in ("ORDER", "PARENT", "GRAND", "DISTAL", "DIRJ"):
                try:
                    got[nm] = ast.literal_eval(n.value)
                except Exception:
                    pass
    order = got.get("ORDER", [])
    parent = got.get("PARENT", {})
    # 官方骨架相邻关系（来自 joints_name 的 skels_name + pelvis 连线 + thorax-head）
    adj = set()
    for a, b in (("R_Hip", "L_Hip"), ("R_Hip", "R_Knee"), ("R_Knee", "R_Ankle"),
                 ("L_Hip", "L_Knee"), ("L_Knee", "L_Ankle"),
                 ("R_Shoulder", "R_Elbow"), ("R_Elbow", "R_Wrist"),
                 ("L_Shoulder", "L_Elbow"), ("L_Elbow", "L_Wrist"),
                 ("Thorax", "R_Shoulder"), ("Thorax", "L_Shoulder"),
                 ("Thorax", "Head")):
        adj.add(frozenset((a, b)))
    nm_of = {i: official[i] for i in range(14)}
    edges = []
    valid = 0
    for c, pa in parent.items():
        if pa is None or pa < 0:
            continue
        ok = frozenset((nm_of[c], nm_of[pa])) in adj
        valid += int(ok)
        edges.append({"child": c, "child_name": nm_of[c],
                      "parent": pa, "parent_name": nm_of[pa],
                      "anatomically_adjacent": bool(ok)})
    return {"source": "_evidence/r63_japi3.py", "sha256": sha(p),
            "ORDER": order, "PARENT": parent,
            "DISTAL": got.get("DISTAL"), "DIRJ": got.get("DIRJ"),
            "DISTAL_names": [nm_of[i] for i in got.get("DISTAL", [])],
            "DIRJ_names": [nm_of[i] for i in got.get("DIRJ", [])],
            "edges": edges, "n_edges": len(edges), "n_anatomically_valid": valid,
            "verdict": ("链式先验的索引建立在**自拟标签**上；按官方名序，%d/%d 条边解剖相邻"
                        % (valid, len(edges))),
            "weights_untouched": True,
            "note": "ORDER/PARENT 在推理期直接参与（out[parent] 作为下一关节输入），"
                    "因此它是**语义描述错误**，不是数值错误：冻结权重与全部读数不变。"}


# ---------------------------------------------------------------- 5) 逐关节误差重标
def per_joint(official):
    p = os.path.join(DEST, "JOINT67.json")
    if not os.path.exists(p):
        return {"status": "未验证（JOINT67.json 缺失）"}
    d = json.load(open(p, encoding="utf-8"))
    out = {"source": "_evidence/r62_out/JOINT67.json", "by_k": {}}
    for k, tab in d["per_k"].items():
        e = np.array(tab["energy"], float)
        rec = {"legacy_order": [round(float(x), 3) for x in e],
               "official": {official[j]: round(float(e[j]), 3) for j in range(14)},
               "mean_px": round(float(e.mean()), 3)}
        # 历史口径 DISTAL=[7,10,11,12] 的真实成员与占比
        dist = [7, 10, 11, 12]
        rec["legacy_distal_share_pct"] = round(float(e[dist].sum() / e.sum() * 100), 2)
        rec["legacy_distal_members_official"] = [official[j] for j in dist]
        # 真正的远端 4 关节：双腕 + 双踝
        true_dist = [0, 5, 6, 11]
        rec["true_distal_members"] = [official[j] for j in true_dist]
        rec["true_distal_share_pct"] = round(float(e[true_dist].sum() / e.sum() * 100), 2)
        rec["worst3"] = [{"name": official[j], "px": round(float(e[j]), 3)}
                         for j in np.argsort(-e)[:3]]
        rec["best3"] = [{"name": official[j], "px": round(float(e[j]), 3)}
                        for j in np.argsort(e)[:3]]
        out["by_k"][k] = rec
    return out


# ---------------------------------------------------------------- main
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--slp-root", default="D:/Research-Datasets/SLP/v2022")
    ap.add_argument("--slp-code", default="D:/Research-Datasets/SLP/code-bf849fb/data/SLP_RD.py")
    ap.add_argument("--subjects", default="1,50,102")
    ap.add_argument("--out", default=os.path.join(DEST, "R75MAP.json"))
    a = ap.parse_args()

    if not os.path.exists(NPZ):
        raise SystemExit("缺少缓存 %s —— 本脚本需要本地缓存；没有就报'未验证'，不要猜" % NPZ)

    off = official_joints(a.slp_code)
    official = off["joints_14"] if off else None
    print("官方名序：", official)

    cache, ds = trace_cache(a.slp_root, [int(x) for x in a.subjects.split(",")], official)
    geo = geometry(ds, official)

    out = {"round": "R75", "kind": "errata-map",
           "official": off,
           "official_status": ("已验证（读自官方代码）" if off else
                               "未验证（找不到官方代码文件；本文件不改写名序）"),
           "cache": cache,
           "geometry": geo,
           "model": model_wiring(official) if official else {"status": "未验证（缺官方名序）"},
           "per_joint": per_joint(official) if official else {"status": "未验证"},
           "figures": {"figdata_keys": list(json.load(open(
               os.path.join(ROOT, "_release", "FIGDATA72.json"), encoding="utf-8")).keys()),
               "joint_named_panels": 0,
               "note": "F1–F9 全部是聚合量或布局/方法维，不含关节维 ⇒ 图数据本身不受标签影响；"
                       "受影响的是文字图注里的关节名。"},
           "r67_caveat_original": R67_CAVEAT}

    # 两种校验机制：分开登记，缺对照数组就写"未验证"
    rec = json.load(open(DATA_SPLITS, encoding="utf-8"))
    ma = {"mechanism": "M-A 原归档核对（字节级）",
          "target": "slp_cache.npz",
          "expected_sha256": rec.get("data_sha256"),
          "actual_sha256": cache["sha256"],
          "expected_size": rec.get("data_size"),
          "actual_size": cache["size"],
          "verdict": ("一致" if cache["sha256"] == rec.get("data_sha256")
                      and cache["size"] == rec.get("data_size") else "不一致"),
          "note": "只回答'这个文件是不是当年那一个'，不验证内容正确性。"}
    rb = cache["rebuild"]
    mb = {"mechanism": "M-B 重建核对（数组级）",
          "scope": "%d/%d 受试者（%s）" % (len(rb["subjects"]), 102,
                                          ",".join(str(s["sid"]) for s in rb["subjects"]
                                                   if "sid" in s)),
          "J_exact": "%d/%d" % (rb["j_exact"], rb["j_total"]),
          "V_exact": "%d/%d" % (rb["v_exact"], rb["v_total"]),
          "P_exact": "%d/%d" % (rb["p_exact"], rb["p_total"]),
          "verdict": ("部分一致（本机抽样）" if rb["j_exact"] == rb["j_total"]
                      and rb["p_exact"] == rb["p_total"] else "不一致"),
          "full_102_subjects": "未验证（本轮未重跑全量；R74 记录为逐数组一致，但本轮无"
                               "独立对照数组，不据此放行）",
          "why_two": "M-A 的哈希会被 NumPy/zlib 版本改变（R74 实测 21eb6963… vs f1d97088…），"
                     "所以'哈希不同'不能判错；M-B 的数组比对才判内容。两条互不替代。"}
    out["verification"] = {"M_A_archive": ma, "M_B_rebuild": mb,
                           "M_C_weights": {"mechanism": "原归档核对（MODEL_INDEX 哈希）",
                                           "rebuild": "不可重建（权重是本项目训练产物）",
                                           "verdict": "未验证（只能核哈希；不得写成'已复现训练'）"}}
    jd(a.out, out)
    print("saved", os.path.relpath(a.out, ROOT))
    print("单调性：官方 %d 违例 / %d 步；自拟 %d 违例 / %d 步"
          % (len(geo["official"]["violations"]), geo["official"]["n_steps"],
             len(geo["legacy"]["violations"]), geo["legacy"]["n_steps"]))
    print("左右行差均值：官方 %.2f px vs 自拟 %.2f px"
          % (geo["official"]["lr_mean_abs_d_row"], geo["legacy"]["lr_mean_abs_d_row"]))
    print("M-A", ma["verdict"], "| M-B", mb["verdict"], mb["scope"])


if __name__ == "__main__":
    main()

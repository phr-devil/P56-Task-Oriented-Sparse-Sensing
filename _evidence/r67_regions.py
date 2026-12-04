# -*- coding: utf-8 -*-
r"""R67-D 辅助 · 区域语义标注（把 0..71 的区域号翻译成"哪块身体"）

规则（数据驱动，不用先验解剖知识）：
  对每个区域 r，统计**训练帧**中落在该区域内的关节比例，
  取最大者作为该区域的"主导关节"（dominant），并给出前三名与占比。
  同时给出区域中心在压力栅格上的坐标（行/列），以及平均压力能量。

据此可以回答"输出的是哪块区域"——布局设计的可读性前提。

产物：r62_out/REGION67.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP                 # noqa: E402
import r56_lib as L                     # noqa: E402
import r65_layout as LY                 # noqa: E402
from r55_data import JOINT_NAMES, NJ     # noqa: E402

DEST = LY.DEST
NRG = LY.NRG
NR, NC = SP.NR, SP.NC


def main():
    ds = L.Data()
    res = {"grid": {"rows": int(ds.P.shape[1]), "cols": int(ds.P.shape[2]),
                    "n_regions": NRG, "regions_per_row": NC},
           "joint_names": JOINT_NAMES,
           "caveat": ("数据集 14 通道标签**不构成一致的运动链**（示例：Head 行 153 > Neck 123 > "
                      "Thorax 96，但 Hip 122 > LThigh 152 > LShin 61 非单调）；"
                      "故本表只把 'dominant' 当作**通道亲和**，不当解剖学结论。"),
           "regions": {}}
    # 全数据集统计（语义标注不需要受试者隔离：只用真值几何）
    rows, cols = ds.J[:, :, 1], ds.J[:, :, 0]
    vis = ds.V > 0
    ri = np.clip((rows / (ds.P.shape[1] / NR)).astype(int), 0, NR - 1)
    ci = np.clip((cols / (ds.P.shape[2] / NC)).astype(int), 0, NC - 1)
    rid = ri * NC + ci
    cnt = np.zeros((NJ, NRG), float)
    for j in range(NJ):
        m = vis[:, j]
        cnt[j] = np.bincount(rid[m, j], minlength=NRG)
    frac = cnt / np.maximum(cnt.sum(0, keepdims=True), 1e-9)
    energy = SP.region_energy(ds.P).mean(0)

    for r in range(NRG):
        i, j = divmod(r, NC)
        order = np.argsort(-frac[:, r])[:3]
        res["regions"][str(r)] = {
            "row": i, "col": j,
            "row_px": [int(SP.RB[i]), int(SP.RB[i + 1])],
            "col_px": [int(SP.CB[j]), int(SP.CB[j + 1])],
            "center": [float(LY._CEN[r][0]), float(LY._CEN[r][1])],
            "dominant_channel": int(order[0]),
            "dominant": JOINT_NAMES[int(order[0])],
            "dominant_frac": float(frac[order[0], r]),
            "top3": [JOINT_NAMES[int(x)] for x in order],
            "top3_frac": [float(frac[x, r]) for x in order],
            "energy": float(energy[r]),
            "width": int(SP.RB[i + 1] - SP.RB[i]), "height": int(SP.CB[j + 1] - SP.CB[j]),
        }
    mn = []
    for j in range(NJ):
        m = vis[:, j]
        mn.append([JOINT_NAMES[j], float(ds.J[m, j, 1].mean()) if m.any() else None])
    res["chain_rows"] = mn
    json.dump(res, open(os.path.join(DEST, "REGION67.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("区域语义（按能量降序前 20）：")
    for r in np.argsort(-energy)[:20]:
        d = res["regions"][str(int(r))]
        print("  r%-2d %-7s %.2f (次:%-7s %.2f)  行 %d 列 %d  energy %.3f"
              % (r, d["dominant"], d["dominant_frac"], d["top3"][1], d["top3_frac"][1],
                 d["row"], d["col"], d["energy"]))
    print("saved REGION67.json")


if __name__ == "__main__":
    main()

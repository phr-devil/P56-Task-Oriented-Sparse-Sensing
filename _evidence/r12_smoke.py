"""S0 全链路冒烟（R12）：3 受试者 × 400 帧，只为跑通代码路径。

**这不是实验结果，数值无任何科学意义。** 目的是在 25 分钟真实运行之前，
把 `run_pb.main` 的每一步（装载→布局→拟合→评价→聚合→summary→manifest→4 个
JSON 落盘）都走一遍，因为 R12 已经在同一函数里发现两处只在真实执行时才暴露的
缺陷（`prov` 使用早于赋值、HDF5 引用少解一层）。

通过 `load_all` 打桩裁小数据；不修改任何生产代码、不改协议、不改门禁。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))

import run_pb  # noqa: E402

N_SUBJ = 3
N_FRAMES = 400

_orig = run_pb.load_all


def _small(cap: bool) -> dict:
    b = _orig(cap)
    data = {}
    for i in range(N_SUBJ):
        recs = []
        for j, xa in b["data"][i]:
            recs.append((j, np.ascontiguousarray(xa[:, :N_FRAMES])))
        data[i] = recs
    b["data"] = data
    b["n_subjects"] = N_SUBJ
    b["n_act"] = len(data[0])
    return b


run_pb.load_all = _small

out = ROOT / "_runs" / "_SMOKE_3subj"
if out.exists():
    import shutil
    shutil.rmtree(out)

sys.argv = ["run_pb.py", "--version", "S0",
            "--arms", "region1,freq,freq_matched",
            "--out", str(out)]
rc = run_pb.main()

if rc == 0:
    import json
    for name in ("per_subject.json", "summary.json", "folds.json", "manifest.json"):
        obj = json.loads((out / name).read_text(encoding="utf-8"))
        n = len(obj) if isinstance(obj, list) else len(obj.keys())
        print(f"  {name:18s} OK  ({'list' if isinstance(obj, list) else 'dict'}, {n} 项)")
print("SMOKE_RC =", rc)
sys.exit(rc)

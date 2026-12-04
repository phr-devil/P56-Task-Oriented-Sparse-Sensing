"""P-B 单折开销探针（R12）。

目的：在实际执行 S0 之前，用**真实数据**测量单次 `recon_ridge` 的耗时，
从而判断预注册设计（22 折 × 21 活动 × 3 臂 = 1386 次常数选择）在本机是否可完成。

这不是实验结果，不产出任何指标；只用于决定"直接跑"还是"如实报告不可行"。
门禁仍必须先通过（探针本身不绕门禁，只在 preflight 放行后才应被使用）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))

import protocol as P          # noqa: E402
import run_pb                 # noqa: E402
import preflight              # noqa: E402


def main() -> int:
    fails = preflight.check(version="S0", arms=("region1", "freq", "freq_matched"))
    if fails:
        print("PREFLIGHT REFUSED")
        for f in fails:
            print(" -", f)
        return 2

    t0 = time.time()
    bundle = run_pb.load_all(cap=P.VERSIONS["S0"]["cap"])
    data, region_pos = bundle["data"], bundle["region_pos"]
    ns = bundle["n_subjects"]
    print(f"load_all: {time.time() - t0:.1f}s  subjects={ns}  "
          f"records={sum(len(v) for v in data.values())}")

    n_frames = sum(xa.shape[1] for v in data.values() for (_, xa) in v)
    print(f"total frames = {n_frames}")

    s_star = 0
    train = [s for s in range(ns) if s != s_star]
    t1 = time.time()
    x_tr = {s: np.hstack([xa for (_, xa) in data[s]]) for s in train}
    print(f"hstack train: {time.time() - t1:.1f}s  "
          f"cols={sum(v.shape[1] for v in x_tr.values())}  "
          f"mem={sum(v.nbytes for v in x_tr.values()) / 1e6:.0f} MB")

    cells_tr = [xa for s in train for (_, xa) in data[s]]
    _, layouts, _, _ = run_pb.fold_hotness(cells_tr, region_pos,
                                           ["region1", "freq", "freq_matched"])

    j = 0
    xa_te = data[s_star][j][1]
    print(f"test record {(s_star, j)}: {xa_te.shape}")

    for arm in ["region1", "freq", "freq_matched"]:
        sel = layouts[arm]
        y_tr = {s: x_tr[s][sel, :] for s in train}
        y_te = xa_te[sel, :]
        t = time.time()
        pred, info = run_pb.recon_ridge(x_tr, y_tr, y_te)
        dt = time.time() - t
        print(f"  recon_ridge[{arm}]: {dt:.1f}s  alpha={info['alpha']}  "
              f"pred={pred.shape}")

    single = time.time() - t1
    calls = 22 * 21 * 3
    print(f"\n单折（21 活动 × 3 臂）粗估 = {single * 21:.0f}s")
    print(f"全量 {calls} 次调用的下界粗估 = {single * 21 * 22 / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

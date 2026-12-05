# -*- coding: utf-8 -*-
r"""R75 · 修订前后一致性复核（同一权重 + 固定样本）

只读、零训练。做的事：
  1. 记录 30 个冻结权重的 sha256（逐文件）与 state_dict 张量指纹；
  2. 在固定样本上（fold F 的 2,000 测试帧，采样规则 `LY.spread` 确定性）
     对固定布局（`ORD67_fF.json[orders][task_plain]` 的前 k 项）跑评估侧模型，
     保存**逐帧** 14 关节平均误差与汇总指标；
  3. 把逐帧误差的字节 sha256 写进结果 —— 换个 checkout（R74 基线 vs R75 分支）
     重跑，这个哈希必须相同。

判据：哈希相同 = 预测逐位一致；汇总指标相同 = 报告数字不受本轮修订影响。
若不同，如实报"不一致"，不要调容忍度。

用法：
  python _evidence/r75_fixed.py --fold 0 --frames 2000 --threads 5 --out _release/R75_FIXED.json
"""
import argparse
import hashlib
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

DEST = os.path.join(HERE, "r62_out")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jd(p, o):
    with io.open(p, "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "_release", "R75_FIXED.json"))
    a = ap.parse_args()

    import torch
    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(0)
    np.random.seed(0)

    import r69_lib as S

    # ---- 1) 权重指纹（只针对 MODEL_INDEX 登记的 30 个冻结权重）
    idx = json.load(open(os.path.join(ROOT, "_release", "MODEL_INDEX.json"),
                         encoding="utf-8"))
    w = []
    for it in idx["files"]:
        p = os.path.join(ROOT, it["path"])
        w.append({"file": os.path.basename(it["path"]), "role": it["role"],
                  "sha256": sha(p), "size": os.path.getsize(p),
                  "matches_index": sha(p) == it["sha256"]})
    net_p = os.path.join(DEST, "JAPI3_rep_m_f%d.pt" % a.fold)
    sd = torch.load(net_p, map_location="cpu")
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(np.ascontiguousarray(sd[k].numpy()).tobytes())
    sd_fp = h.hexdigest()

    # ---- 2) 固定样本 + 固定布局（cache_path=None ⇒ 强制真实前向，不吃磁盘缓存）
    import r56_lib as L
    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    tside = S.Side(ds, [("JAPI3_rep_m_f%d.pt" % a.fold, te, tr)], a.frames, None,
                   tag="r75t")
    meta = {"n_test_frames": int(len(tside.idx)), "n_test_subj": int(len(tside.usid))}
    order = json.load(open(os.path.join(DEST, "ORD67_f%d.json" % a.fold),
                           encoding="utf-8"))["orders"]["task_plain"]
    layout = order[:a.k]
    fe = tside.frame_err(layout, None)          # 逐帧 14 关节平均（px）
    st = tside.stats(layout, None)

    body = np.ascontiguousarray(np.asarray(fe, dtype=np.float64))
    res = {
        "round": "R75", "purpose": "修订前后一致性（文档级勘误不得改动任何预测）",
        "fold": a.fold, "k": a.k, "layout": layout,
        "threads": a.threads, "n_frames": int(len(body)),
        "n_subjects": int(len(np.unique(tside.sid))),
        "weights": {"n": len(w), "files": w, "eval_model": "JAPI3_rep_m_f%d.pt" % a.fold,
                    "state_dict_sha256": sd_fp},
        "frame_err_sha256": hashlib.sha256(body.tobytes()).hexdigest(),
        "frame_err_head": [float(x) for x in body[:5]],
        "metrics": {"err_px": float(st["err"]), "q90_subject_px": float(st["q90"]),
                    "worst_subject_px": float(st["worst"]),
                    "n_frames": int(len(body))},
        "meta": {k: (float(v) if isinstance(v, (int, float, np.floating)) else
                     (int(v) if isinstance(v, (np.integer,)) else "见 r69_lib.make_sides"))
                 for k, v in meta.items()},
        "note": "frame_err_sha256 是判据：不同 checkout 用同一脚本重跑必须逐位相同。",
    }
    jd(a.out, res)
    print(json.dumps({"fold": a.fold, "k": a.k, "layout": layout,
                      "err_px": round(res["metrics"]["err_px"], 4),
                      "frame_err_sha256": res["frame_err_sha256"][:16],
                      "sd_sha256": sd_fp[:16]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""R77-B · 拓扑 × 预处理受控训练矩阵（L0 / L1 / A1 / I1）。

四个模型**只差两个因子**，其余全部固定（架构宽度、参数量、损失、预算调度、
布局采样、训练帧数、优化器、epoch、随机种子）：

| 模型 | 拓扑 | 预处理 |
|---|---|---|
| L0 | legacy（固定索引） | **全局** mu/sd（=R55–R72 历史口径） |
| L1 | legacy | 训练折独立 mu/sd |
| A1 | anatomical（13 边解剖树） | 训练折独立 mu/sd |
| I1 | independent（不读父/祖父） | 训练折独立 mu/sd |

- L0 vs L1 ⇒ **归一化口径**的实际影响（同一拓扑、同一训练流程）。
- L1 vs A1 ⇒ **正确人体拓扑**是否优于错误索引结构。
- A1 vs I1 ⇒ **有链**是否优于**无链**。

`anatomical` 的 13 条边里 11 条是直接骨段，2 条是 `Thorax–Hip` 代理边
（`spine_proxy`），**不得**宣称 13 条全是骨段。

用法
----
>>> python r77b_train.py --seeds 0,1,2 --workers 3
>>> python r77b_train.py --variants L0 --folds 0 --seeds 0      # 单跑
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CKPT_DIR = os.path.join(HERE, "r77b_ckpt")
DEST = os.path.join(HERE, "r62_out")
VARIANTS = {
    "L0": {"topo": "legacy", "prep": "global"},
    "L1": {"topo": "legacy", "prep": "fold"},
    "A1": {"topo": "anatomical", "prep": "fold"},
    "I1": {"topo": "independent", "prep": "fold"},
}


def global_prep(ds, tr, fold):
    """L0 专用：mu/sd 用**全数据集**（历史口径），先验/能量仍只用训练折。

    这样 L0 与 L1 的差别**只有** mu/sd/x0 的拟合集合。
    """
    import r77_prep as PR
    p = PR.fit_from_ds(ds, tr, fold, "legacy_global")
    p.mu = float(ds.mu)
    p.sd = float(ds.sd)
    p.x0 = float((0.0 - ds.mu) / ds.sd)
    return p


def one_run(variant, fold, seed, epochs, threads, budget_ks, center_p):
    import torch
    import r56_lib as L
    import r77_prep as PR
    import r77_train as T

    name = "%s_f%d_s%d" % (variant, fold, seed)
    ck = os.path.join(CKPT_DIR, name + ".pt")
    cd = os.path.join(CKPT_DIR, name + ".json")
    if os.path.exists(ck) and os.path.exists(cd):
        return {"name": name, "status": "skip"}

    ds = L.Data()
    tr, te = ds.folds(5, 0)[fold]
    cfg = VARIANTS[variant]
    prep = (global_prep(ds, tr, fold) if cfg["prep"] == "global"
            else PR.fit_from_ds(ds, tr, fold, "outer_train"))
    net, info = T.train_japi(ds, tr, prep, topo=cfg["topo"], seed=seed,
                             epochs=epochs, threads=threads,
                             budget_ks=budget_ks, center_p=center_p, verbose=False)
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.save(net.state_dict(), ck)
    card = T.TrainCard(
        name=name, variant=variant, topo=cfg["topo"], prep_mode=cfg["prep"],        fold=fold, seed=seed, epochs=epochs, budget_ks=list(budget_ks),
        center_p=center_p, n_train=int(len(tr)), n_test=int(len(te)),
        train_subjects_sha=T._sha_arr(np.unique(ds.sid[tr])),
        test_subjects_sha=T._sha_arr(np.unique(ds.sid[te])),
        preproc=prep.to_dict(), params=info["params"],
        seconds=info["seconds"], loss_hist=info["hist"],
        measurement={"kind": "full", "source": "xn(log1p fold-preproc)",
                     "layout_policy": "sample(k∈budget_ks, center_p=%.2f)" % center_p},
        note=("L0 使用全局 mu/sd（历史口径），其余三种用训练折参数"
              if variant == "L0" else "训练折独立预处理"),
    ).seal()
    card.save(cd)
    return {"name": name, "status": "done", "seconds": info["seconds"],
            "final_loss": info["hist"][-1], "params": info["params"]}


def _work(job):
    try:
        return one_run(*job)
    except Exception:
        return {"name": "%s_f%d_s%d" % job[:3], "status": "error",
                "trace": traceback.format_exc()[-800:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="L0,L1,A1,I1")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--budget-ks", default="1,2,4,8,12,16,24")
    ap.add_argument("--center-p", type=float, default=0.5)
    a = ap.parse_args()
    vs = a.variants.split(",")
    fs = [int(x) for x in a.folds.split(",")]
    ss = [int(x) for x in a.seeds.split(",")]
    bks = tuple(int(x) for x in a.budget_ks.split(","))
    jobs = [(v, f, s, a.epochs, a.threads, bks, a.center_p)
            for v in vs for f in fs for s in ss]
    print("jobs:", len(jobs), "workers:", a.workers, "threads:", a.threads, flush=True)
    t0 = time.time()
    out = []
    if a.workers <= 1:
        for j in jobs:
            r = _work(j)
            print(r.get("name"), r.get("status"), round(r.get("seconds", 0), 0), flush=True)
            out.append(r)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(_work, j): j for j in jobs}
            for k, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                print("[%d/%d] %s %s %.0fs" % (k, len(jobs), r.get("name"),
                                               r.get("status"), r.get("seconds", 0)),
                      flush=True)
                out.append(r)
    bad = [r for r in out if r["status"] == "error"]
    print("done in %.0fs; errors=%d" % (time.time() - t0, len(bad)), flush=True)
    for b in bad:
        print(b["name"], b["trace"], flush=True)
    os.makedirs(DEST, exist_ok=True)
    with open(os.path.join(DEST, "R77B_TRAINLOG.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump({"jobs": out, "variants": VARIANTS,
                   "budget_ks": list(bks), "center_p": a.center_p,
                   "seconds_total": round(time.time() - t0, 1)},
                  f, ensure_ascii=False, indent=1)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())

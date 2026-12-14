# -*- coding: utf-8 -*-
"""R77 · 一次性验证：legacy 拓扑与 R76 基线前向逐位一致；三模式可构造可前向。

不入 CI（需要冻结权重 + 数据缓存）。结果写 _evidence/r62_out/R77TOPO.json。
"""
import importlib.util
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r55_sparse as SP        # noqa: E402
import r55_data as D           # noqa: E402
import r56_lib as L            # noqa: E402
import r63_japi3 as NEW        # noqa: E402
import r77_semantics as SEM    # noqa: E402

REF_PATH = os.environ.get(
    "R77_REF", r"C:/Users/user/AppData/Local/Temp/r77ref/r63_ref.py")


def load_ref():
    spec = importlib.util.spec_from_file_location("r63_ref", REF_PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ds = L.Data()   # 带 xn（全数据集归一化，R77 已在 r77_prep 中改为折内拟合）
    tr, te = ds.folds(5, 0)[0]
    out = {"ds": {"n": int(ds.n), "subjects": int(len(np.unique(ds.sid)))},
           "fold": 0, "n_test": int(len(te))}

    # 固定样本（与 r75_fixed 同口径：spread 抽样）
    rng = np.random.RandomState(7721)
    take = np.sort(rng.choice(len(te), size=min(32, len(te)), replace=False))
    idx = te[take]
    meanE = SP.region_energy(ds.P[tr])
    layout = [38, 40, 9, 21]
    torch.manual_seed(0)
    inp, rr, gt, vis = NEW.make_batch(ds, idx, 4 / 72.0, "center", rng, meanE, layout=layout)
    prior = torch.from_numpy(NEW.build_prior(ds, tr))

    ref = load_ref()
    res = {}
    for tag, mod in (("ref", ref), ("new_legacy", NEW)):
        torch.manual_seed(0)
        net = mod.JAPI(w=32, ablate="ionly", rgrid=3)
        net.refine = False
        sd = torch.load(os.path.join(HERE, "r62_out", "JAPI3_rep_m_f0.pt"), map_location="cpu")
        miss = net.load_state_dict(sd, strict=False)
        net.eval()
        with torch.no_grad():
            y, ls, w, _ = net(inp, rr.sum(1) / 72.0, rr, prior)
        res[tag] = {"y": y.numpy(), "ls": ls.numpy(), "w": w.numpy(),
                    "missing": list(miss.missing_keys), "unexpected": list(miss.unexpected_keys),
                    "n_params": int(sum(p.numel() for p in net.parameters()))}
        print("%-10s params=%d missing=%d unexpected=%d"
              % (tag, res[tag]["n_params"], len(miss.missing_keys), len(miss.unexpected_keys)))

    a, b = res["ref"], res["new_legacy"]
    dy = float(np.abs(a["y"] - b["y"]).max())
    dls = float(np.abs(a["ls"] - b["ls"]).max())
    dw = float(np.abs(a["w"] - b["w"]).max())
    out["legacy_equivalence"] = {
        "max_abs_dy": dy, "max_abs_dls": dls, "max_abs_dw": dw,
        "bitwise_equal": bool(np.array_equal(a["y"], b["y"])),
        "n_params_ref": a["n_params"], "n_params_new": b["n_params"],
        "same_state_dict_keys": a["n_params"] == b["n_params"],
        "missing_keys": a["missing"], "unexpected_keys": a["unexpected"],
        "verdict": "PASS" if (dy == 0.0 and dls == 0.0 and dw == 0.0) else "FAIL",
    }
    print("legacy equivalence:", out["legacy_equivalence"]["verdict"],
          "max|dy|=%.3e" % dy)

    # 三模式可构造/可前向 + 拓扑报告
    out["modes"] = {}
    for m in SEM.TOPO:
        torch.manual_seed(0)
        net = NEW.JAPI(w=32, ablate="ionly", rgrid=3, topo=m)
        net.refine = True
        net.eval()
        with torch.no_grad():
            y, ls, w, _ = net(inp, rr.sum(1) / 72.0, rr, prior)
        out["modes"][m] = {
            "order": list(net.order), "parent": {str(k): v for k, v in net.parent.items()},
            "grand": {str(k): v for k, v in net.grand.items()},
            "distal": list(net.distal), "dirj": list(net.dirj),
            "out_shape": list(y.shape), "finite": bool(torch.isfinite(y).all()),
            "mean_abs": float(y.abs().mean()),
        }
        print("mode %-12s shape=%s finite=%s dirj=%d"
              % (m, list(y.shape), bool(torch.isfinite(y).all()), len(net.dirj)))

    # independent 模式必须对"父/祖父"无依赖：改 PARENT 不应改变前向
    net = NEW.JAPI(w=32, ablate="ionly", rgrid=3, topo="independent")
    net.refine = False
    net.eval()
    with torch.no_grad():
        y1, _, _, _ = net(inp, rr.sum(1) / 72.0, rr, prior)
    net.parent = {j: (j + 1) % 14 for j in range(14)}
    net.grand = {j: (j + 2) % 14 for j in range(14)}
    with torch.no_grad():
        y2, _, _, _ = net(inp, rr.sum(1) / 72.0, rr, prior)
    out["independent_parent_invariance"] = {
        "max_abs_diff": float((y1 - y2).abs().max()),
        "verdict": "PASS" if torch.equal(y1, y2) else "FAIL",
    }
    print("independent invariant to parent table:",
          out["independent_parent_invariance"]["verdict"])

    p = os.path.join(HERE, "r62_out", "R77TOPO.json")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()

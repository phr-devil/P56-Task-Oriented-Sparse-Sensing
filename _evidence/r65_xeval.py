# -*- coding: utf-8 -*-
"""R65-C 补充 · 交叉评估：把任意已保存的布局序列放到**同一评估帧集**上重评。

用途：R63（LAYOUT3.json，限制候选=能量前 16、顺序取帧）报"task 贪心 −2.8%"，
      R65（全 72 候选、跨受试者取帧）却报"+1.3%~+2.9%"。两者选点不同、评估帧也不同。
      本脚本固定评估集，只变布局序列 ⇒ 把"选点差异"与"评估集差异"分开。

用法：
  python r65_xeval.py --fold 0 --threads 4 --eval-frames 900 \
      --orders r63=r62_out/LAYOUT3.json:energy,task,taskred \
      --orders r65=r62_out/LAYOUT65_f0_c72_spread.json:energy,task,rwv,dwc,mode \
      --ks 1,2,3,4,6,10 --out XEVAL_f0.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP           # noqa: E402
import r56_lib as L               # noqa: E402
import r63_japi3 as J3            # noqa: E402
import r65_layout as LY           # noqa: E402

DEST = LY.DEST
NRG = LY.NRG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--base", default="rep_m")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-frames", type=int, default=900, dest="eval_frames")
    ap.add_argument("--frame-mode", default="spread", choices=("spread", "head"),
                    dest="frame_mode")
    ap.add_argument("--orders", action="append", default=[],
                    help="组名=文件:字段,字段  文件可为相对 r62_out 的名字")
    ap.add_argument("--ks", default="1,2,3,4,6,10")
    ap.add_argument("--save-frames", action="store_true", dest="save_frames",
                    help="保存逐帧误差，供受试者级配对自助")
    ap.add_argument("--out", default="XEVAL.json")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(0)
    np.random.seed(0)

    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    prior = torch.from_numpy(J3.build_prior(ds, tr))

    net = J3.JAPI(w=32, ablate="ionly", rgrid=3)
    net.refine = False
    net.load_state_dict(torch.load(os.path.join(DEST, "JAPI3_%s_f%d.pt" % (a.base, a.fold)),
                                   map_location="cpu"), strict=False)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)

    ev_idx = te[:a.eval_frames] if a.frame_mode == "head" else LY.spread(te, a.eval_frames)
    pe = LY.Probe(net, ds, ev_idx, prior, meanE,
                  os.path.join(DEST, "CACHE65_x_f%d.npz" % a.fold), tag="ev")
    print("[fold %d] eval %d frames / %d subj (%s)"
          % (a.fold, len(ev_idx), len(np.unique(ds.sid[ev_idx])), a.frame_mode), flush=True)

    orders, meta = {}, {}
    for spec in a.orders:
        gname, rest = spec.split("=", 1)
        fname, fields = rest.split(":", 1)
        path = fname if os.path.isabs(fname) else os.path.join(DEST, fname)
        blob = json.load(open(path, encoding="utf-8"))
        holder = blob["orders"] if "orders" in blob else blob["layouts"]
        for f in fields.split(","):
            if f in holder:
                orders["%s/%s" % (gname, f)] = [int(x) for x in holder[f]]
        meta[gname] = {"file": os.path.basename(path)}

    KS = [int(x) for x in a.ks.split(",")]
    res = {"fold": a.fold, "frame_mode": a.frame_mode, "n_eval": int(len(ev_idx)),
           "meta": meta, "eval": {}}
    if a.save_frames:
        res["subj"] = [int(x) for x in ds.sid[ev_idx]]
    for k in KS:
        row = {}
        for name, order in orders.items():
            st = pe.stats(order[:k])
            row[name] = {"err": st["mean"], "union": len(set(order[:k])),
                         "per_joint": st["ej"].tolist(),
                         "layout": order[:k]}
            if a.save_frames:
                row[name]["frame_err"] = pe.frame_err(order[:k])
        ref = "r63/energy" if "r63/energy" in row else list(row)[0]
        be = row[ref]["err"]
        for name in row:
            row[name]["rel_vs_%s_pct" % ref.replace("/", "_")] = (row[name]["err"] / be - 1) * 100
        res["eval"]["k%d" % k] = row
        print("  k=%-2d (ref %s)" % (k, ref), flush=True)
        for name in row:
            print("      %-14s %.5f  %+6.2f%%" % (name, row[name]["err"],
                                                  (row[name]["err"] / be - 1) * 100), flush=True)
    pe.flush()
    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved %s" % a.out, flush=True)


if __name__ == "__main__":
    main()

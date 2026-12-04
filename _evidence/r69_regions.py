# -*- coding: utf-8 -*-
r"""R69 · T3 纵向不对称的机制探针（有限差分）。

两类差分：
  A 单区差分（k=1 体制）：对 72 个区域各评 {r}、{r−1}、{r+1}（行方向），
    得到逐区域的"位移损伤" w(r,±1) = err(r±1) − err(r)。
  B 布局内差分（工作体制）：对参考布局 L* 的每个 r∈L*，评 L*、L*(r→r−1)、L*(r→r+1)，
    得到 in-layout 损伤，用来检验 A 的可加性。

同时落盘**标签无关**特征：区域内能量、上下行能量落差、面积、行/列、语义标签。
输出 REG69_f{F}.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r69_lib as K                # noqa: E402
import r55_sparse as SP            # noqa: E402

DEST = K.DEST


def feat_table(meanE, parts):
    out = {}
    for r in range(K.NRG):
        i, j = divmod(r, K.NC)
        up = (i - 1) * K.NC + j if i - 1 >= 0 else None
        dn = (i + 1) * K.NC + j if i + 1 < K.NR else None
        out[r] = {"row": i, "col": j, "part": parts.get(str(r), {}).get("dominant", "?"),
                  "energy": float(meanE[r]),
                  "area": int(SP.RMASK[r].sum()),
                  "e_up": float(meanE[up]) if up is not None else None,
                  "e_dn": float(meanE[dn]) if dn is not None else None,
                  "grad_up": float(meanE[r] - meanE[up]) if up is not None else None,
                  "grad_dn": float(meanE[r] - meanE[dn]) if dn is not None else None,
                  "nb_mean": float(np.mean([meanE[x] for x in
                                            ([up] if up is not None else []) +
                                            ([dn] if dn is not None else [])]))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--test-frames", type=int, default=2000, dest="test_frames")
    ap.add_argument("--inner-frames", type=int, default=400, dest="inner_frames")
    ap.add_argument("--kref", type=int, default=12)
    ap.add_argument("--nref", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    F = a.fold
    t0 = time.time()
    ds, tr, te, dside, tside, meta = K.make_sides(F, threads=a.threads,
                                                  test_frames=a.test_frames,
                                                  inner_frames=a.inner_frames)
    meanE = meta["meanE"]
    try:
        parts = json.load(open(os.path.join(DEST, "REGION67.json"), encoding="utf-8"))["regions"]
    except Exception:
        parts = {}
    feats = feat_table(meanE, parts)
    res = {"fold": F, "kref": a.kref, "regions": {}, "refs": []}

    # ---------- A 单区差分
    for r in range(K.NRG):
        rec = {"feat": feats[r]}
        for side_name, side in (("D", dside), ("T", tside)):
            lay = [r]
            rec[side_name] = {"nom": side.stats(lay, None)["err"]}
            for tag, dr in (("up", -1), ("dn", 1)):
                i, j = divmod(r, K.NC)
                i2 = i + dr
                if 0 <= i2 < K.NR:
                    rec[side_name][tag] = side.stats([i2 * K.NC + j], None)["err"]
                else:
                    rec[side_name][tag] = None
        res["regions"][str(r)] = rec
        if (r + 1) % 12 == 0:
            print("  单区 %2d/72  %.0fs" % (r + 1, time.time() - t0), flush=True)
            dside.flush()
            tside.flush()

    # ---------- B 布局内差分
    refs = []
    p = os.path.join(DEST, "E69_f%d.json" % F)
    if os.path.exists(p):
        d = json.load(open(p, encoding="utf-8"))["k"]["k%d" % a.kref]
        pool = sorted(d["pool"], key=lambda r: r["D_nom"])[:a.nref]
        refs = [r["layout"] for r in pool]
    if not refs:
        refs = [[int(x) for x in json.load(
            open(os.path.join(DEST, "ORD66_f%d.json" % F), encoding="utf-8"))["orders"]["energy"][:a.kref]]]
    for li, lay in enumerate(refs):
        rec = {"layout": lay}
        for side_name, side in (("D", dside), ("T", tside)):
            blk = {"nom": side.stats(lay, None)["err"], "per_region": {}}
            for r in lay:
                i, j = divmod(int(r), K.NC)
                row = {"r": int(r)}
                for tag, dr in (("up", -1), ("dn", 1)):
                    i2 = i + dr
                    if not (0 <= i2 < K.NR):
                        row[tag] = None
                        continue
                    r2 = i2 * K.NC + j
                    if r2 in lay:            # 落到已占区域：视为合并，跳过
                        row[tag] = None
                        continue
                    l2 = [int(x) for x in lay]
                    l2[l2.index(int(r))] = r2
                    row[tag] = side.stats(l2, None)["err"]
                blk["per_region"][str(r)] = row
            rec[side_name] = blk
        res["refs"].append(rec)
        print("  参考布局 %d/%d  %.0fs" % (li + 1, len(refs), time.time() - t0), flush=True)

    dside.flush()
    tside.flush()
    res["timing_s"] = round(time.time() - t0, 1)
    name = a.out or ("REG69_f%d.json" % F)
    json.dump(res, open(os.path.join(DEST, name), "w", encoding="utf-8"), ensure_ascii=False)
    print("saved %s  %.0fs" % (name, time.time() - t0))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""R55 | BedPress 有界抽取：13 受试者 x 5 床垫 x 1 试次，均匀采样成紧凑缓存

原始: _data_staging/R55/BedPress/P0xx.tar.gz（Zenodo 10.5281/zenodo.21714898, CC BY 4.0）
每帧: pressure/xxxxxx.png 64x26 uint8；label/centroid/xxxxxx.pkl -> 11x2 压力栅格质心
输出: _data_staging/R55/bedpress_cache.npz  P(n,26,64) C(n,11,2) sid matt frm
"""
import argparse
import io
import json
import os
import pickle
import tarfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "_data_staging", "R55", "BedPress")
OUT = os.path.join(ROOT, "_data_staging", "R55", "bedpress_cache.npz")


def one_shard(path, trial="T1", stride=10, cap=None):
    Ps, Cs, S, M, F = [], [], [], [], []
    sid = int(os.path.basename(path)[1:4])
    with tarfile.open(path) as tf:
        names = tf.getnames()
        pres = [n for n in names if n.endswith(".png") and ("/%s/" % trial) in n]
        # 结构: P001-M1/T1/align/pressure/000000.png
        by_m = {}
        for n in pres:
            m = n.split("/")[0].split("-")[-1]
            by_m.setdefault(m, []).append(n)
        for m in sorted(by_m):
            fl = sorted(by_m[m])[::stride]
            if cap:
                fl = fl[:cap]
            for n in fl:
                a = np.array(Image.open(io.BytesIO(tf.extractfile(n).read())))
                lab = n.replace("/pressure/", "/label/centroid/").replace(".png", ".pkl")
                try:
                    c = pickle.loads(tf.extractfile(lab).read())["centroids"]
                except Exception:
                    continue
                Ps.append(a.astype(np.uint8))
                Cs.append(np.asarray(c, np.float32))
                S.append(sid)
                M.append(int(m[1:]))
                F.append(int(n.split("/")[-1][:-4]))
    return np.stack(Ps), np.stack(Cs), np.array(S, np.int16), np.array(M, np.int8), np.array(F, np.int16)


def main(a):
    P, C, S, M, F = [], [], [], [], []
    for i in range(1, 14):
        p = os.path.join(SRC, "P%03d.tar.gz" % i)
        if not os.path.exists(p):
            print("missing", p, flush=True)
            continue
        try:
            r = one_shard(p, a.trial, a.stride, a.cap)
        except Exception as exc:
            print("FAIL", i, exc, flush=True)
            continue
        P.append(r[0]); C.append(r[1]); S.append(r[2]); M.append(r[3]); F.append(r[4])
        print("P%03d: %d frames, %d mattresses" % (i, len(r[0]), len(np.unique(r[3]))), flush=True)
    out = dict(P=np.concatenate(P), C=np.concatenate(C), sid=np.concatenate(S),
               matt=np.concatenate(M), frm=np.concatenate(F))
    np.savez_compressed(OUT, **out)
    meta = {"n": int(len(out["P"])), "subjects": int(len(np.unique(out["sid"]))),
            "mattresses": sorted(int(x) for x in np.unique(out["matt"])),
            "shape": list(out["P"].shape[1:]), "centroids": int(out["C"].shape[1]),
            "src": "Zenodo 10.5281/zenodo.21714898 (CC BY 4.0)",
            "sha256": __import__("hashlib").sha256(open(OUT, "rb").read()).hexdigest()}
    with open(os.path.join(ROOT, "_data_staging", "R55", "bedpress_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trial", default="T1")
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--cap", type=int, default=120)
    main(p.parse_args())

# -*- coding: utf-8 -*-
"""R55C | 抽取 BedPress 的 SMPL 逐帧参数（T1 试次）

label/smpl_params_aligned.pkl: dict(betas(2015,10), body_pose(2015,69),
                                   global_orient(2015,3), transl(2015,3))
输出: bedpress_smpl.npz  sid(n,), matt(n,), frm(n,), bp(n,69), go(n,3), tr(n,3), betas(n,10)
"""
import io
import json
import os
import pickle
import tarfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "_data_staging", "R55", "BedPress")
OUT = os.path.join(ROOT, "_data_staging", "R55", "bedpress_smpl.npz")


def main():
    S, M, F, BP, GO, TR, BE = [], [], [], [], [], [], []
    for i in range(1, 14):
        p = os.path.join(SRC, "P%03d.tar.gz" % i)
        if not os.path.exists(p):
            continue
        with tarfile.open(p) as tf:
            names = [n for n in tf.getnames() if n.endswith("smpl_params_aligned.pkl") and "/T1/" in n]
            for n in names:
                matt = int(n.split("/")[0].split("-")[-1][1:])
                d = pickle.loads(tf.extractfile(n).read())
                bp = np.asarray(d["body_pose"], np.float32)
                go = np.asarray(d["global_orient"], np.float32)
                tr = np.asarray(d["transl"], np.float32)
                be = np.asarray(d["betas"], np.float32)
                nf = len(bp)
                S.append(np.full(nf, i, np.int16)); M.append(np.full(nf, matt, np.int8))
                F.append(np.arange(nf, dtype=np.int16))
                BP.append(bp); GO.append(go); TR.append(tr); BE.append(be)
        print("P%03d: %d trials, %d frames" % (i, len(names), sum(len(x) for x in BP)), flush=True)
    out = dict(sid=np.concatenate(S), matt=np.concatenate(M), frm=np.concatenate(F),
               bp=np.concatenate(BP), go=np.concatenate(GO), tr=np.concatenate(TR),
               betas=np.concatenate(BE))
    np.savez_compressed(OUT, **out)
    meta = {"n": int(len(out["sid"])), "subjects": int(len(np.unique(out["sid"]))),
            "mattresses": sorted(int(x) for x in np.unique(out["matt"])),
            "per_trial_med": int(np.median([len(x) for x in BP])),
            "frames_per_group": {str(k): int(v) for k, v in
                                 zip(*np.unique([f"{a}-{b}" for a, b in
                                                 zip(out["sid"], out["matt"])], return_counts=True))},
            "bytes": int(os.path.getsize(OUT)),
            "sha256": __import__("hashlib").sha256(open(OUT, "rb").read()).hexdigest()}
    with open(os.path.join(ROOT, "_data_staging", "R55", "bedpress_smpl_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "frames_per_group"}, ensure_ascii=False))


if __name__ == "__main__":
    main()

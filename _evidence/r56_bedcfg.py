# -*- coding: utf-8 -*-
"""R55C | BedPress 静态配置数据集（关键数据事实：每个 session 是**静态**姿态）

诊断（见 R55C_RESULTS）：同一 (subject, mattress, trial) 内帧间相关 0.9958~1.0000，
即 2,000 帧记录的是同一个姿势的缓慢漂移。因此有效样本是
    13 受试者 x 5 床垫 x 5 试次 = 325 个独立静态配置
本脚本把每个配置压成一行（10 帧均值），避免"伪重复"把 n 从 325 夸大到 12 万。

输出: bedpress_cfg.npz  P(n,26,64) C11(n,11,2) aa(n,24,3) tr(n,3) betas(n,10) sid matt trial
"""
import io
import json
import os
import pickle
import tarfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "_data_staging", "R55", "BedPress")
OUT = os.path.join(ROOT, "_data_staging", "R55", "bedpress_cfg.npz")
NF = 10


def main():
    P, C, AA, TR, BE, S, M, T = [], [], [], [], [], [], [], []
    for i in range(1, 14):
        p = os.path.join(SRC, "P%03d.tar.gz" % i)
        if not os.path.exists(p):
            continue
        with tarfile.open(p) as tf:
            names = tf.getnames()
            pres = [n for n in names if n.endswith(".png") and "/pressure/" in n]
            groups = {}
            for n in pres:
                sub, trial = n.split("/")[0], n.split("/")[1]
                groups.setdefault((sub, trial), []).append(n)
            for (sub, trial), fl in sorted(groups.items()):
                fl = sorted(fl)
                matt = int(sub.split("-")[-1][1:])
                k = len(fl)
                pick = np.linspace(0, k - 1, min(NF, k)).astype(int)
                imgs = [np.array(Image.open(io.BytesIO(tf.extractfile(fl[j]).read()))).astype(np.float32)
                        for j in pick]
                P.append(np.mean(imgs, 0))
                try:
                    sp = pickle.loads(tf.extractfile(
                        f"{sub}/{trial}/align/label/smpl_params_aligned.pkl").read())
                    bp = np.asarray(sp["body_pose"], np.float32)[pick]
                    go = np.asarray(sp["global_orient"], np.float32)[pick]
                    TR.append(np.asarray(sp["transl"], np.float32)[pick].mean(0))
                    BE.append(np.asarray(sp["betas"], np.float32)[pick].mean(0))
                    AA.append(np.concatenate([go[:, None, :], bp.reshape(len(pick), 23, 3)], 1).mean(0))
                except Exception:
                    AA.append(np.full((24, 3), np.nan, np.float32)); TR.append(np.zeros(3, np.float32))
                    BE.append(np.zeros(10, np.float32))
                cs = []
                for j in pick:
                    try:
                        cn = fl[j].replace("/pressure/", "/label/centroid/").replace(".png", ".pkl")
                        cs.append(np.asarray(pickle.loads(tf.extractfile(cn).read())["centroids"], np.float32))
                    except Exception:
                        pass
                C.append(np.mean(cs, 0) if cs else np.full((11, 2), np.nan, np.float32))
                S.append(i); M.append(matt); T.append(int(trial[1:]))
        print("P%03d: %d configs" % (i, len(P)), flush=True)
    out = dict(P=np.stack(P), C11=np.stack(C), aa=np.stack(AA), tr=np.stack(TR), betas=np.stack(BE),
               sid=np.array(S, np.int16), matt=np.array(M, np.int8), trial=np.array(T, np.int8))
    np.savez_compressed(OUT, **out)
    meta = {"n_configs": int(len(P)), "subjects": int(len(np.unique(out["sid"]))),
            "mattresses": sorted(int(x) for x in np.unique(out["matt"])),
            "trials": sorted(int(x) for x in np.unique(out["trial"])),
            "note": "每行=一个静态配置（10 帧均值）；帧间相关 0.9958~1.0，原始 12 万帧为伪重复",
            "sha256": __import__("hashlib").sha256(open(OUT, "rb").read()).hexdigest()}
    with open(os.path.join(ROOT, "_data_staging", "R55", "bedpress_cfg_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()

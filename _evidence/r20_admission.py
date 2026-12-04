"""R20 / PD-RW 新数据准入：清单逐文件 SHA256 复核（只读，不写原始数据）。

只做"接收"这一步：核对 `registry/*_manifest.json` 里每个文件的 sha256 与字节数，
并输出可用于后续实验的**结构摘要**（维度、通道计数、帧数、时间跨度）。
不下载、不改写、不移动任何原始文件。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path("D:/workbuddy-work/56-data")
OUT = Path(__file__).resolve().parent


def sha256_of(p: Path, buf: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify(name: str) -> dict:
    man = json.loads((ROOT / "registry" / f"{name}_manifest.json").read_text(encoding="utf-8"))
    files = man["files"]
    ok = bad = missing = 0
    bad_list, t0 = [], time.time()
    for i, f in enumerate(files):
        p = ROOT / "accepted" / name / f["path"]
        if not p.exists():
            missing += 1; bad_list.append({"path": f["path"], "why": "missing"}); continue
        if p.stat().st_size != f["bytes"]:
            bad += 1; bad_list.append({"path": f["path"], "why": "size"}); continue
        if sha256_of(p) != f["sha256"]:
            bad += 1; bad_list.append({"path": f["path"], "why": "sha256"}); continue
        ok += 1
        if i % 200 == 0:
            print(f"  [{name}] {i}/{len(files)} {time.time()-t0:.0f}s", flush=True)
    return {"dataset": name, "file_count_manifest": len(files),
            "ok": ok, "bad": bad, "missing": missing,
            "total_bytes": man.get("total_bytes"),
            "license": man.get("license"), "all_pass": (bad == 0 and missing == 0),
            "bad_list": bad_list[:20], "elapsed_s": round(time.time() - t0, 1)}


def stag_structure() -> dict:
    import numpy as np
    from scipy.io import loadmat
    out = {}
    for pkg in ("classification_lite", "weights_lite", "handposes_lite", "blindfolded_lite"):
        p = ROOT / "accepted" / "STAG" / "datasets" / f"{pkg}.zip"
        if not p.exists():
            continue
        z = zipfile.ZipFile(p)
        tmp = OUT / f"_tmp_{pkg}.mat"
        tmp.write_bytes(z.read("metadata.mat"))
        m = loadmat(str(tmp), squeeze_me=False, struct_as_record=False)
        pr = m["pressure"]
        rid = m["recordingId"].ravel()
        d = {"frames": int(pr.shape[0]), "grid": list(pr.shape[1:]),
             "recordings": int(rid.max()), "dtype": str(pr.dtype),
             "val_min": int(pr.min()), "val_max": int(pr.max()),
             "keys": [k for k in m if not k.startswith("__")]}
        for k in ("objectId", "subjectId"):
            if k in m:
                d[k + "_n"] = int(len(np.unique(m[k])))
        out[pkg] = d
        tmp.unlink()
    return out


def egotactile_structure() -> dict:
    import json as js
    base = ROOT / "accepted" / "EgoTactile"
    d = {"official_docs": [str(p.relative_to(base)) for p in (base / "official_docs").glob("*")]}
    note = base / "official_docs" / "supplementary_tactile_note.json"
    if note.exists():
        try:
            n = js.loads(note.read_text(encoding="utf-8", errors="replace"))
            d["note_keys"] = list(n.keys())[:12] if isinstance(n, dict) else str(type(n))
        except Exception as e:
            d["note_error"] = str(e)
    raw = base / "raw_gloved_hand" / "Raw_data" / "gloved_hand"
    subs = sorted([p.name for p in raw.glob("p*") if p.is_dir()])
    d["subjects"] = subs
    if subs:
        objs = sorted([p.name for p in (raw / subs[0]).glob("*") if p.is_dir()])
        d["objects_per_subject_p001"] = len(objs)
        rep = sorted([p.name for p in (raw / subs[0] / objs[0]).glob("*")])[:6]
        d["example_dir"] = f"{subs[0]}/{objs[0]}"
        d["example_repeats"] = rep
    info = base / "raw_gloved_hand" / "Raw_data" / "object_info.json"
    if info.exists():
        d["object_info_bytes"] = info.stat().st_size
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-hash", action="store_true")
    a = ap.parse_args()
    res = {"label": "PD_RW_ADMISSION_R20", "root": str(ROOT)}
    for name in ("STAG", "EgoTactile"):
        if a.skip_hash:
            res[name] = {"skipped": True}
        else:
            print(f"[verify] {name}", flush=True)
            res[name] = verify(name)
    res["STAG_structure"] = stag_structure()
    res["EgoTactile_structure"] = egotactile_structure()
    (OUT / "R20D_ADMISSION.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: (v if not isinstance(v, dict) else
                          {kk: vv for kk, vv in v.items() if kk != "bad_list"})
                      for k, v in res.items()}, ensure_ascii=False, indent=2)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

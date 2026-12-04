"""R59 · 数据区文件内容被写成纯空白的事件记录（只读诊断，不修改任何数据区文件）

发现时间：2026-11-29
范围：D:/workbuddy-work/56-data（由数据管理任务维护，本任务只读）
现象：文件存在、大小正常，但内容全部为空格字符（0x20），无任何有效字节
影响：TIP_PIMesh 的清单 JSON、访问证据、requirements.txt、model/PIMesh.py 等不可读
本任务处理：从 PIMesh_main.tar.gz 在 _vendor/ 重新解包，未触碰数据区任何文件
"""
import json
import os

ROOT = "D:/workbuddy-work/56-data"
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r59_out")
os.makedirs(DEST, exist_ok=True)

KNOWN = [
    "accepted/TIP_PIMesh/code/requirements.txt",
    "accepted/TIP_PIMesh/code/model/PIMesh.py",
    "registry/TIP_access_evidence.json",
    "registry/TIP_PIMesh_manifest.json",
    "TIP_PIMesh_REPORT.md",
    "_staging/tip_pimesh/extracted/PIMesh-main/requirements.txt",
    "_staging/tip_pimesh/hf_inbed.json",
    "_staging/tip_pimesh/jina_dataset.txt",
    ".workbuddy/memory/2026-11-29.md",
]


def is_blank(path, min_size=100):
    """True = 内容无任何有效字符。
    实测这批文件是**全 0x00 字节**（预分配/写入失败），终端 cat 时看起来像空白。
    另需兼容 UTF-16LE 的空格（0x20 0x00 交替），故统一按"有效字节集合"判定。"""
    if not os.path.exists(path) or os.path.getsize(path) < min_size:
        return None
    raw = open(path, "rb").read()
    filler = {0x00, 0x20, 0x09, 0x0a, 0x0d, 0xfe, 0xff}
    if set(raw) <= filler:
        return True
    try:
        return len(raw.decode("utf-16-le", errors="ignore").lstrip("\ufeff").strip()) == 0
    except Exception:
        return False


def main():
    rows = []
    for rel in KNOWN:
        p = os.path.join(ROOT, rel)
        rows.append({"path": rel,
                     "exists": os.path.exists(p),
                     "size": os.path.getsize(p) if os.path.exists(p) else None,
                     "blank": is_blank(p)})
    bad = [r for r in rows if r["blank"]]
    out = {"scan_time": "2026-11-29", "root": ROOT,
           "n_checked": len(rows), "n_blank": len(bad),
           "rows": rows,
           "note": "内容全为空格，非空文件；大小正常，说明写入过程被截断/覆盖而不是文件缺失",
           "remedy": "PIMesh 源码已从 accepted/TIP_PIMesh/PIMesh_main.tar.gz 在 56/_vendor 重新解包，"
                     "tar 内 94 项完整；数据区文件保持原样未改"}
    json.dump(out, open(os.path.join(DEST, "DATA_CORRUPTION.json"), "w"),
              ensure_ascii=False, indent=1)
    print(f"checked {len(rows)}, blank {len(bad)}")
    for r in bad:
        print(f"  BLANK {r['size']:>7} {r['path']}")
    print("-> " + os.path.join(DEST, "DATA_CORRUPTION.json"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""build_figdata.py — 生成唯一图数据文件 `_release/FIGDATA.json`。

这是**图数据的唯一产物**：合作者不需要判断该用 R76 还是 R77 的图数据，
`tools/plot_paper.py` 默认读本文件。

输入（都是冻结产物，只读）：
  `_release/FIGDATA72.json`          论文面板 F1–F9 / G0–G1（R72 口径，仍有效）
  `_evidence/r77c_fig.build()`       面板 B1–B7（直读 `*_V2` 证据 JSON）

输出（确定性，同输入必同字节）：
  `_release/FIGDATA.json`
      version  = "figdata-final-3"
      paper    = 原 FIGDATA72 面板字典（逐字保留，不改数值）
      r77      = r77c_fig.build() 的面板字典（B1–B7，每个带 meta）

用法：
    python tools/build_figdata.py            # 写 _release/FIGDATA.json
    python tools/build_figdata.py --check    # 只校验磁盘文件是否与重建结果一致
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL = os.path.join(ROOT, "_release")
EVI = os.path.join(ROOT, "_evidence")
OUT = os.path.join(REL, "FIGDATA.json")

VERSION = "figdata-final-3"


def build() -> dict:
    with open(os.path.join(REL, "FIGDATA72.json"), encoding="utf-8") as f:
        paper = json.load(f)
    sys.path.insert(0, EVI)
    import r77c_fig  # noqa: E402  （只读证据，不训练）

    return {
        "version": VERSION,
        "generated_by": "tools/build_figdata.py",
        "note": ("唯一图数据入口。paper 段是 R72 冻结面板（数值逐字未改）；"
                 "r77 段来自 R77C_*_V2 证据 + R77C_CONFIRM 复算/敏感性 + r77c_derive 确定性派生。绘图请用 tools/plot_paper.py。"),
        "units": {"slp": "px（14 关节平均欧氏距离 × DIAG，主体等权，仅可见关节）",
                  "bedpress": "原生质心单位（不与 SLP 的 px 比较）"},
        "paper": paper,
        "r77": r77c_fig.build(),
    }


def dump(obj: dict, path: str) -> bytes:
    txt = json.dumps(obj, ensure_ascii=False, indent=1) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    return txt.encode("utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="只校验，不写盘")
    a = ap.parse_args()
    want = (json.dumps(build(), ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    if a.check:
        if not os.path.exists(OUT):
            print("FAIL: 缺少 _release/FIGDATA.json")
            return 1
        got = open(OUT, "rb").read()
        ok = got == want
        print("FIGDATA.json %s（%d 字节）" % ("一致" if ok else "与重建结果不一致", len(got)))
        return 0 if ok else 1
    dump(build(), OUT)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

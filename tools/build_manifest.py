#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""build_manifest.py — 生成仓库级资产清单 `_release/REPO_MANIFEST.json`

与 `_evidence/r72_pack.py` 的区别：
  ASSET_MANIFEST.json  = **交付面**（R72 冻结时认定的有效资产，人工核定）
  REPO_MANIFEST.json   = **仓库面**（实际进入 git 的每个文件，机器扫描，逐项 sha256）

用法（仓库根目录，先 git add）：
    python tools/build_manifest.py

分组沿用 verify_release.py 的五组：code / tests / artifacts / docs / reports，
另加 `class` 字段区分冻结交付物与历史证据。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REL = os.path.join(ROOT, "_release")

GROUP_OF = [
    ("tests", lambda r: r.startswith("p_b/tests/") and r.endswith(".py")),
    ("code", lambda r: r.endswith(".py")),
    ("reports", lambda r: r.startswith("_evidence/R") and "_RESULTS_" in r and r.endswith(".md")),
    ("artifacts", lambda r: r.startswith("_evidence/r62_out/")),
    ("docs", lambda r: True),  # 兜底：其余文档/配置
]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def classify(rel: str, frozen: set[str]) -> tuple[str, str]:
    """返回 (group, class)。class: frozen 交付面 / history 历史探索。"""
    group = "docs"
    for g, test in GROUP_OF:
        if test(rel):
            group = g
            break
    if rel in frozen:
        return group, "frozen"
    if group == "docs" and rel in ("LICENSE", "requirements.txt", ".gitignore", ".gitattributes"):
        return "docs", "support"
    return group, "history"


def git_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, timeout=180)
    if out.returncode != 0:
        raise SystemExit("git ls-files 失败：\n" + out.stderr)
    return [l.strip().replace("\\", "/") for l in out.stdout.splitlines() if l.strip()]


def main() -> int:
    man = json.load(open(os.path.join(REL, "ASSET_MANIFEST.json"), encoding="utf-8"))
    frozen = {e["path"].replace("\\", "/") for g in ("code", "tests", "artifacts", "docs", "reports")
              for e in man.get(g, [])}

    files = git_files()
    files = [f for f in files if f != "_release/REPO_MANIFEST.json"]

    out = {g: [] for g in ("code", "tests", "artifacts", "docs", "reports")}
    unclassified = []
    for rel in files:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            unclassified.append(rel)
            continue
        g, cls = classify(rel, frozen)
        out[g].append({
            "path": rel,
            "class": cls,
            "role": {"frozen": "R72 交付面", "history": "历史证据（探索/退役/失败）",
                     "support": "仓库支撑文件"}[cls],
            "size": os.path.getsize(p),
            "sha256": sha256(p),
        })

    for g in out:
        out[g].sort(key=lambda e: e["path"])

    counts = {g: len(out[g]) for g in out}
    by_class = {}
    for g in out:
        for e in out[g]:
            by_class[e["class"]] = by_class.get(e["class"], 0) + 1

    doc = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "root": ".",
        "scope": "仓库面：实际进入 git 的每个文件（不含本文件自身）",
        "counts": counts,
        "by_class": by_class,
        "total_bytes": sum(e["size"] for g in out for e in out[g]),
        "missing_on_disk": unclassified,
        "note": "REPO_MANIFEST.json 不登记自己（内容自引用会让 sha256 永远对不上）；ASSET_MANIFEST.json 是交付面子集。",
        **{g: out[g] for g in out},
    }
    os.makedirs(REL, exist_ok=True)
    with open(os.path.join(REL, "REPO_MANIFEST.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)

    print("REPO_MANIFEST.json  共 %d 个文件 / %.1f MB"
          % (sum(counts.values()), doc["total_bytes"] / 1e6))
    print("  分组：%s" % counts)
    print("  分层：%s" % by_class)
    if unclassified:
        print("  ⚠ 磁盘上缺失：%s" % unclassified[:5])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

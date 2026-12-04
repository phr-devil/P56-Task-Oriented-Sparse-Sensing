#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""verify_release.py — 交付完整性校验（纯标准库，不依赖 numpy/torch）

用法（在仓库根目录）：
    python tools/verify_release.py              # 校验清单内全部文件
    python tools/verify_release.py --data       # 额外校验 _data_staging 下的数据缓存
    python tools/verify_release.py --list-missing

校验三件事：
  1. 清单里每个文件的 sha256 与磁盘一致（缺文件即失败）；
  2. 清单覆盖数与 _release/ASSET_MANIFEST.json 的 counts 相符；
  3. 仓库里没有"清单外的受版本控制的文件"（防止夹带未登记资产）。

退出码：0 全通过，1 有失败。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REL = os.path.join(ROOT, "_release")


def sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load(name: str):
    p = os.path.join(REL, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def iter_manifest(man: dict):
    """产出 (类别, 相对路径, 期望 sha256, 期望字节数)。"""
    for group in ("code", "tests", "artifacts", "docs", "reports"):
        for e in man.get(group, []):
            yield group, e["path"], e["sha256"], e.get("size")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="store_true", help="同时校验数据缓存 sha256")
    ap.add_argument("--list-missing", action="store_true")
    args = ap.parse_args()

    fails: list[str] = []
    n_ok = 0

    # ---------- 1. 主清单 ----------
    man = load("ASSET_MANIFEST.json")
    if man is None:
        print("FATAL: 缺少 _release/ASSET_MANIFEST.json")
        return 1

    seen = []
    for group, rel, want, size in iter_manifest(man):
        p = os.path.join(ROOT, rel.replace("\\", "/"))
        seen.append(rel)
        if not os.path.exists(p):
            fails.append("MISSING  %-10s %s" % (group, rel))
            continue
        if size is not None and os.path.getsize(p) != size:
            fails.append("SIZE     %-10s %s (%d != %d)" % (group, rel, os.path.getsize(p), size))
            continue
        got = sha256(p)
        if got != want:
            fails.append("SHA256   %-10s %s (%s != %s)" % (group, rel, got[:16], want[:16]))
            continue
        n_ok += 1

    counts = man.get("counts", {})
    for group in ("code", "tests", "artifacts", "docs", "reports"):
        want_n = counts.get(group)
        got_n = sum(1 for e in man.get(group, []))
        if want_n is not None and want_n != got_n:
            fails.append("COUNT    %-10s 清单声明 %s，实际 %s" % (group, want_n, got_n))

    print("[1] ASSET_MANIFEST.json  %d/%d 通过" % (n_ok, len(seen)))

    # ---------- 2. 仓库级清单（存在则校验） ----------
    repo = load("REPO_MANIFEST.json")
    if repo:
        ok2 = 0
        for group, rel, want, size in iter_manifest(repo):
            p = os.path.join(ROOT, rel.replace("\\", "/"))
            if not os.path.exists(p):
                fails.append("MISSING  %-10s %s" % (group, rel))
                continue
            if sha256(p) != want:
                fails.append("SHA256   %-10s %s" % (group, rel))
                continue
            ok2 += 1
        total2 = sum(len(repo.get(g, [])) for g in ("code", "tests", "artifacts", "docs", "reports"))
        print("[2] REPO_MANIFEST.json   %d/%d 通过" % (ok2, total2))

    # ---------- 3. 未登记文件：实际受版本控制的文件必须都在清单里 ----------
    if os.path.isdir(os.path.join(ROOT, ".git")) and repo:
        try:
            out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                                 text=True, timeout=120)
            tracked = [l.strip().replace("\\", "/") for l in out.stdout.splitlines() if l.strip()]
        except Exception as exc:  # git 不可用时不阻塞主校验
            tracked = []
            print("[3] git ls-files 不可用：%s" % exc)
        if tracked:
            listed = set()
            for group in ("code", "tests", "artifacts", "docs", "reports"):
                for e in repo.get(group, []):
                    listed.add(e["path"].replace("\\", "/"))
            stray = [t for t in tracked
                     if t not in listed and t != "_release/REPO_MANIFEST.json"]
            if stray:
                fails.append("UNLISTED 有 %d 个受控文件未进清单，例：%s" % (len(stray), stray[:3]))
            print("[3] 受控 %d 个 / 清单 %d 个 / 未登记 %d 个"
                  % (len(tracked), len(listed), len(stray)))

    # ---------- 4. 数据（可选） ----------
    if args.data:
        ds = load("DATA_SPLITS.json") or {}
        want = ds.get("data_sha256")
        cand = [os.path.join(ROOT, "_data_staging", "R55", "slp_cache.npz"),
                os.path.join(ROOT, "_DATA_STAGING", "R55", "slp_cache.npz")]
        hit = next((c for c in cand if os.path.exists(c)), None)
        if hit is None:
            print("[4] 数据缓存              未找到（预期路径见 REPRODUCIBILITY.md §3.2）")
            fails.append("DATA     未找到 slp_cache.npz")
        else:
            got = sha256(hit)
            if want and got != want:
                fails.append("DATA     slp_cache.npz sha256 不符")
            else:
                print("[4] 数据缓存              OK  %s" % got[:16])
    else:
        print("[4] 数据缓存              跳过（--data 启用）")

    # ---------- 5. 理论面（T05-C 冻结包） ----------
    theory = os.path.join(ROOT, "theory")
    sums = os.path.join(theory, "SHA256SUMS.txt")
    if os.path.exists(sums):
        n5 = ok5 = 0
        listed5 = set()
        with open(sums, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(None, 1)
                if len(parts) != 2:
                    fails.append("THEORY   行格式错误: %s" % line[:60])
                    continue
                want, rel = parts[0], parts[1].lstrip("*").replace("\\", "/")
                listed5.add(rel)
                n5 += 1
                p = os.path.join(theory, rel)
                if not os.path.exists(p):
                    fails.append("THEORY   MISSING %s" % rel)
                    continue
                if sha256(p) != want.lower():
                    fails.append("THEORY   SHA256  %s" % rel)
                    continue
                ok5 += 1
        # 包内允许的唯一额外文件：本仓库加的入口 README.md
        extra5 = []
        for base, _, files in os.walk(theory):
            for fn in files:
                rel = os.path.relpath(os.path.join(base, fn), theory).replace("\\", "/")
                if rel in listed5 or rel in ("SHA256SUMS.txt", "README.md"):
                    continue
                extra5.append(rel)
        if extra5:
            fails.append("THEORY   有 %d 个未进 SHA256SUMS 的文件，例：%s"
                         % (len(extra5), sorted(extra5)[:3]))
        print("[5] theory/SHA256SUMS    %d/%d 通过（额外文件 %d）" % (ok5, n5, len(extra5)))
    else:
        print("[5] theory/SHA256SUMS    跳过（无理论包）")

    # ---------- 汇总 ----------
    if fails:
        print("\n失败 %d 项：" % len(fails))
        for f in fails[:60]:
            print("  " + f)
        if len(fails) > 60:
            print("  ... 另有 %d 项" % (len(fails) - 60))
        return 1
    print("\n全部通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

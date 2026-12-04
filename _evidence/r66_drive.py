# -*- coding: utf-8 -*-
"""R66 · 通用队列驱动：队列每行 = "<script.py> <args...>"，最多 --jobs 并发。

断点续跑：JSON 产物已存在则跳过（由各脚本自身的 skip 逻辑或本文件的 --done-glob 处理）。
"""
import argparse
import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def run_one(cmd):
    parts = cmd.split()
    p = subprocess.run([sys.executable] + parts, cwd=HERE,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = [l for l in p.stdout.strip().splitlines() if l.strip()][-3:]
    return ("OK   " if p.returncode == 0 else "FAIL ") + " | ".join(parts[1:]) + "\n      " \
        + "\n      ".join(tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    cmds = [l.strip() for l in open(os.path.join(HERE, a.queue), encoding="utf-8")
            if l.strip() and not l.startswith("#")]
    print("[drive] %d cmds, jobs=%d" % (len(cmds), a.jobs), flush=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for i, r in enumerate(ex.map(run_one, cmds)):
            print("[drive %d/%d] %s" % (i + 1, len(cmds), r), flush=True)


if __name__ == "__main__":
    main()

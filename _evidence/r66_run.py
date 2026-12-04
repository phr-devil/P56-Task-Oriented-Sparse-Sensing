# -*- coding: utf-8 -*-
"""R66 · 训练队列驱动：最多 3 并发，每个 run 3 线程（总 ≤9 线程）。

用法：python r66_run.py --queue _queue_r66.txt --jobs 3 [--skip-done]
断点续跑：若 r62_out/JAPI3_{tag}.json 已存在则跳过（tag 从命令行里解析）。
"""
import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")


def tag_of(cmd):
    m = re.search(r"--tag\s+(\S+)", cmd)
    return m.group(1) if m else None


def run_one(cmd):
    t = tag_of(cmd)
    if t and os.path.exists(os.path.join(DEST, "JAPI3_%s.json" % t)):
        return "skip %s" % t
    p = subprocess.run([sys.executable, "r63_japi3.py"] + cmd.split(), cwd=HERE,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ok = p.returncode == 0
    tail = "\n".join(p.stdout.strip().splitlines()[-2:])
    return ("OK  %s\n%s" if ok else "FAIL %s (rc=%d)\n%s") % (
        (t, tail) if ok else (t, p.returncode, tail))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    cmds = [l.strip() for l in open(os.path.join(HERE, a.queue), encoding="utf-8")
            if l.strip() and not l.startswith("#")]
    print("[driver] %d runs, jobs=%d" % (len(cmds), a.jobs), flush=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for i, r in enumerate(ex.map(run_one, cmds)):
            print("[driver %d/%d] %s" % (i + 1, len(cmds), r), flush=True)


if __name__ == "__main__":
    main()

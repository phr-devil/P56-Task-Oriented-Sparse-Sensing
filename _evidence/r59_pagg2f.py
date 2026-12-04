"""R59 · 把折 0 与折 1 的聚合算子结果合并为两折复核产物

来源（均为已有原始产物，不重新计算）：
  _evidence/r56_out/PAGG_f0.json       折 0，K=16，全 4 个预算
  _evidence/r56_out/log_pagg_f1.txt    折 1，K=16，5%/14%/28%（0.5 未跑完）
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUTD = os.path.join(ROOT, "_evidence", "r56_out")
DEST = os.path.join(ROOT, "_evidence", "r59_out")
os.makedirs(DEST, exist_ok=True)

OPS = ["mean", "medoid", "mode_mean", "trim_mean", "w_mean", "best_of_K", "oracle_mode"]


def parse_f1(path):
    out = {}
    pat = re.compile(r"fold 1 b=([\d.]+)\s+(.*?)\s+(\d+)s")
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = pat.search(line)
        if not m:
            continue
        b = "%.2f" % float(m.group(1))
        row = {}
        for nm, val in re.findall(r"([A-Za-z_]+) ([\d.]+)", m.group(2)):
            if nm in OPS:
                row[nm] = float(val)
        out[b.rstrip("0").rstrip(".")] = row
    return out


def main():
    f0 = json.load(open(os.path.join(OUTD, "PAGG_f0.json"), encoding="utf-8"))
    p1 = os.path.join(OUTD, "PAGG_f1.json")
    if os.path.exists(p1):
        j = json.load(open(p1, encoding="utf-8"))
        f1 = {b: {op: v[op]["normerr"] for op in OPS if op in v}
              for b, v in j.items() if b != "meta"}
        src_f1 = "PAGG_f1.json"
    else:
        f1 = parse_f1(os.path.join(OUTD, "log_pagg_f1.txt"))
        src_f1 = "log_pagg_f1.txt"
    res = {"source": {"f0": "PAGG_f0.json", "f1": src_f1,
                      "K": 16, "nsteps": 8, "policy": "center"},
           "per_budget": {}}
    print(f"{'预算':>6} {'算子':>11} {'折0':>9} {'折1':>9} {'相对差':>9}")
    for b in ["0.05", "0.14", "0.28", "0.5"]:
        if b not in f0:
            continue
        d = {}
        for op in OPS:
            v0 = f0[b][op]["normerr"]
            v1 = f1.get(b, {}).get(op)
            rel = None if v1 is None else (v1 - v0) / v0
            d[op] = {"f0": v0, "f1": v1, "rel": None if rel is None else round(rel, 4)}
            print(f"{b:>6} {op:>11} {v0:9.5f} "
                  f"{'--' if v1 is None else format(v1,'9.5f')} "
                  f"{'--' if rel is None else format(rel*100,'8.2f')+'%'}")
        res["per_budget"][b] = d

    # 关键判读：mean vs mode_mean 的真实差距（此前记录为 ≤0.5%，实际更大）
    print("\nmean 与 mode_mean 的真实差距（此前记录为 ≤0.5%）")
    worst = 0.0
    for b, d in res["per_budget"].items():
        for f in ("f0", "f1"):
            a, c = d["mean"][f], d["mode_mean"][f]
            if a is None or c is None:
                continue
            r = (c - a) / a
            worst = max(worst, abs(r))
            print(f"  {b:>5} {f}: mean {a:.5f} mode_mean {c:.5f} -> {r*100:+.2f}%")
    res["mode_vs_mean_max_abs_rel"] = round(worst, 4)
    print(f"  最大绝对相对差 {worst*100:.2f}%")

    print("\nmedoid / w_mean 相对 mean（多峰假设的直接检验）")
    for b, d in res["per_budget"].items():
        for f in ("f0", "f1"):
            a = d["mean"][f]
            if a is None:
                continue

            def rk(op):
                v = d[op][f]
                return "   --  " if v is None else f"{(v-a)/a*100:+6.2f}%"
            print(f"  {b:>5} {f}: medoid {rk('medoid')}  w_mean {rk('w_mean')}  "
                  f"best_of_K {rk('best_of_K')}  oracle_mode {rk('oracle_mode')}")

    json.dump(res, open(os.path.join(DEST, "PAGG_2F.json"), "w"), ensure_ascii=False, indent=1)
    print(f"\n-> {os.path.join(DEST, 'PAGG_2F.json')}")


if __name__ == "__main__":
    main()

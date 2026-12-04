# -*- coding: utf-8 -*-
"""R66-B-3 · 序列一致度判据的判别力对照（为什么不能只用"序列是否一致"判泄漏）。

R65/R66 预注册的判据里有一条"前 5 步一致 ≥3/5"。本轮 f0 上 leak 与 strict 只有 2/5，
按字面应判"泄漏有实质影响"。但**同一条判据对同一估计器自身也不稳定**：

    严格估计器 fold 0，选点帧 600（150/part）  vs  1440（360/part）
    两套序列前 5 步重合 = 2/5  ——与 leak-vs-strict 相同

⇒ 在 600 帧预算下，"序列一致度"测的是**帧抽样噪声**，不是泄漏。
本脚本把这条对照固化，避免下一轮再用一个没有判别力的统计量做判定。

产物：r62_out/CTRL66.json
"""
import json
import os

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out")


def load(fn):
    p = os.path.join(DEST, fn)
    if not os.path.exists(p):
        return None
    o = json.load(open(p, encoding="utf-8"))["orders"]["task"]
    return [int(x) for x in o]


def agree(a, b, n):
    return len(set(a[:n]) & set(b[:n]))


def kendall(a, b):
    from scipy.stats import kendalltau
    m = min(len(a), len(b))
    return float(kendalltau(a[:m], b[:m]).correlation)


def main():
    res = {"purpose": "序列一致度判据的判别力对照", "pairs": {}}
    s150 = load("OOF66_strict_f0.json")
    s360 = load("OOF66_strict_f0_s360.json")
    leak = load("OOF66_leak_f0.json")
    train = load("OOF66_train_f0.json")

    def add(name, a, b, note):
        if not a or not b:
            return
        res["pairs"][name] = {
            "a": a, "b": b,
            "agree@1": agree(a, b, 1), "agree@3": agree(a, b, 3),
            "agree@5": agree(a, b, 5), "agree@8": agree(a, b, 8),
            "kendall": kendall(a, b), "note": note}

    add("null_same_estimator_600_vs_1440", s150, s360,
        "同一 strict 估计器，只改选点帧数（600 vs 1440）⇒ 纯抽样噪声的零分布")
    add("leak_vs_strict_600", leak, s150,
        "R66 主对照（两者都是 600 帧）")
    add("train_vs_strict_600", train, s150,
        "训练侧贪心 vs OOF（量纲不同，仅作参照）")

    with open(os.path.join(DEST, "CTRL66.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for k, v in res["pairs"].items():
        print("%-34s @1 %d @3 %d @5 %d @8 %d  kendall %+.2f"
              % (k, v["agree@1"], v["agree@3"], v["agree@5"], v["agree@8"], v["kendall"]))
    print("⇒ 零分布本身在 @5 上就是 %d/5；该子判据在 600 帧下无判别力"
          % res["pairs"]["null_same_estimator_600_vs_1440"]["agree@5"])


if __name__ == "__main__":
    main()

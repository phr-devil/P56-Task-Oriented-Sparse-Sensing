# -*- coding: utf-8 -*-
"""R66-B-2 · 把各选择器序列 + 平凡基线合成一份评估包（供 r65_xeval 统一重评）。

基线与选择器（全部在外层训练侧确定，评估只用 te_F）：
  energy      能量排序（R55–R61 的 "center"）
  uniform     最远点采样
  random0..4  随机排序（5 个种子，用于给出"瞎选"的分布）
  task_*      贪心族：strict / leak / train × {task, rwv, dwc}
  task_p16    strict 估值 + 候选池限能量前 16（R63 口径）

产物：r62_out/ORD66_f{fold}.json（"orders" 字段，可直接喂 r65_xeval.py）
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP            # noqa: E402
import r56_lib as L                # noqa: E402
import r65_layout as LY            # noqa: E402

DEST = LY.DEST
NRG = LY.NRG


def grab(fn, field, kmax):
    p = os.path.join(DEST, fn)
    if not os.path.exists(p):
        return None
    b = json.load(open(p, encoding="utf-8"))
    holder = b.get("orders", b.get("layouts", {}))
    v = holder.get(field)
    return [int(x) for x in v[:kmax]] if v else None


def main():
    kmax = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    ds = L.Data()
    for F in range(5):
        tr, te = ds.folds(5, 0)[F]
        meanE = SP.region_energy(ds.P[tr]).mean(0)
        orderE = [int(x) for x in np.argsort(-meanE)]
        o = {"energy": orderE, "uniform": LY.farthest_point(NRG)}
        for s in range(5):
            rng = np.random.RandomState(100 + s)
            o["random%d" % s] = [int(x) for x in rng.permutation(NRG)]
        add = {
            "task_strict": ("OOF66_strict_f%d.json" % F, "task"),
            "rwv_strict": ("OOF66_strict_f%d.json" % F, "rwv"),
            "dwc_strict": ("OOF66_strict_f%d.json" % F, "dwc"),
            "task_leak": ("OOF66_leak_f%d.json" % F, "task"),
            "task_train": ("OOF66_train_f%d.json" % F, "task"),
            "task_p16": ("OOF66_strict_f%d_p16.json" % F, "task"),
        }
        for name, (fn, fld) in add.items():
            v = grab(fn, fld, kmax)
            if v:
                o[name] = v
        out = {"fold": F, "kmax": kmax, "orders": o,
               "note": "全部序列只用外层训练侧信息；energy/uniform/random 为平凡基线"}
        json.dump(out, open(os.path.join(DEST, "ORD66_f%d.json" % F), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print("f%d  %s" % (F, {k: v[:4] for k, v in o.items() if not k.startswith("random")}))


if __name__ == "__main__":
    main()

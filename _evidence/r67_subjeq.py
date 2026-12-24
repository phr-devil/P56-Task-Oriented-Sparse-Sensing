# -*- coding: utf-8 -*-
"""R67 · 主体等权预算曲线统一记录（只读冻结 XEVAL，不重跑模型）。

背景：FINAL67.json 的 `table[k][method]["err_px"]` 是逐折 `err`（关节等权）的
5 折均值；而同表 `delta_px` / `ci` 用的是逐帧 `frame_err` 的受试者级配对
（先按受试者取均值，再对 102 名受试者等权）。两者聚合层级不同，不能直接相减。

本脚本从 XEVAL66/67 的逐帧 `frame_err` 与 `subj` 重新汇总出同一主体等权口径：
  - 每折、每受试者：mean(frame_err)
  - 全 102 名受试者：等权平均（5 折拼接，每人只出现一次）
  - random：每受试者先对 5 个随机种子取均值，再对受试者等权
  - delta = 同一受试者的 energy - plain 配对差均值
  - CI 复用 FINAL67.json 同一配对 diffs 的主体级 bootstrap（4000 次，seed=7）

产物：_evidence/r62_out/R67_SUBJEQ.json
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
KS = [1, 2, 3, 4, 5, 6, 8, 10, 12]
RANDOM = ["g/random%d" % r for r in range(5)]


def jload(name):
    with open(os.path.join(DEST, name), encoding="utf-8") as f:
        return json.load(f)


def subj_means(rec, sid):
    fe = np.asarray(rec["frame_err"], dtype=float)
    us = np.unique(sid)
    return np.array([fe[sid == s].mean() for s in us]), us


def main():
    fin = jload("FINAL67.json")
    assert fin["ks"] == KS, fin["ks"]
    rows = {}
    for k in KS:
        en, pl, un, rnd, diffs = [], [], [], [], []
        n_fold = []
        for F in range(5):
            a = jload("XEVAL66_f%d.json" % F)
            b = jload("XEVAL67_f%d.json" % F)
            sid = np.asarray(a["subj"])
            assert np.array_equal(sid, np.asarray(b["subj"]))
            e = a["eval"]["k%d" % k]["g/energy"]
            p = b["eval"]["k%d" % k]["r67/task_plain"]
            u = a["eval"]["k%d" % k]["g/uniform"]
            for rec in (e, p, u):
                assert rec["union"] == k, (F, k, rec["union"])
            se, us = subj_means(e, sid)
            sp, us2 = subj_means(p, sid)
            su, us3 = subj_means(u, sid)
            assert np.array_equal(us, us2) and np.array_equal(us, us3)
            rs = []
            for key in RANDOM:
                rr = a["eval"]["k%d" % k][key]
                assert rr["union"] == k, (F, k, key, rr["union"])
                sr, us4 = subj_means(rr, sid)
                assert np.array_equal(us, us4)
                rs.append(sr)
            srnd = np.mean(np.vstack(rs), axis=0)
            en.append(se); pl.append(sp); un.append(su); rnd.append(srnd)
            diffs.append(se - sp)
            n_fold.append(len(us))
        ge = np.concatenate(en); gp = np.concatenate(pl)
        gu = np.concatenate(un); gr = np.concatenate(rnd)
        gd = np.concatenate(diffs)
        assert len(ge) == len(gp) == len(gu) == len(gr) == len(gd) == 102
        assert n_fold == [21, 21, 20, 20, 20], n_fold
        f = fin["table"][str(k)]["plain"]
        assert abs(gd.mean() - f["delta_px"]) < 1e-12, (k, gd.mean(), f["delta_px"])
        assert abs((ge.mean() - gp.mean()) - gd.mean()) < 1e-12
        lo, hi = float(f["ci"][0]), float(f["ci"][1])
        rows[str(k)] = {
            "n_subjects": 102,
            "n_subjects_per_fold": n_fold,
            "mean_px": {"plain": float(gp.mean()), "energy": float(ge.mean()),
                        "uniform": float(gu.mean()), "random": float(gr.mean())},
            "paired_energy_minus_plain": {
                "delta_px": float(gd.mean()),
                "ci95": [lo, hi],
                "ci95_err_minus_px": float(gd.mean() - lo),
                "ci95_err_plus_px": float(hi - gd.mean()),
                "crosses_zero": bool(lo <= 0.0 <= hi),
                "identifiable": bool(lo > 0.0 or hi < 0.0),
                "win_subjects": int(np.sum(gd > 0)),
            },
            "mean_energy_minus_plain_px": float(ge.mean() - gp.mean()),
        }
    out = {
        "version": "r67-subjeq-v1",
        "sources": (["_evidence/r62_out/XEVAL66_f%d.json" % f for f in range(5)] +
                    ["_evidence/r62_out/XEVAL67_f%d.json" % f for f in range(5)] +
                    ["_evidence/r62_out/FINAL67.json"]),
        "definition": {
            "unit": "px（frame_err = 逐帧可见关节平均欧氏误差；XEVAL 内已 round 4 位小数）",
            "aggregation": ("先按受试者取 frame_err 均值，再对全部 102 名受试者等权平均；"
                            "5 折拼接，每名受试者只出现一次（21+21+20+20+20）"),
            "random": "每名受试者先对 5 个随机种子取均值，再对受试者等权；不配对、不含 CI",
            "paired_delta": "同一受试者的 energy - plain 配对差均值（正=energy 误差更大/任务选点更好）",
            "ci95": ("FINAL67.json table[k].plain.ci；同一 102 名受试者配对差的 percentile bootstrap，"
                     "4000 次、seed=7、5 折拼接；条件于固定 OOF 预测，不含重训方差"),
            "legacy_note": ("FINAL67.table[k].*.err_px 是逐折 err（关节等权）的 5 折均值，"
                            "与本记录主体等权 frame_err 属不同聚合；不得与 delta_px 直接相减。"),
        },
        "ks": KS,
        "rows": rows,
    }
    p = os.path.join(DEST, "R67_SUBJEQ.json")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", p)
    for k in KS:
        r = rows[str(k)]
        print("k=%-2d plain=%.6f energy=%.6f uniform=%.6f random=%.6f delta=%+.6f CI=[%+.6f,%+.6f]%s"
              % (k, r["mean_px"]["plain"], r["mean_px"]["energy"],
                 r["mean_px"]["uniform"], r["mean_px"]["random"],
                 r["paired_energy_minus_plain"]["delta_px"],
                 *r["paired_energy_minus_plain"]["ci95"],
                 " CROSS0" if r["paired_energy_minus_plain"]["crosses_zero"] else ""))


if __name__ == "__main__":
    main()

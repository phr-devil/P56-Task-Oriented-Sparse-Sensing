# -*- coding: utf-8 -*-
"""R60-T2 | 误差的受试者层面 / 帧层面分解（BedPress，纯 CPU）

问题：held-out 误差 159.92 mm 中，有多少是"对这个人的体型/姿态习惯判断错了"
（受试者层面，可通过更好的体型推断或个性化先验降低），有多少是"同一人也躲不开的
条件不确定性"（帧层面，与读出信息量绑定）？

做法：LOSO 下把逐样本误差按受试者分组，做单因素方差分解

    SS_total = SS_between + SS_within
    eta² = SS_between / SS_total

eta² 大 ⇒ 瓶颈在"人"这一层，个性化（体型推断/少样本适配）有空间；
eta² 小 ⇒ 瓶颈在逐帧条件不确定性，只能靠更多读出或更强先验。

同时给出"完美受试者识别"的假想收益：把每个人的误差都拉到当前最好那个人的水平。
输出 _evidence/r60_out/BED_VAR.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r60_core as K  # noqa: E402
import r60_bedkr as B  # noqa: E402
from r60_bedcmp import pca_fit  # noqa: E402

OUTD = os.path.join(HERE, "r60_out")
PCA_K, GAMMA, ALPHA = 120, 1.0, 0.1     # 由 R60-C3 的嵌套选择稳定给出


def main():
    X, Y, Jabs, sid, n = B.load()
    rows = []
    for h in np.unique(sid):
        te = np.where(sid == h)[0]
        tr = np.where(sid != h)[0]
        mu, V = pca_fit(X[tr], PCA_K)
        Atr, Ate = (X[tr] - mu) @ V, (X[te] - mu) @ V
        sc = float((Atr ** 2).sum(1).mean()) + 1e-9
        m = B.krr_fit(B.rbf(Atr, Atr, GAMMA, sc), Y[tr], ALPHA)
        pr = B.krr_pred(B.rbf(Ate, Atr, GAMMA, sc), m)
        e = np.linalg.norm(pr.reshape(-1, 23, 3) - Y[te].reshape(-1, 23, 3),
                           axis=-1).mean(-1) * 1000
        for v in e:
            rows.append((int(h), float(v)))
    h = np.array([r[0] for r in rows])
    e = np.array([r[1] for r in rows])
    grand = e.mean()
    groups = np.unique(h)
    means = {g: e[h == g].mean() for g in groups}
    ss_tot = float(((e - grand) ** 2).sum())
    ss_bet = float(sum((h == g).sum() * (means[g] - grand) ** 2 for g in groups))
    ss_wit = ss_tot - ss_bet
    eta2 = ss_bet / ss_tot
    best = min(means.values())
    res = {"n_samples": int(len(e)), "n_subjects": int(len(groups)),
           "mean_mm": round(float(grand), 2),
           "sd_between_subject_mm": round(float(np.std(list(means.values()))), 2),
           "sd_within_subject_mm": round(float(np.sqrt(ss_wit / max(len(e) - len(groups), 1))), 2),
           "eta2_subject": round(float(eta2), 4),
           "per_subject_mean_mm": {str(k): round(float(v), 2) for k, v in means.items()},
           "oracle_subject_oracle_mm": round(float(best), 2),
           "oracle_gain_pct": round((best / grand - 1) * 100, 1),
           "cfg": {"pca": PCA_K, "gamma": GAMMA, "alpha": ALPHA}}
    K.atomic_json(res, os.path.join(OUTD, "BED_VAR.json"))
    print("mean %.2f mm  between-subject sd %.2f  within sd %.2f  eta2 %.3f"
          % (grand, res["sd_between_subject_mm"], res["sd_within_subject_mm"], eta2))
    print("best subject %.2f mm -> oracle-subject 收益 %+.1f%%"
          % (best, res["oracle_gain_pct"]))
    print("per-subject:", {k: round(v, 1) for k, v in
                           sorted(means.items(), key=lambda kv: kv[1])})


if __name__ == "__main__":
    main()

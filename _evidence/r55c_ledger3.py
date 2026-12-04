# -*- coding: utf-8 -*-
"""把「神谕掩码泄漏」这一轮内更正写入台账与状态文件（幂等，可重复执行）。"""
import collections
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "p_b", "DECISIONS.json")

d = json.load(open(P, encoding="utf-8"), object_pairs_hook=collections.OrderedDict)
r = d["r55c"]

r["within_round_correction"] = collections.OrderedDict([
    ("what", "R55C §4 首版报告的『28% 下 oracle 线性 R^2=0.140，达全读出 95%』"),
    ("why_wrong", "探针特征里含『72 位读入指示』，而 oracle 的指示是用同一帧真值压力算出的，"
                  "它本身是一张人体布局图 —— 相当于把标签的一部分放进了特征"),
    ("evidence", {"oracle_indicator_only_r2": {"0.05": 0.062, "0.14": 0.226, "0.28": 0.244, "0.50": 0.236},
                  "full_readout_field_r2": 0.147,
                  "note": "28% 的掩码指示单独 R^2=0.244 > 整个压力场 0.147"}),
    ("corrected", collections.OrderedDict([
        ("read_only_r2", {"0.05": {"center": -0.009, "random": -0.019, "oracle": -0.025},
                          "0.14": {"center": 0.076, "random": 0.005, "oracle": 0.088},
                          "0.28": {"center": 0.070, "random": 0.075, "oracle": 0.130},
                          "0.50": {"center": 0.121, "random": 0.135, "oracle": 0.147}}),
        ("oracle_vs_center", {"0.14": 1.16, "0.28": 1.86, "0.50": 1.21}),
        ("statement", "去掉指示列后 oracle 的净读入信息是 center 的 1.16–1.86 倍，"
                      "仍大于 CNN 实测误差差（−4.2%/+1.7%/+3.9%），"
                      "但**不能**再表述为『信息在那儿、模型没用上』——"
                      "线性探针已被证明不是信息下界的可靠度量（5% 下线性 R^2≈0，"
                      "同一掩码 CNN 仍有 0.1056）。")])) ,
    ("consequences", [
        "oracle 曲线不得作为『读出率→信息』的曲线，也不得作为信息无损的证据（与 C 节硬约束一致）",
        "5% 下三策略的线性 R^2 均≈0，故 5% 上 oracle 相对 center 的 −6.9% 不能归因为『读对了地方』",
        "掩码泄漏在本架构上不可兑现：真值掩码+零压力喂给已训练 mask 模型，"
        "28% center 误差 0.2450，而『压力与掩码都为零』基线 0.1117 ⇒ 比什么都不给更差（3 折一致）",
        "因此本轮报告的 mask/mix/pflow/gen-flow 曲线没有被泄漏抬升"]),
])

r["retracted"] = r.get("retracted", [])
r["retracted"].append(collections.OrderedDict([
    ("claim", "R55C 首版：28% 读出下 oracle 已达全读出线性可解码信息的 95%（并据此论证『瓶颈是模型能力』）"),
    ("reason", "探针特征含真值算出的掩码指示列，构成标签旁路；oracle 的指示单独 R^2=0.244 已高于全读出场地 0.147"),
    ("corrected", "改用『只含读到的压力』列后：28% oracle 0.130（88% of full）、center 0.070；"
                  "结论弱化为『线性可解码盈余未被 CNN 兑现』，不再声称信息量充裕"),
]))

r["new_files"] = sorted(set(r.get("new_files", []) + [
    "_evidence/r56_leak.py（神谕泄漏：指示/压力分离探针 + 掩码单独喂模型）",
    "_evidence/r56_cap.py（分母效度：容量 w=1.5 与优化 epochs=48 双路加码）",
    "_evidence/r56_mae.py（掩码自编码预训练 → 微调，检验能否压缩 ρ）",
]))

json.dump(d, open(P, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("DECISIONS updated:", list(r.keys()))

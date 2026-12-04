# -*- coding: utf-8 -*-
"""补充 R55C 的关键机制条目（幂等）"""
import collections
import json

p = "p_b/DECISIONS.json"
d = json.load(open(p, encoding="utf-8"), object_pairs_hook=collections.OrderedDict)

d["r55c"]["key_mechanism_field_vs_task"] = collections.OrderedDict([
    ("finding", "确定性补全在每个预算下都把压力场重建得更准（hidden L1 为生成式的 42-62%），"
                "但 5-14% 读出的姿态误差反而差 45-63%"),
    ("evidence", {
        "5%": {"pt_err": 0.16097, "pt_L1": 0.2594, "flow_K6_err": 0.09856, "flow_K1_L1": 0.4411},
        "14%": {"pt_err": 0.12363, "pt_L1": 0.1910, "flow_K6_err": 0.08494, "flow_K1_L1": 0.3507},
        "28%": {"pt_err": 0.08544, "pt_L1": 0.1299, "flow_K6_err": 0.07445, "flow_K1_L1": 0.2697},
        "50%": {"pt_err": 0.07146, "pt_L1": 0.0835, "flow_K6_err": 0.06733, "flow_K1_L1": 0.2216}}),
    ("claim", "场空间保真度不是任务保真度：先补全准再解码在低读出率上是错的目标；"
              "边缘化的价值只在补全后验宽时体现"),
    ("supports", "A 节『密集教师—稀疏学生，不强制重建全部压力』的判断；同时解释 distill/phys 的负结果"),
])
d["r55c"]["compute"]["used_fits"] = 27
d["r55c"]["compute"]["used_gpu_hours_estimated"] = 3.5

json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", list(d["r55c"].keys())[-3:])

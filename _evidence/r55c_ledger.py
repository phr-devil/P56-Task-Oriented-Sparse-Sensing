# -*- coding: utf-8 -*-
"""写入 R55C 决策台账（幂等：重复运行覆盖同一键）"""
import collections
import json

p = "p_b/DECISIONS.json"
d = json.load(open(p, encoding="utf-8"), object_pairs_hook=collections.OrderedDict)

retracted = [
    {"claim": "28% 读出的 oracle 优于同帧全读出 2.3%（R55-B）⇒ 信息在 14–28% 未丢失",
     "reason": "参照污染：R_full^mask（同一掩码训练模型的全读出 0.0712）不是独立全读出参照",
     "corrected": "改用独立全读出 R_full^indep=0.0613 后，28% oracle=0.0908，实为 +48%；该结论撤回"},
    {"claim": "13.9% 预算存在信息门槛（R55）",
     "reason": "同上，属参照污染 + 策略专用重训练混淆",
     "corrected": "撤回"},
]

d["r55c"] = collections.OrderedDict([
    ("decided_at", "2026-11-27"),
    ("mode", "EXECUTED_DEV"),
    ("trigger", "作者 R55C–R57 指令：停止 Scout/简单选点/普通补全的局部优化，转向极低读出率姿态推断、"
                "功能可观测性、跨床垫泛化；并要求加独立全读出参照、核实 4590/4600、SLP 不作时序数据"),
    ("retracted", retracted),
    ("new_theory", collections.OrderedDict([
        ("name", "误差三分分解"),
        ("form", "R_deploy(b) - R_full^indep = rho + iota + alpha"),
        ("defs", {"rho": "R_full^mask - R_full^indep（表征代价）",
                  "iota": "R_oracle(b) - R_full^mask（信息代价）",
                  "alpha": "R_deploy(b) - R_oracle(b)（分配代价）"}),
        ("rule", "三条参照必须同时报告；神谕结果不得解释为信息无损证明")])),
    ("results_5fold", {
        "R_full_indep_plain": 0.06126, "R_full_mask": 0.08362, "R_full_mix": 0.07228,
        "rho": 0.02236,
        "iota": {"0.05": 0.01473, "0.14": 0.00940, "0.28": 0.00717, "0.50": 0.00625},
        "alpha": {"0.05": 0.00726, "0.14": 0.00404, "0.28": -0.00155, "0.50": -0.00336},
        "deploy_center": {"0.05": 0.10561, "0.14": 0.09706, "0.28": 0.08924, "0.50": 0.08651},
        "oracle": {"0.05": 0.09835, "0.14": 0.09302, "0.28": 0.09079, "0.50": 0.08987},
        "verdict": "稀疏感知的代价主要是表征代价（5%:50%、14%:62%、28%:80%、50%:89%），不是信息代价；"
                   "alpha 在 28% 以上为负"}),
    ("new_mechanisms", {
        "mix": {"note": "混合密度把 rho 从 0.02236 砍到 0.01102",
                "curve_5_14_28_50_100": [0.1022, 0.0911, 0.0828, 0.0774, 0.0723]},
        "pflow": {"params": 478000, "note": "0.48M 参数、精确似然，全预算优于 10.85M 判别式",
                  "curve_5_14_28_50_100": [0.0912, 0.0852, 0.0796, 0.0763, 0.0739]},
        "gen_flow_K6": {"params": 900000, "note": "条件生成补全 + K=6 贝叶斯边缘化，两折复现",
                        "curve_5_14_28_50": [0.0986, 0.0850, 0.0745, 0.0673],
                        "K1_curve_5_14_28_50": [0.1234, 0.1024, 0.0882, 0.0759]}}),
    ("failures", {
        "distill": "+28% 更差（折 0 全读出 0.1078 vs mask 0.0843）；特征 MSE 约束方向与缺失推理冲突",
        "phys": "0.3806，比常数先验差 4 倍；14 高斯斑正演与真实压力相关仅 0.2389，正演模型错误导致"
                "一致性损失把姿态拉向错误解",
        "uncertainty_pose_space": "校准相关 0.06-0.10，best-of-8 恒 -48%，帧级不可用",
        "oracle_high_budget": "28% 以上 oracle 反而差 1.7-3.9%"}),
    ("diagnostics", {
        "linear_probe": {"note": "掩码对齐岭回归，14 关节坐标", "full_r2": 0.147,
                         "r2_at_28pct": {"center": 0.070, "oracle": 0.140, "random": 0.083},
                         "verdict": "28% 下三者信息量差 2 倍，但 CNN 误差只差 2% ⇒ 模型能力受限，不是信息缺失"},
        "uncertainty_input_space": {"note": "gen-flow K=6 样本离散度与逐关节误差相关 0.191-0.335，"
                                            "是姿态空间后验的 3-5 倍",
                                    "verdict": "不确定性应在输入空间度量"},
        "ambiguity_scale_px": {"0.05": 13.46, "1.00": 9.43}}),
    ("cross_mattress", {
        "independent_configs": 311, "dropped_nonfinite_smpl": 14,
        "shift_strength": {"same_person_diff_mattress_corr": 0.7612,
                           "same_mattress_diff_person_corr": 0.7548,
                           "mass_cv_across_mattress": 0.1007},
        "ridge_loso_deg": {"raw": 11.90, "const": 15.93},
        "ridge_lomo_deg": {"raw": 12.18, "const": 16.00},
        "invariance_attempts_deg": {"lomo_subtract_mattress_mean": 11.87,
                                    "lomo_mattress_standardize": 12.08,
                                    "loso_subtract_subject_mean": 11.83,
                                    "lomo_subtract_subject_mean": 12.88},
        "verdict": "跨床垫与跨人退化几乎相同（-24%）⇒ 姿态相关信息对支撑面近似不变；但床垫偏移不是"
                   "可加均值场，减均值只改善 2.5% 且在跨人上变差",
        "pseudo_replication_defect": "7,800 伪重复帧上同 CNN 为 31.2-31.5°，差于常数 25.0°；"
                                     "311 去重配置上岭回归 12.2° ⇒ 伪重复把结论从有信号翻成无信号"}),
    ("data_corrections", {
        "eval_instances": 13770, "unique_frames": 4590,
        "note": "此前『4,600 评价帧次』是 102x45=4590 的误记；评价遍历 13,770 记录实例，独立样本只有 4,590",
        "slp_temporal": "帧间位移中位 13.32 px（对角 6.35%），非连续序列，禁止时序建模",
        "bedpress_pseudo_replication": "12 万帧 = 325 静态配置，膨胀 377x",
        "process_nondeterminism": "mask 折 0 全读出在三个独立进程中为 0.08425/0.08476/0.08489"
                                  "（极差 0.7%），<0.001 的差异不得解释为效应"}),
    ("sota", {"status": "NO_SOTA_CLAIM",
              "blocked": ["SMPL 模型文件（注册许可）→ PressureNet/PressurePose 未复现",
                          "TIP 数据（邮件申请未获批）→ PIMesh/PI-HMR 未复现"]}),
    ("compute", {"authorized_fits": 150, "authorized_gpu_hours": 72, "used_fits": 26,
                 "used_gpu_hours_estimated": 3.2,
                 "note": "23 个完成训练合计 5,739 s；另有 distill 折 1/2 与两折 3000 步生成被中止（GPU 争抢）"}),
    ("h8_r55c", {"status": "PENDING_AUTHOR", "ask": [
        "① 是否把『稀疏感知代价主要是表征代价（rho 占 50-89%）』作为主 Claim（替代被撤回的『信息无损』）",
        "② 是否把 gen-flow 的 K=6 边缘化 + 输入空间不确定性作为主要方法贡献（两折复现，50% 读出距天花板 9.9%）",
        "③ 是否公开 311 配置去重后的跨床垫结果与 31° vs 12° 的伪重复缺陷",
        "④ R&D-Agent / ARC 对比是否继续占 GPU（本轮 GPU 多次被抢占，导致 distill 折 1/2 与两折生成中止）",
        "⑤ 是否投入 SMPL 许可 + TIP 申请以取得可与 PressureNet/PIMesh 直接对标的数字"]}),
])

json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("DECISIONS updated; keys:", len(d), "| r55c ok")

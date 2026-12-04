# -*- coding: utf-8 -*-
"""R60 台账写入：revision / 预算 / 裁决项。历史台账不重算，只追加本轮新增。"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r60_core as K  # noqa: E402

ROOT = os.path.dirname(HERE)
PB = os.path.join(ROOT, "p_b")

GPU_H = 0.0        # 本轮 GPU 有效计算（外部任务占满，训练未执行）
CPU_H = 1.1        # 本轮 CPU 有效计算
WAIT_H = 3.0       # GPU 等待

cv = json.load(open(os.path.join(PB, "CODE_VERSION.json"), encoding="utf-8"))
cv["revision"] = "R60"
cv["status"] = ("EXECUTED_CPU_DIAGNOSIS_AND_BEDPRESS_OVERRUN_"
                "GPU_BLOCKED_BY_EXTERNAL_TASK")
cv["r60"] = {
    "scope": "零信息基线 + 信息利用率曲线 + 逐关节结构 + BedPress 核回归超越 + SPAN 否证",
    "gpu_effective_h": GPU_H,
    "gpu_wait_h": WAIT_H,
    "cpu_effective_h": CPU_H,
    "note": "GPU 被外部 Agent 进程占用 15.2–15.9 GB / 16.4 GB 达 3 h；"
            "HTB 与 SPAN 的 GPU 训练排队未执行，代码与队列已就绪（r60_queue.sh）",
}
K.atomic_json(cv, os.path.join(PB, "CODE_VERSION.json"))

dec = json.load(open(os.path.join(PB, "DECISIONS.json"), encoding="utf-8"))
dec["r60"] = {
    "unblocked": {
        "null_information_baseline": "引入 err_null=0.09523（LOSO fold0，平均姿态），"
                                     "此前缺失；5% 读出的真实可用空间由 36% 修正为 8.5%",
        "information_utilization_curve": "I(b)=1-err/err_null：5%/14%/28%/50%/100% = "
                                         "8.5%/14.2%/19.7%/23.3%/25.1%，全部高于按读出量线性缩放",
        "bedpress_overrun": "RBF 核岭回归（嵌套超参，无选择偏差）LOSO 159.92±11.33 mm vs "
                            "线性 173.40（-7.8%，配对 p<1e-4）；LOMO -7.3%；JOINT -9.1%",
    },
    "falsified": {
        "H_R60_1_gap_is_spatial": "SPAN 用空间对齐区域 token，全读出 0.07586，既未接近 plain "
                                  "0.06126 也未超过 pflow 0.07133 ⇒ 'GAP 丢空间信息是主因' 被否证",
        "bone_constraint": "BedPress 骨长投影在 90 个配置上一律变差(+0.7%~+4.0%)；"
                           "SLP 上骨长项未截断时主导训练(占损失 96%)并使模型忽略输入 ⇒ 两个数据集均无效",
        "knn_lower_bound": "kNN 条件方差在 5% 给出 0.39（模型仅 0.087），高出 4.5 倍，"
                           "维数稀疏导致松弛，不能作为性能下界",
        "unread_mask_keys": "把未读 token 从注意力中屏蔽（mask_keys=1）在所有预算都更差",
    },
    "corrections": {
        "mean_optimal_vs_unimodal": "mean 在 L2 下最优与后验是否单峰无关（决策论），"
                                    "'否证多峰'降级为'未观察到强多峰导致的聚合损失'",
        "capacity_vs_implementation": "R59 的'减容量改善 ⇒ 非实现缺陷'是肯定后件；"
                                      "BedPress 用训练/测试比(1.68)证明欠拟合，"
                                      "PIMesh 迁移的'非实现缺陷'断言撤回",
        "1_over_K_law": "降级为工具（标准偏差-方差分解），不再作为独立原创理论",
    },
    "new_results": {
        "per_joint": "手腕 5%→100% 仅改善 11%/11%，踝 18%/20%；膝/髋/肩 32%–38%",
        "eta2_subject": 0.013,
        "learning_curve": "43→287 样本：203.35→174.15 mm，每翻倍仅 -4.5%",
        "pca_target": "k=8 仍 175.05 mm ⇒ 目标维度不是过参数化来源",
        "in_sample_vs_heldout": "114.02 / 191.65 = 1.68 ⇒ 欠拟合",
    },
    "predictions": {
        "P1": "5%（4 区域）任何合法方法不低于 0.082；否则本判断被否证",
        "P2": "手腕误差 5%→100% 改善不超过 15%（实测 11%）；若某法在 5% 把 wrL 降到 0.125 以下则否证",
        "P3": "BedPress 上个性化收益 <3%（eta2=0.013）；若 >5% 则否证",
    },
    "h8_r60": {
        "status": "PENDING_AUTHOR",
        "items": [
            "BedPress -7.8%/-7.3%/-9.1% 是否作为本轮主结果写入正式记录（涉及'实质超越强基线'的表述边界）",
            "零信息基线的引入是否改变此前 R55C–R59 的结论表述（5% 可用空间 36%→8.5%）",
            "R59 两处推论更正是否需要在既有记录中回溯标注",
            "SPAN 否证 H-R60-1 后，A 节是否把资源集中到 HTB（热图路线）而非新坐标系",
            "GPU 被外部任务占用 3 h 的执行中断是否记入正式算力台账",
        ],
    },
}
K.atomic_json(dec, os.path.join(PB, "DECISIONS.json"))
print("ledger written: revision R60")

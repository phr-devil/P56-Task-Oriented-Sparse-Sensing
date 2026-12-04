# -*- coding: utf-8 -*-
"""R60（续）台账：误差结构 / 校准 / 可优化边界 / 1/K 系数更正。

历史台账不重算，只把本轮新增写进 r60 块；算力单独记"本轮新增"。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r60_core as K  # noqa: E402

ROOT = os.path.dirname(HERE)
PB = os.path.join(ROOT, "p_b")

GPU_ADD = 0.0       # 本轮 GPU 有效计算：外部进程占满 16.4GB 中的 15.2GB，未获得显存
CPU_ADD = 0.9       # 本轮 CPU：HTB hm 8 epoch 约 0.32h + 七个分析脚本约 0.55h
WAIT_ADD = 4.0      # 队列探针 240 min 后主动中止

cv = json.load(open(os.path.join(PB, "CODE_VERSION.json"), encoding="utf-8"))
cv["r60_continuation"] = {
    "scope": "误差结构分解 + 逐关节校准 + 任务相关子空间 + 1/K 系数更正 + HTB(CPU)",
    "gpu_effective_h": GPU_ADD, "cpu_effective_h": CPU_ADD, "gpu_wait_h": WAIT_ADD,
    "note": "主队列 r60_queue.sh 在 240 次探针（4.0 h）后按设计 exit 2；"
            "全部结果在 CPU 上取得，无阻塞环节",
}
K.atomic_json(cv, os.path.join(PB, "CODE_VERSION.json"))

dec = json.load(open(os.path.join(PB, "DECISIONS.json"), encoding="utf-8"))
b = dec["r60"]
b["compute"] = {"gpu_effective_h": 0.0, "cpu_effective_h": 2.0, "gpu_wait_h": 7.0,
                "note": "两轮合计；GPU 全程被外部任务占用，未执行任何 GPU 训练"}

b["unblocked"]["error_decomposition"] = (
    "gen-flow K=16 在 5% 读出仅比零信息好 0.5%（0.09589 vs 0.09641），"
    "而 pflow 同预算好 8.5% ⇒ 低预算失效是模型侧问题，不是数据不可用")
b["unblocked"]["alpha_star_task_loss"] = (
    "按真实任务损失求得的最优收缩 α*：0.55/1.05/1.05/0.95（5/14/28/50%），"
    "5% 时最优决策只信模型 55%")
b["unblocked"]["per_joint_affine_calibration"] = (
    "逐关节仿射 (a,c) 56 参数，按任务损失拟合：留一受试者 −3.82/−3.90/−2.50/−1.26%"
    "（5/14/28/50%），受益 18/21、16/21、14/21、11/21 人；"
    "两半折参数一致性 a r=0.961–0.996、c r=0.974–0.996")
b["unblocked"]["floor_from_distal_joints"] = (
    "踝+腕 4 关节占 5% 时 42.2%、50% 时 49.0% 总误差，而 50% 时增益仅 +1.2%/+3.4%；"
    "若其余 10 关节完美，地板 0.0396/0.0322，还可降 57.8%/51.0%")
b["unblocked"]["frame_effect_icc"] = (
    "四预算逐帧误差双向随机效应 ICC=0.818，corr(5%,50%)=0.615 ⇒ "
    "误差主要由帧内禀难度决定，不是由预算决定")

b["falsified"]["posterior_spread_as_gate"] = (
    "spread 四分位门控 −1.66/−0.02/−0.06/−0.13%，与全局常数 α 的 −1.63/−0.01/−0.06/−0.08% 相同；"
    "shape 分歧度同样无增益 ⇒ 后验分散度不能作逐帧置信门控（第二次否证）")
b["falsified"]["sample_correlation"] = (
    "用样本自身解得 ρ≈0（−0.001~0.001）⇒ '样本相关使有效 K 变小' 被否证")
b["falsified"]["bias_direction_projection"] = (
    "β=uᵀΣu/NJ² 实测 0.00054/0.00043/0.00030，比律拟合系数小 14–19 倍 ⇒ "
    "'有效方差系数是偏差方向投影' 被否证")
b["falsified"]["calibration_as_generic_gain"] = (
    "同一校准施加于 pflow：折0 −0.04/−0.18/+0.05/+0.52%（9–10/21 受益 = 随机），"
    "折1 −1.21/−1.55/−1.26/−1.09% ⇒ 校准收益取决于被校准模型的失准程度，不是通用后处理")

b["corrections"]["1_over_K_mechanism"] = (
    "E[e²](K)=A+γ/K 的预测力（0.91%）不变，但 γ≠tr(JΣJᵀ)：实测 γ 约为 tr(Σ)/NJ 的 "
    "0.62–0.76 倍，差额来自对范数取平均的 Jensen 收缩。原机制解释作废")

b["new_results"]["subspace_low_r2_share"] = (
    "误差落在 R²<0.05 姿态方向的占比：5% 80.1%、14% 70.0%、28% 52.4%、50% 32.6%；"
    "R²<0.2 占比 100.0/94.3/84.3/78.8%")
b["new_results"]["htb_cpu"] = "HTB 三变体在 CPU 上训练（8 epoch / 145 s per epoch），见 R60 文档 §7.2"

b["h8_r60"]["items"].append(
    "1/K 律的机制解释作废、只剩经验系数 γ，是否需要在正式记录中显式声明该降级")
b["h8_r60"]["items"].append(
    "逐关节仿射校准的 −3.8%/−3.9% 是否作为算法贡献写入（它依赖模型失准程度，非通用）")

K.atomic_json(dec, os.path.join(PB, "DECISIONS.json"))
print("ledger updated: r60_continuation")

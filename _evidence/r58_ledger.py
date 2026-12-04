# -*- coding: utf-8 -*-
"""R58 台账写入（CODE_VERSION / DECISIONS）。用文件避免引号转义问题。"""
import collections
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NOTE = (
    "R58 解除三维阻塞并否证一条假设。"
    "① SMPL v1.0.0 载入成功（6890 顶点/24 关节/10 PCs/13776 面），自写 LBS 与 pkl 自带关节最大差 2.2e-16、"
    "骨段长度守恒 ≤1.1e-16，numpy 与 torch 双实现一致到 1.8e-7；据此把 BedPress 325 个静态配置还原为真实三维关节"
    "（311 有效），建立根相对 MPJPE 基准：留一受试者 174.2±8.6 mm、留一床垫 194.0±36.6 mm、留一对 168.9±24.5 mm"
    "（平均姿态 247 mm，−23%~−32%）。"
    "② 用真实网格做接触正演（MCR）：6 个全局标定参数即达 r=0.4704，是 R55C 14 高斯斑（0.2389）的 1.97 倍；"
    "再加 24 个部位等效载荷反而降到 0.402 ⇒ 几何正演最多解释约 22% 方差，这是 phys 类物理约束的信息上限，"
    "不是实现缺陷。"
    "③ 否证『后验多峰』假设：同一批 K=16 样本上，模式内平均/修剪均值与朴素均值差 ≤0.5%，medoid 与加权均值"
    "更差 3%~13%，与 best-of-16 只差 6.3%~10.5% ⇒ 聚合算子不是瓶颈，朴素均值最优。"
    "④ 边缘化收益实测：K=16 在 50% 读出达 0.06568，距独立全读出天花板 0.06126 只差 7.2%。"
    "⑤ 任务信息选点在 14%/28% 提升线性可解码信息 79%/89%，但 5%/50% 为负 ⇒ 非稳定收益；"
    "附带更正：center 策略与『能量 top-k』是同一集合，R55C 把它们当作两个基线是重复计数。"
)


def main():
    p = os.path.join(ROOT, "p_b", "CODE_VERSION.json")
    d = json.load(open(p, encoding="utf-8"), object_pairs_hook=collections.OrderedDict)
    d["revision"] = "R58"
    d["status"] = "EXECUTED_DEV_REALGPU_SMPL_UNBLOCK_AND_MARGINALIZATION_LAW"
    d["note"] = NOTE
    d["changes_r58"] = [
        "新增 _evidence/r58_smpl.py（SMPL v1.0.0 加载 + numpy/torch LBS，含 chumpy 占位反序列化）",
        "新增 r58_bed3d2.py（BedPress SMPL 参数 -> 三维关节/网格）、r58_bed3d_eval.py（三维 MPJPE 基准）",
        "新增 r58_contact.py / r58_contact2.py（网格接触正演 v1/v2）",
        "新增 r58_pagg.py（后验聚合算子对比）、r58_place.py（任务驱动布局）",
        "新增 r58_theory.py（边缘化律 var = tr(J Sigma J^T)/K）、r58_mof.py（混合条件流）、r58_e2e.py（端到端边缘化训练）",
        "r58_e2e.py 内实现可微软解码（argmax detach + 窗口内 softmax 质心），与真实解码误差 0.11 px",
        "更正口径：center 策略 == 能量 top-k 集合，此前作为两个基线重复计数",
    ]
    json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("CODE_VERSION ->", d["revision"])

    q = os.path.join(ROOT, "p_b", "DECISIONS.json")
    e = json.load(open(q, encoding="utf-8"), object_pairs_hook=collections.OrderedDict)
    e["r58"] = collections.OrderedDict([
        ("decided_at", "2026-11-29"),
        ("mode", "EXECUTED_DEV"),
        ("authorization", "作者 R58 指令：新增 120 GPU·h + 120 CPU·h，继承历史台账不重新计数；不授权 SEALED/正式论文写作"),
        ("unblocked", {
            "smpl": {"path": r"D:\workbuddy-work\56-data\SMPL_python_v.1.0.0",
                     "version": "SMPL v1.0.0 (10 PCs, 6890 verts, 24 joints)",
                     "load_test": "PASS (J 最大差 2.2e-16, 骨段守恒 1.1e-16, torch/numpy 1.8e-7)",
                     "impact": "三维姿态监督、物理正演、传感器设计三条路线同时解除阻塞"},
            "bedpress_3d": {"configs": 311, "mpjpe_mm": {"loso": 174.2, "lomo": 194.0, "joint": 168.9},
                            "const_mm": 247.4, "verdict": "三维任务信息同样对支撑面近似不变（−23.4% vs −29.6%）"}}),
        ("falsified", [
            {"hypothesis": "补全后验多峰，导致后验均值跨峰平均（R55C 由 best-of-8 -48% 推测）",
             "test": "同一批 K=16 样本上比较 7 种聚合算子（折 0，4 个预算）",
             "result": "模式内平均/修剪均值与朴素均值差 ≤0.5%；medoid 与加权均值更差 3%~13%；与 best-of-16 差 6.3%~10.5%",
             "conclusion": "后验在解码空间近似单峰，聚合算子不是瓶颈；剩余误差是逐样本独立噪声，平均即可消。改进方向必须转向训练目标。"},
            {"hypothesis": "几何接触正演可以作为物理约束的可靠来源",
             "test": "真实 SMPL 网格 + 6 个全局标定参数（MCR-v1）；再加 24 个部位等效载荷（MCR-v2，NNLS）",
             "result": "MCR-v1 r=0.4704（14 高斯斑 0.2389 的 1.97 倍）；MCR-v2 r=0.402（更差）",
             "conclusion": "几何正演上限约 22% 方差；物理一致性损失的效果上界由正演保真度决定，r≈0.47 不足。phys 的负结果是路线上限，不是实现缺陷。"},
        ]),
        ("new_results", {
            "marginalization_K16": {"0.05": 0.09472, "0.14": 0.08194, "0.28": 0.07305, "0.50": 0.06568,
                                    "note": "K=16 相对 K=6 再降 3.9%/3.7%/1.9%/2.4%；50% 距天花板 7.2%"},
            "placement": {"14%": {"info": 0.221, "energy": 0.117}, "28%": {"info": 0.229, "energy": 0.128},
                          "5%": {"info": 0.086, "energy": 0.091}, "50%": {"info": 0.176, "energy": 0.208},
                          "verdict": "非稳定收益，不作主结论"},
            "correction": "center 策略 == 能量 top-k，R55C 中作为两个基线属重复计数"}),
        ("compute", {"new_gpu_hours": 120, "new_cpu_hours": 120,
                     "used_gpu_hours_r58_estimated": 2.6,
                     "runs": "pagg f0(4 预算 × K=16) / mcr v1-v2 / mof f0 / e2e f0 / theory f0 / bed3d",
                     "note": "与另一 Agent 的 r36_jmar 多次争抢 GPU，单卡 16 GB 曾被占满导致两次 OOM 重跑"}),
        ("h8_r58", {"status": "PENDING_AUTHOR", "ask": [
            "① 是否把『聚合算子不是瓶颈、朴素均值最优』这条否证写进论文的 negative-results 小节（它推翻了 R55C 的机制解释）",
            "② 是否采用三段论主张：表征代价主导 + 边缘化收益 1/K + 场保真度≠任务保真度（需确认三者能否合成一个统一理论）",
            "③ 是否公开 BedPress 三维基准（311 配置、174/194/169 mm）——该数字不可与 PressureNet 对比，公开时须标注口径",
            "④ MoF（混合流）若证实后验单峰，是否放弃该方向、把算力转向端到端边缘化训练的多折验证",
            "⑤ 剩余预算优先给 E2E 多折验证，还是给 PressureNet 架构复现（SMPL 已就绪，但缺其传感器模型与合成管线）"]}),
    ])
    json.dump(e, open(q, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("DECISIONS r58 written")


if __name__ == "__main__":
    main()

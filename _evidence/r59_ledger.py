# -*- coding: utf-8 -*-
"""R59 台账写入（CODE_VERSION / DECISIONS）。"""
import collections
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NOTE = (
    "R59 补产物、补折、把 PIMesh 忠实重建跑到可比较。"
    "① 数据区发现 9 个文件内容为全 0x00 字节（含 PIMesh 源码、数据管理任务的清单与报告），"
    "从原 tar 在 _vendor 独立解包（94 项完整），未改数据区任何文件；"
    "TIP 仍为邮件申请制、作者权重站 210.45.71.78:8888 实测 20 s 超时 ⇒ TIP 与作者权重本轮不可得。"
    "② PIMesh 逐层忠实重建（ResNet50 conv1=k5s2p3、TemporalTrans depth2 heads8 mlp512、SPIN n_iter=3 6D 旋转、"
    "作者发布版损失 100/100/300/10、零填充+clip512 预处理、AdamW lr3e-4 wd5e-3 cosine），33.54 M 参数，"
    "在 BedPress LOSO 13 折得 236.73±50.71 mm，仅比均值姿态基线 247.43 好 4.3%，比岭回归 174.2 差 35.9% ⇒ "
    "死因是容量-数据比（311 样本），不是实现缺陷；不构成对 PIMesh 的方法性否定，也不构成 SOTA 声明。"
    "③ 补齐折 1 的 50% 预算，聚合算子两折全齐：mean 复现差 0.24%~1.81%，七算子排序两折一致，"
    "mode_mean 与 mean 差 ≤2.7%（更正 R58 记录的 ≤0.5%）。"
    "④ 重跑 1/K 律并落盘（THEORY_K.json + KCURVE_f0_b*.npz 含解码姿态）：用 K=1,16 预测 K=2/4/6/8/12，"
    "四预算五中间点最大偏差 0.91%。发现并更正 R58 的量纲错误——曾把 RMS 尺度预测与平均绝对误差比较，"
    "中间隔着 1.6%~6.3% 的 Jensen 间隙，旧『≤0.7%』不可复现。"
    "⑤ 统一量纲后：bias(RMS) 0.0966/0.0849/0.0765/0.0705，K=6 方差占比 10.8/8.9/8.0/5.1%，"
    "均值尺度偏差地板距全读出基线 0.06126 为 +53.1/+33.5/+19.3/+8.3%。"
    "⑥ 新增逐帧标定关系：相对采样惩罚 g 与 spread/best_err 近似正比（线性斜率 0.575~0.640，R² 0.67~0.80），"
    "跨预算外推 50% 反推 mean_err 逐帧误差 4.4%；但 spread 对 e² 的绝对解释力弱（R² 0.04~0.24），"
    "只能作相对判据，不能当不确定度估计器。"
)


def main():
    p = os.path.join(ROOT, "p_b", "CODE_VERSION.json")
    d = json.load(open(p, encoding="utf-8"), object_pairs_hook=collections.OrderedDict)
    d["revision"] = "R59"
    d["status"] = "EXECUTED_DEV_REALGPU_TIP_BLOCKED_PIMESH_TRANSFER_AND_LAW_REVERIFIED"
    d["note"] = NOTE
    d["changes_r59"] = [
        "新增 _evidence/r59_datacheck.py -> r59_out/DATA_CORRUPTION.json（零填充文件核验 9/9）",
        "新增 _evidence/r59_pimesh.py（PIMesh 逐层忠实重建；含 resnet50/resnet18 容量对照）",
        "新增 _evidence/r59_pagg2f.py -> r59_out/PAGG_2F.json（聚合算子两折复核）",
        "新增 _evidence/r59_kcurve.py -> r59_out/THEORY_K.json + KCURVE_f0_b*.npz（1/K 律 + 解码姿态落盘）",
        "新增 _evidence/r59_theory_sum.py -> r59_out/THEORY_SUMMARY.json（统一量纲汇总）",
        "新增 _evidence/r59_calib.py -> r59_out/CALIB_f0.json（逐帧后验分散->风险标定律）",
        "新增 _evidence/R59_RESULTS_2026-11-29.md（结果与更正清单）",
        "新增 _vendor/PIMesh-main/（从 accepted/TIP_PIMesh/PIMesh_main.tar.gz 独立解包，94 项）",
        "更正 R58 §4：mode_mean 与 mean 差 <=2.7%（非 <=0.5%）",
        "更正 R58 §5/§8：K 曲线与 bias 全部重跑落盘；量纲错误（RMS vs 均值）已修",
    ]
    json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("CODE_VERSION ->", d["revision"])

    q = os.path.join(ROOT, "p_b", "DECISIONS.json")
    e = json.load(open(q, encoding="utf-8"), object_pairs_hook=collections.OrderedDict)
    e["r59"] = collections.OrderedDict([
        ("decided_at", "2026-11-29"),
        ("mode", "EXECUTED_DEV"),
        ("authorization", "延续作者 R58 连续研发授权（新增 GPU 120 h + CPU 120 h）；不授权 SEALED/正式论文写作/投稿"),
        ("data_integrity", {
            "event": "56-data 下 9 个文件内容为全 0x00 字节",
            "affected": ["accepted/TIP_PIMesh/code/model/PIMesh.py",
                         "accepted/TIP_PIMesh/code/requirements.txt",
                         "registry/TIP_PIMesh_manifest.json",
                         "registry/TIP_access_evidence.json",
                         "TIP_PIMesh_REPORT.md",
                         "_staging/tip_pimesh/hf_inbed.json",
                         "_staging/tip_pimesh/jina_dataset.txt",
                         "_staging/tip_pimesh/extracted/PIMesh-main/requirements.txt",
                         ".workbuddy/memory/2026-11-29.md"],
            "consequence": "数据管理任务的报告与清单不可读，其结论不可引用；只能依赖本任务独立核验",
            "remedy": "从 PIMesh_main.tar.gz 在 56/_vendor 独立解包（tar 内 94 项完整），数据区未改",
            "artifact": "_evidence/r59_out/DATA_CORRUPTION.json",
        }),
        ("tip_status", {
            "dataset": "邮件申请制（wzy1999@mail.ustc.edu.cn），检索无合法公开镜像",
            "weights": "http://210.45.71.78:8888/d/9b3b7c0d47474b03bd29/ 实测 HTTP 000，20.0 s 超时；同期 GitHub 200",
            "conclusion": "TIP 与作者权重本轮均不可得；不得与论文 79.17 mm 做任何比较",
        }),
        ("pimesh_transfer", {
            "faithfulness": "逐层对齐源码；33.54 M 参数；单折梯度检查通过",
            "deviations": ["D1 数据 BedPress 替代 TIP",
                           "D2 seqlen=1（静态记录，不伪造时序）",
                           "D3 ImageNet 初始化替代作者权重（对基线有利）",
                           "D4 24 关节替代 49 关节 smplx"],
            "result_loso": {"mpjpe_rootrel_mm": 236.73, "sd": 50.71, "n_fold": 13,
                            "baseline_mean_pose_mm": 247.43, "vs_baseline": -0.043,
                            "vs_ridge_174.2": 0.359,
                            "j11_mm": 307.66, "abs_mm": 269.69},
            "verdict": "容量-数据比失配（311 样本 vs 33.5 M 参数），非实现缺陷；不构成方法性否定，不构成 SOTA 声明",
        }),
        ("corrections", {
            "r58_mode_vs_mean": "<=0.5% -> <=2.7%（依据 PAGG_f0.json）",
            "r58_k_curve": "K=1/K=6 与 bias/tr 无产物 -> 由 r59_kcurve.py 重跑并落盘",
            "r58_law_accuracy": "预测误差 <=0.7% -> 同尺度下 <=0.91%；原因是 RMS 与均值尺度混用（Jensen 间隙 1.6%~6.3%）",
            "r58_ceiling_gap": "距天花板 7.2% -> 9.4%（本次重跑）/7.2%（单次抽样），与基线种子噪声同量级",
        }),
        ("new_results", {
            "pagg_two_fold": "mean 复现差 0.65/0.24/1.81/1.05%（5/14/28/50%），七算子排序两折一致",
            "law_reverified": "K=1,16 拟合预测 K=2/4/6/8/12，最大偏差 0.91%",
            "bias_rms": [0.0966, 0.0849, 0.0765, 0.0705],
            "tr": [0.00675, 0.00420, 0.00305, 0.00162],
            "floor_mean_scale": [0.0938, 0.0818, 0.0731, 0.0664],
            "floor_vs_ceiling": [0.531, 0.335, 0.193, 0.083],
            "calib_law": "g ~ spread/best_err，斜率 0.575~0.640，R² 0.67~0.80，跨预算外推 50% 反推 mean_err 误差 4.4%",
            "calib_limit": "spread 对 e² 的绝对 R² 仅 0.04~0.24，只能作相对判据",
        }),
        ("compute", {
            "gpu_new_this_round_h": 1.4,
            "cpu_new_this_round_h": 0.6,
            "note": "本段仅记 R59 新增；历史台账不重算。kcurve 4 预算约 0.4 h，PIMesh LOSO 约 0.5 h，容量对照约 0.3 h",
        }),
        ("h8_r59", {
            "status": "PENDING_AUTHOR",
            "ask": [
                "① TIP 为邮件申请制、作者权重站已死，是否由作者本人发信申请 TIP，或正式把 D 节降级为『架构级迁移评估』",
                "② PIMesh 在 311 样本下 236.7 mm（岭回归 174.2）是否作为 negative result 写入：它说明该架构不可在小样本床上数据上训练",
                "③ 1/K 律量纲更正（RMS vs 均值，Jensen 间隙 1.6%~6.3%）是否需要在论文中显式声明，以免读者按旧口径复算",
                "④ 是否把『距全读出基线 +9.4%，但与基线种子噪声（3.5%）同量级』作为最终表述，替换『距天花板 7.2%』",
                "⑤ 数据区零填充事件是否上报数据管理任务侧修复（本任务只读，未处置）",
            ],
        }),
    ])
    json.dump(e, open(q, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("DECISIONS.r59 written; h8 items:", len(e["r59"]["h8_r59"]["ask"]))


if __name__ == "__main__":
    main()

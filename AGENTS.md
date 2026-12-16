# AGENTS.md｜给 AI 协作者的仓库协议

**适用版本**：`main`（唯一正式版本，2026-12-15，含投稿前定向审核）。本文件是**行为约束**，不是介绍文档；
介绍见 `README.md`，数字见 `VERIFIED_DATA_MASTER.md`。

---

## 1. 只用 URL，不需要历史对话

这个仓库是自包含的。给定
`https://github.com/phr-devil/P56-Task-Oriented-Sparse-Sensing`，你应当能独立完成：
读懂科研问题 → 找到理论原件 → 找到算法实现 → 找到真实结果 → 找到论文框架 → 复现。

**不要**要求用户补传任何 Markdown、截图或历史上下文；**不要**假设存在"上一轮对话"里的数字。
若某个信息在仓库里找不到，正确动作是**报告缺失**，不是推断。

---

## 2. 事实层级（冲突时按此顺序裁决）

1. `_evidence/r62_out/*.json`（含 `R77C_CONFIRM.json`、`R77C_COVERAGE.json`）、`theory/*/EVIDENCE.json` — **机器证据**
2. `_release/FIGDATA.json`、`_release/ASSET_MANIFEST.json` — **交付面数据**
3. `p_b/protocol.py`（SEALED）— **协议定义**
4. `VERIFIED_DATA_MASTER.md` — **数字的唯一书面入口**
5. `ALGORITHM_MASTER.md` / `PAPER_GUIDE.md` / `FIGURE_GUIDE.md` — 方法、主线、图表规范
6. `README.md` / `PROJECT_OVERVIEW.md` / `KNOWLEDGE.md` — 概览与机制
7. `_archive/history/**` — **历史档案，永不作证据**

任何情况下，**行文不得覆盖证据**。若发现文书与 `*.json` 不一致，改文书，不改数字。

---

## 3. 引用纪律（十二条，违反即视为错误输出）

| # | 规则 |
|---|---|
| 1 | 不在同一句里相减不同口径的量（px vs 百分点；SLP px vs BedPress 原生单位） |
| 2 | "未检出差异" ≠ "等效"；"等效" ≠ "无影响"；"不可估" ≠ 0 |
| 3 | 报差异必须带**主体级配对**的均值与 95% CI（条件于固定权重/折划分/完整测试帧）；报等效必须带 TOST 与族内 Holm 结论 |
| 4 | 单区排序、联合布局、鲁棒重排是**三个不同对象**，不得互相代替 |
| 5 | 阴性结果照实写"无净增益"，不写"接近显著""趋势上更好" |
| 6 | 引用任何历史结论前，先查 `ERRATA_INDEX.md` 的 49 条状态 |
| 7 | 不得把"约束被满足 5/5"写成"保证满足"；不得把数字模拟故障写成实测或标定故障 |
| 8 | 不得把 H_OPT（5 个已优化扰动）的改善率写成 H_TEST（4 个未优化扰动）的泛化率：后者只有 3.3% / 23.7% |
| 9 | 不得把"记录调用数 200–3181"写成"等计算预算"；预算声明上限在 `nominal_opt` 上从未生效 |
| 10 | 不得声称跨数据集零样本迁移；只能写"独立数据集的原生任务复验" |
| 11 | 不得把有限敏感性（`stuck` 0.8/1.6/2.4 的 5/5 改善、`noise_s/noise_l` 5/5）泛化为任意扰动稳健：`stuck=0.0` 仅 3/5 折；随机 `loss_known/loss_unknown/multi_fail` 15 个新实例中 12 个方向反转 |
| 12 | 不得把离线数字测量写成实体稀疏采集链、硬件减量、功耗下降或真实故障保证；设备型号/标定/采样率/成本未知就写未知，不编造 |

---

## 4. 不许写的十二类句子（已被证据否证）

1. "零信息地板是 27.15 px" → 现行 **20.20 px**（27.15 不可复现）
2. "鲁棒重排把最坏风险降低 57–63%" → 那是**约束未执行**的产物；现行**最坏扰动损伤**降
   **41.38/44.70/46.01%**，**最坏绝对误差**降 **28.38/30.45/31.43%**——两个百分数分母不同，不可互换
3. "可降低 90%" → 不可复现（源自 `k<B` 退化布局的指标误用）
4. "JAGO 优于固定粒度贪心" → **+0.136 px（B=12）/ +0.047（B=24）/ +0.026（BedPress）**，均等效
5. "IACS 是交互感知鲁棒优化的创新" → 代理 ρ=0.11–0.28，5/5 折失效
6. "`joint_layout` 找到联合最优/穷举最优" → 它是**多起点局部搜索**
7. "所有预算下 `region_mean` 全局最优" → 只在所测范围（B=12/24、72 区、线性标量成本）；
   也不得写"已充分探索全部粒度组合"：起点是满预算 `region_mean`、升粒度须先释放标量，
   6 个鲁棒方法的最终布局**全是** `region_mean`（见 `LIMITATIONS_AND_FAILURES.md` L25）
8. "存在医院/家庭场景差异" → `slp_cache.npz` 的 `site` 字段 13,770 帧**全为 0**
9. "鲁棒收益来自布局×粒度联合优化" → 最终布局 12/12 全是固定 `region_mean`（L26）
10. "在同等计算预算下更优 / 搜索效率更高" → 记录调用数 200–3181 不等（L24）
11. "位置编码有效（或无效）" → 定布局 specialist 坐标列**零方差** ⇒ 数据梯度 0，权重不被数据更新；
    实测效应 5 折 × k=4/8 全 0.000（限定所测配置；不说"weight decay 必然使权重归零"）
12. "解剖结构先验无效" → 只能说"在所测 JAPI 与预算下 ≤0.080 px"
13. "鲁棒布局对任意扰动实现都稳健" → 有限敏感性只在预固定实例成立：`stuck=0.0` 3/5、
    随机缺测/复合故障 12/15 方向反转
14. "用 B 个传感器即可 / 降低功耗或硬件成本" → `B` 是标量输出个数预算，不是实体传感器数、
    采样点数或能耗；本工作仅离线数字测量与数字扰动

完整台账：`ERRATA_INDEX.md`（49 条，四状态）；失败方法：`LIMITATIONS_AND_FAILURES.md` §3。

---

## 5. 改代码的硬约束

- **SEALED**：`p_b/protocol.py` 的 sha256 被 CI 锁为
  `14678defeb9290586495c8b997f14a580ff235250de347860a9c046d99deb3c2`。改它 = 历史数字全部失效，
  必须同时重新生成全部结果并说明，**不得只改协议不重算**。
- **划分**：`folds(k=5, seed=0)` 与 `design_split(seed=2026)` 逐字固定；换划分即换实验。
- **评价调用预算**：任何方法比较必须报 `calls.used / cap / early_stop`；预算未用满要如实写。
- **禁止**：把测试集主体放进设计侧（`design_split` 已有断言）；在选点过程中读外层测试误差；
  用全量 `C` 拟合标准化尺度（BedPress 的历史泄漏点）。
- 新增结论必须同时给：证据 JSON + 可跑脚本 + 一项不变量测试（`p_b/tests/`）。
  固定布局复算/主体级条件 CI/敏感性/覆盖不变量已由 `r77c_derive.py --check` 与
  `p_b/tests/test_r77c_derive.py` 覆盖；不得把历史 2,000 帧/60–62 人链限制套到 R77-C/D。

---

## 6. 交付前必跑（顺序固定）

```bash
python _evidence/r77c_derive.py --check   # 派生统计 + 复算/CI/敏感性/覆盖不变量
python tools/build_figdata.py --check     # 图数据与证据一致（figdata-final-3）
python tools/plot_paper.py --out /tmp/fig # 24 面板 + T1–T11 可重建
python -m pytest p_b/tests -q             # 协议测试
python tools/verify_release.py            # 交付面 + 仓库面 + 未登记文件
# 有数据缓存时还应复跑（只读冻结布局/缓存，不重训/不重搜）：
python _evidence/r77c_confirm.py --out _evidence/r62_out/R77C_CONFIRM.json
python _evidence/r77c_coverage.py --out _evidence/r62_out/R77C_COVERAGE.json
```

全部全绿才算交付。CI（`.github/workflows/verify.yml`）在每次 push 上跑同一套，
另外锁 SEALED 哈希与 `FIGDATA.json` 的可重建性。

---

## 7. 目录禁忌

- 不改 `_archive/`（历史档案，只读）；不把 `_archive/` 的内容当证据引用。
- 不重写 `_release/FIGDATA72.json`、`FIGDATA77.json`（上游冻结源）；要出新图，改
  `tools/build_figdata.py` 的合并逻辑。`_release/FIGDATA77C.json` 是 `r77c_fig.render()`
  写出的**派生快照**（与 `FIGDATA.json.r77` 同源），由生成器维护，不手工编辑。
- 不删 `_evidence/r62_out/` 下任何 JSON：被撤回的结果是**证据**，不是垃圾。
- 不把原始数据（`_data_staging/`）提交入库：许可不允许。

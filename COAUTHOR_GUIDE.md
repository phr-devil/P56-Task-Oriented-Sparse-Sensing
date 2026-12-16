# COAUTHOR_GUIDE｜合作作者使用说明

**你只需要仓库地址**：<https://github.com/phr-devil/P56-Task-Oriented-Sparse-Sensing>
不需要历史对话、不需要额外上传材料、不需要判断"哪个版本是最新的"——`main` 就是唯一正式版本。

---

## 1. 前三十分钟怎么读

| 顺序 | 读什么 | 得到什么 |
|---|---|---|
| 1 | `README.md` §1–§2 | 问题是什么、六条站得住的结论 |
| 2 | `PROJECT_OVERVIEW.md` §1–§3 | 形式化定义、为什么不是普通特征选择、方法骨架 |
| 3 | `VERIFIED_DATA_MASTER.md` §1 + §10 | 口径 + 三档判定（哪些能写、哪些不能写） |
| 4 | `PAPER_GUIDE.md` §2–§4 | 章节顺序 + 主张→证据映射 |
| 5 | `FIGURE_GUIDE.md` §2 | 24 个面板分别支持什么 |

之后按角色深入：写算法读 `ALGORITHM_MASTER.md`，跑数读 `REPRODUCIBILITY.md`，
找边界读 `LIMITATIONS_AND_FAILURES.md`。

---

## 2. 你可以直接引用的（不需要再核）

| 结论 | 数值 | 出处 |
|---|---|---|
| 零信息地板 | **20.20 px** | `FINAL67.json`；`VERIFIED_DATA_MASTER` §1 |
| 等效裕度 | **0.30 px**（预先固定） | `R77C_STATS_V2.json: DEFINITIONS` |
| 布局对比（B=12） | 15.52 vs 17.19 / 17.09 / 17.72 | `R77C_JOINT.json` |
| 布局对比（B=24） | 14.02 vs 15.45 / 15.06 / 16.19 | 同上 |
| 排序 ≠ 布局 | +4.1%（`region_mean` k=12）/ +4.5%（`region_stats`） | `R77C_TRANSFER.json` |
| 鲁棒（约束内，H_OPT） | 最坏绝对 50.14 → 34.87（**−30.45%**，条件 CI 改善率 [29.95,30.94]%）；最坏损伤 34.48 → 19.07（**−44.70%**，CI [43.90,45.55]%）；名义 +0.147（CI [+0.047,+0.241]），5/5 可行 | `R77C_IACS_V2.json` + `R77C_CONFIRM.json` + `r77c_derive` |
| 鲁棒（H_TEST，同批布局） | 绝对 −3.30%（CI [2.52,4.12]%），损伤 −23.70%（CI [20.41,27.08]%） | 同上 |
| 固定布局复算 | 5 折 × 2 方法 × 10 条件与冻结主结果逐位一致（max\|Δ\|=0）；逐折 slack 全正 | `R77C_CONFIRM.json` |
| 有限敏感性（固定布局） | `stuck` 0/0.8/1.6/2.4 差 = −0.248（3/5 折）/−6.016/−15.268/−24.398 px（5/5）；`noise_s/noise_l` 各 5/5 改善；随机 `loss_known/loss_unknown/multi_fail` 15 实例中 **12 方向反转** | `R77C_CONFIRM.json`、`T10` |
| 鲁棒（无约束对照） | 损伤 −64.7%，但 0/5 可行（违反约束） | 同上 |
| Gram 内核 | 偏差 4.5e-8，单候选 ≈40 µs | `r77c_fast.selftest` |
| BedPress（13 主体等权） | 2.809 vs 3.191 / 3.463 / 3.327（原生单位） | `R77C_BEDPRESS_V2.json` + `r77c_derive` |
| 评价预算 | 声明 200/300，记录 200–3181 ⇒ 只能比同标量预算 | `r77c_derive.budget_audit` |

---

## 3. 你必须自己核的（四处最容易写错）

1. **单位**：SLP 是 px，BedPress 是原生质心单位。任何"BedPress 误差 2.8 px"都是错的。
2. **两种参考**：鲁棒结论的"可行"依赖参考布局（名义最优 vs 能量序），差约 1.5 px，会翻转判定。
   还有**两种改善率**：`I_abs`（分母 `W_ref≈50 px`）与 `I_damage`（分母 `D_ref≈34 px`）。
   写"降低 44.7%"必须说明是损伤率，否则数字与句子不匹配。
3. **两种下降**：绝对下降（px）与相对损伤下降（比例）不能互替，也不能相加。
4. **测量链与推断边界**：设备型号、物理 kPa 标定、采样率、功耗、硬件成本**未知/未核证**；
   `region_mean` 是标准化对数场均值，不是物理平均压力；SLP 标签来自 RGB 视频估计并单应
   配准（非独立真值），BedPress `C11` 是压力场派生质心。结论是离线数字测量与数字扰动研究，
   不宣称实体稀疏采集链/传感器减少/硬件减量/功耗下降/真实故障保证；所有主体级 CI 是
   **条件区间**（固定权重/折划分/完整测试帧），不覆盖重训与模型选择；`0.30 px` 是度量
   等效裕度而非临床阈值。详见 `VERIFIED_DATA_MASTER.md` §15 与 `LIMITATIONS_AND_FAILURES.md` L18/L27。

---

## 4. 分工建议

| 角色 | 建议负责 | 依赖文档 |
|---|---|---|
| 主笔 | §1 §2 §6 | `PROJECT_OVERVIEW`、`VERIFIED_DATA_MASTER` §1、`LIMITATIONS` §2 |
| 方法作者 | §3 §4.5 | `ALGORITHM_MASTER` §1–§5、§7 |
| 实验作者 | §4.1–§4.4 | `REPRODUCIBILITY`、`R77C_*_V2.json` |
| 外部验证 | §4.6 | `R77C_BEDPRESS_V2.json`、BedPress 原始许可 |
| 图表 | 全部图 | `FIGURE_GUIDE`、`tools/plot_paper.py` |
| 统计审读 | §2.5 §4 | `ALGORITHM_MASTER` §7、`ERRATA_INDEX` |

---

## 5. 你能改什么、不能改什么

**可以改**：任何 Markdown 的行文、图表文字、章节结构；新增分析（需附证据文件与测试）。
**不可以改**：

| 冻结项 | 原因 |
|---|---|
| `p_b/protocol.py` | SEALED，CI 锁 sha256；改 = 全部历史数字失效 |
| `_release/MODEL_INDEX.json` 里的权重 | 30 个权威权重，重训即换实验 |
| `_evidence/r62_out/*.json` | 已发布证据（含 `R77C_CONFIRM.json`、`R77C_COVERAGE.json`）；新增写新文件名，不覆盖 |
| `theory/` | T05-C 冻结包，27 项 SHA256SUMS |
| `_archive/` | 历史档案，只读 |

要改上述任一项，正确流程：新分支 → 全量重算 → 更新 `VERIFIED_DATA_MASTER` 与 `ERRATA_INDEX`
→ CI 全绿 → 合并。**不允许只改一处**。

---

## 6. 引用与致谢格式

```
P56 Task-Oriented Sparse Sensing (2026). GitHub:
https://github.com/phr-devil/P56-Task-Oriented-Sparse-Sensing
结果引自 _evidence/r62_out/<file>.json（<字段>）。
```

数据来源必须单独致谢：SLP 受压卧床数据集（按其原始许可）、
BedPress（Zenodo `10.5281/zenodo.21714898`，CC BY 4.0）。

---

## 7. 审读清单（提交前逐项打勾）

- [ ] 每个数字在 `VERIFIED_DATA_MASTER.md` 有同值
- [ ] 每张图可用 `python tools/plot_paper.py` 重建
- [ ] 没有 `AGENTS.md` §4 的十类句子
- [ ] 等效/未检出/证据不足三者用词正确
- [ ] limitation 段包含单数据集、模拟扰动、经验约束、无同任务第二数据集
- [ ] 阴性结果（JAGO/IACS/位置/拓扑）写成"方法边界"而不是"未来工作"
- [ ] 单位在表头与坐标轴都写明

# STATE｜当前状态快照（截至 2026-12-15，R77-Final-Patch）

**一句话**：项目已交付。`main` 是唯一正式版本；科学结论、算法实现、证据、图表、复现入口
全部就位并互相可追溯。**不再开展新的算法轮次**。

---

## 1. 交付状态

| 项 | 状态 |
|---|---|
| 分支 | `main`（无并行研发分支；历史分支只作记录） |
| 交付标签 | `v1.5-r77-final-patch`（快照）；`v1.0`–`v1.4` 为历史快照 |
| 文档 | 17 份根目录文档（见 `README.md` §4），**无版本分层**；历史轮次报告在 `_archive/history/` |
| 图数据 | `_release/FIGDATA.json`（`figdata-final-2`），唯一入口 |
| 绘图 | `tools/plot_paper.py`（24 面板 + 9 组 csv/tsv） |
| 证据 | `_evidence/r62_out/*.json`（R72 及以后全部保留，不覆盖） |
| 理论 | `theory/` 27 项 SHA256SUMS 通过，字节未改 |
| 权重 | 30 个（`_release/MODEL_INDEX.json`），字节未改 |
| 协议 | `p_b/protocol.py` SEALED，哈希未变 |
| CI | `.github/workflows/verify.yml`：哈希 + 测试 + 图重建 + 不变量，全绿 |

## 2. 已结束的工作线

| 线 | 结论 | 状态 |
|---|---|---|
| 任务导向布局搜索 | 显著优于能量序/均匀/随机 | **已收口** |
| 单区排序 vs 联合布局 | 不等价（4.1–4.5%） | **已收口** |
| 精确 Gram 评分 | 精确（4.5e-8）、40 µs/候选 | **已收口** |
| 约束鲁棒布局 | H_OPT 绝对 −30.5%、损伤 −44.7%，5/5 可行；H_TEST 仅 3.3%/23.7% | **已收口（口径修正后）** |
| JAGO（粒度×布局） | 无净增益（+0.136 px） | **阴性，不再开发** |
| IACS（交互代理） | 代理失效（ρ<0.3） | **阴性，不再开发** |
| 位置元数据 | 坐标列零方差 ⇒ 数据梯度 0、效应 0.000（所测配置） | **已定边界** |
| 解剖拓扑 | ≤0.080 px，无可检出收益 | **边界已定** |
| BedPress | 原生任务排序复现 | **已收口** |

## 3. 不做什么（明确）

- 不重训 JAPI、不跑全量消融、不做大规模新数据集搜索。
- 不再优化 JAGO / IACS——它们已有可信阴性结论，继续调参无科学收益。
- 不改 `p_b/protocol.py`、`theory/`、冻结权重。
- 不为未验证的结果生成图或数字。

## 4. 资产规模（以清单为准，不在此处硬编码）

| 面 | 位置 | 说明 |
|---|---|---|
| 交付面 | `_release/ASSET_MANIFEST.json` / `ASSET_MANIFEST.md` | 逐文件 sha256；分组计数写在文件头 |
| 仓库面 | `_release/REPO_MANIFEST.json` | 每个入仓文件（含 `class=history` 的归档） |
| 冻结权重 | `_release/MODEL_INDEX.json` | 30 个，≈9.27×10⁵ 参数 |
| 理论包 | `theory/SHA256SUMS.txt` | 27 项 |
| 历史档案 | `_archive/history/` | 轮次报告与早期路线，只读 |
| 图与表 | `_release/figures/` | 24 面板 × {png, svg} + 17 面板 CSV + `tables/` T1–T9 |

> 数字会随文档修订变化，因此**不在文档里写死**；查当前值请读清单文件头部的计数表。

## 4b. 冻结判定

**R77-Final-Patch COMPLETE — Algorithm and Experiment Development Frozen —
Ready for Manuscript Preparation.**

算法、实验与统计开发**冻结**：不再提出 R78、新算法变体、新实验矩阵或进一步红队审查。
本轮之后只允许两类动作：① 论文写作；② 在发现**新的错误证据**时按 `ERRATA_INDEX.md` 的流程
收窄或撤回表述（不新增实验）。

**2026-12-15 最终文字收口**：修正五类表述——BedPress `C11` 标签来源与性质、主体级推断的覆盖范围、
Gram 维度与计算量口径、测量算子/预算的硬件含义、位置编码归因。无算法、数据、权重或协议变更。
自此**科研正式冻结**，仅进入论文撰写阶段。

## 5. 最近一次全量验证

```bash
python -m pytest p_b/tests -q          # 全绿
python tools/verify_release.py         # 交付面 / 仓库面 / 未登记
python _evidence/r77c_derive.py --check   # 派生统计恒等式
python tools/build_figdata.py --check  # 图数据一致
python tools/plot_paper.py --out /tmp/fig   # 24 面板可重建
```

结果见 §4 与 CI 运行记录。CI 环境不装 torch、无原始数据 ⇒ 少量断言按设计 `skip`
（不是失败，见 `REPRODUCIBILITY.md` §8）。

## 6. 若有人接手，先看这三个文件

1. `HANDOFF.md`——交接清单与"不要做"清单
2. `VERIFIED_DATA_MASTER.md` §1 + §10——口径与三档判定
3. `LIMITATIONS_AND_FAILURES.md` §5——U1–U8 缺口

## 7. 版本说明（为什么只有一份）

历史上按轮次（R60…R77）各有独立报告，导致同一指标出现多个数值与多个"最新"入口。
现行做法：**轮次报告全部移入 `_archive/history/`，根目录只保留一套现行文档**；
被取代/撤回的表述集中在 `ERRATA_INDEX.md`（45 条）。
`git log` 与历史标签提供第二重溯源，无需靠文档版本号。

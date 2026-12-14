# P-B 首轮 CPU DEV 执行计划（S0 主判别）

> 日期：2026-11-23（R10 起草，**R11 定稿**）。状态：`PLANNED_NOT_RUN`。
> 本文件是**执行计划**，不是授权，也不是结果。`preflight.py` 未放行前，任何一条命令都不会产出。
> 锁：`SEALED=NOT_STARTED`、`WRITING_LOCKED`、`FIGURE_DRAWING_LOCKED`、无新增数据库、核心 Claim 不动。
>
> **首轮最小授权档（唯一建议批准的范围）**：任务 `P-B`、版本 `S0`、`k=18`、三臂、LOSO 22 折、单次运行。
> S1–S3 只保留方案（§4），**不随首轮运行**；如需敏感性须另批一次授权。

## 1. 要回答的唯一问题

在**同一 18 节点预算**下，`L_region1`（A）、`L_freq`（B）、`L_freq_matched`（C）三臂的区域份额
可恢复性是否有差异；若 A-vs-B 有差异，该差异是否**只由"哪些区有节点"解释**。

判读顺序写死，不得跳步（R6）：

1. **A vs B**：若无差异 → `NO_DECOUPLING`，停止，不解释机制。
2. **B vs C**（同 `n_r`、只动区内位置）：若无差异 → **`COVERAGE_BOUND`**，最强表述为
   "区域节点数（而非区内位置）决定功能可恢复性"。这是合法终点。
3. 两步都过，才谈 C11。

## 2. 固定配置（不得在执行时更改）

| 项 | 值 | 来源 |
|---|---|---|
| 节点预算 | `k = 18` | `K_BUDGET` |
| 划分 | LOSO 22 折（留一受试者） | `run_pb` 主循环 |
| 臂 | `region1`, `freq`, `freq_matched` | 三臂，顺序即判读顺序 |
| 主指标 | `M4a`（CVaR₉₀，ACTIVITY_EQUAL） | `CVAR_POPULATION_PRIMARY` |
| 敏感性 | `M4a_pool`（FRAME_POOLED）、`M3`、`M2`、`M1`、`M4b` | 同表报告 |
| 零质量 | `ĈS≡0`，`ZFR` 单列 | 均匀填**禁止** |
| 热度 | 记录等权（ACTIVITY_EQUAL） | `HOTNESS_PRIMARY` |
| 岭参数 | `alpha ∈ {1e-2,1e-1,1,10,100}` × 内层 5 折，**仅训练受试者内选** | `recon_ridge` |
| 尾部 | `k=(N+9)//10` 整数运算；`N<100` → NaN | `cvar_tail` |
| bootstrap | 10,000 次 / 种子 20261123 | `paired_stats` |
| 截断上限 | 517.11 kPa | `CAP_KPA` |

## 3. 命令（逐版本，输出目录不得预先存在）

```bash
python p_b/preflight.py            # 必须 exit 0，否则一行都别跑
python p_b/run_pb.py --version S0 --arms region1,freq,freq_matched --out _runs/PB_S0_20261123
```

`--out` 必须不存在：`run_pb` 用 `mkdir(exist_ok=False)`，防止覆盖旧结果。

## 4. 评价集 S0–S3（预注册，非事后挑选）

| 版本 | `cap` | 额外处置 | 用途 |
|---|---|---|---|
| **S0** | 是 | — | **主分析** |
| S1 | 否 | — | 原始值敏感性（暴露 >517 kPa） |
| S2 | 是 | 剔除 100% 触顶记录 `(14,0)` | 单条极端记录的杠杆检验 |
| S3 | 是 | 剔除**任一 sensel 触顶**的整帧 | 未截断帧子集上重算 M2–M4 |

判定：**S0 与 S1 符号相反 → `NOT_ROBUST_TO_CENSORING`**，此时不得只报 S0。

> **R10 修正（必须知道）**：`VERSIONS["S3"]["drop_clipped_frames"]` 此前**从未被 `run_pb` 读取**，
> S3 会静默等于 S0——即报告一个并不存在的敏感性分析。现已在 `run_pb` 接线：
> 一帧只要有一个 sensel 达到 `CAP`，整帧从**输入与目标同时**剔除；剔净（<100 帧）的记录整条丢弃并计数。
> 掩码与折无关，只算一次。S3 的 `manifest.json` 会写 `s3_frame_filter.enabled/frames_in/frames_kept/records_dropped`，
> **首次执行必须核对 `frames_kept < frames_in`**，否则说明掩码没生效。
>
> **R11 实测（只读计数，无拟合）**：`_evidence/r11_s3_count_audit.py` 用**生产函数**
> `P.frames_within_cap()` 遍历 462 条记录，结果 `S3_LOGIC_CONSISTENT_WITH_DATA`：
>
> | 量 | 值 |
> |---|---|
> | 总帧数 | 324,747 |
> | 保留 | 316,633（**剔 8,114 帧，2.50%**） |
> | 受影响记录 | **246 / 462**（与冻结审计 `n_records_with_values_ge_cap=246` 完全一致） |
> | 整条剔净的记录 | **1**（即 `(14,0)`，与 `FULLY_CLIPPED_RECORD` 一致，`kept=0`） |
>
> 四项交叉核对全部通过（记录集合、逐记录触顶帧比例、`(14,0)` 全剔、`kept<in`）。
> 因此"`frames_kept == frames_in`" 这条中止条件在真实数据上**不会**被误触发，S3 是有内容的敏感性。
> 注意：S3 的布局热度仍按**全集**计算（合同 §7 只要求重算 M2–M4），这不是疏漏。

## 5. 落盘与复现

`_runs/PB_S0_<date>/` 下四个文件：

| 文件 | 内容 |
|---|---|
| `per_subject.json` | 22 个受试者的逐臂聚合指标 + 逐记录（activity/arm/hparams） |
| `summary.json` | 逐对比较的 `paired_stats`（均值/CI/符号一致率）、`POPULATION_SENSITIVE` 与 `ZFR_HIGH` 守卫标记 |
| `folds.json` | 每折三臂布局（节点索引）、逐区 `n_r`、`hotness` 诊断（Jaccard） |
| `manifest.json` | 运行时间、python/numpy 版本、**data md5**、**protocol sha256**、`protocol.py`/`run_pb.py` 的 sha256、全部常量、`elapsed_s`、`s3_frame_filter`、**`provenance`（来源标签）** |

**来源标签（R11 新增，强制）**：`manifest.provenance` 与 `summary.provenance` 取值为
`HOST_AUTHENTICATED` 或 `PROVENANCE_UNAUTHENTICATED_AUTHOR_WAIVER`。若本项目走的是受限豁免，
所有产物都会带后者与 `provenance_authenticated=false`——**这是给读者看的，不能删，也不能改写成已认证**。

复现要求：`manifest.protocol_sha256` 必须等于待签的 `f7e2b131…`；`code_sha256` 与 `p_b/CODE_VERSION.json`
一致。**负结果同样保留**（`NO_DECOUPLING` / `COVERAGE_BOUND` 分支不删目录、不改指标）。

## 6. 资源与中止

- 数据装载：462 条记录、≈32.5 万帧、`float32` ≈ 0.47 GB；峰值内存估计 **2–3 GB**。
- 计算：每折 3 臂 × 26 次岭解（5 alpha × 5 内层 + 终拟合）；**估计 10–40 分钟/版本**，
  四版本 **40–150 分钟**。这是结构估算，**不作断言**——实际值以 `manifest.elapsed_s` 记录后回填。
- 中止条件（任一触发即停，保留现场）：
  1. `preflight.py` 非 0；
  2. `manifest.data_md5 ≠ b1c5d467036bbc71cb9f900ad2588b89`；
  3. 任一臂 `ZFR > 0.05`（零质量守卫）→ 不得单独用 `M4a` 下结论；
  4. `M4a` 与 `M4a_pool` 符号相反 → `POPULATION_SENSITIVE`，两个都不主张；
  5. S3 的 `frames_kept == frames_in`（掩码失效）→ 停止并查，不得把 S3 当敏感性结果。

## 7. G5 最小授权范围

门禁逐项核对，**笼统的"可以跑"会被拒**（`preflight.evaluate` 的 G5 分支）。两个档位：

**A. 最小可行（推荐先批这个）**

```
status      = GRANTED
tasks       = ["P-B"]
versions    = ["S0"]
arms        = ["region1", "freq", "freq_matched"]
granted_at  = <日期>
raw_quote   = <作者原话>
```

足够回答 A-vs-B 与 B-vs-C 两个判别，也就是 C11 的全部前提。运行 1 次，10–40 分钟。

**B. 含敏感性（少一次往返）**

```
versions = ["S0","S1","S2","S3"]      # 其余同上
```

代价：4 倍运行时间、4 套结果要一并解释；且 S0/S1 符号若相反会多出一个 `NOT_ROBUST_TO_CENSORING` 分支。

**不含在授权内的**：GPU、SEALED、绘图、写稿、新增数据库、修改核心 Claim、换布局/换预算（`k≠18`）。

## 8. 执行后必做（不等授权）

1. 把 `manifest.elapsed_s`、`s3_frame_filter`、`code_sha256` 回填 `STATE.md`；
2. 无论结果正负，写 `RESEARCH_RECORD.md` R11，并把 `summary.json` 的守卫标记逐条列出；
3. 若落到 `COVERAGE_BOUND`，按预置分支改写 Claim 强度，**不得**保留 C11 原表述。

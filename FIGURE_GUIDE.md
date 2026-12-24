# FIGURE_GUIDE｜图表规范与数据入口

**唯一绘图入口**：

```bash
python tools/build_figdata.py                 # 生成 _release/FIGDATA.json（确定性）
python tools/plot_paper.py --out paper_figures
```

产出：**24 个面板** × `{png, svg}` + 17 个面板 CSV + `tables/T1–T11.{csv,tsv}`（UTF-8 无 BOM，
Origin / Excel / pandas 直接读）。**不要**直接读 `FIGDATA72.json` / `FIGDATA77C.json`
——它们是上游冻结源/派生快照，不是入口。

---

## 1. 数据入口与字段契约

| 层 | 文件 | 角色 |
|---|---|---|
| 入口 | `_release/FIGDATA.json` | 唯一图数据；`version="figdata-final-3"`；`paper` 段 17 面板、`r77` 段 7 面板 + 派生块（`rates`/`budget`/`gran_attribution`；`B4_robust` 另含 `confirm` 与 `sensitivity`） |
| 上游 | `_release/FIGDATA72.json` | 冻结源（R72 口径，逐位未动），由 `build_figdata.py` 原样并入 `paper` 段 |
| 派生 | `_release/FIGDATA77C.json` | `r77c_fig.render()` 写出的快照，与 `FIGDATA.json.r77` 同源；**不是**入口 |
| 派生统计 | `_evidence/r77c_derive.py` | 主体等权 / 两率两组 / 预算 / 粒度归因 / 确认、敏感性、覆盖摘要；`--check` 校验恒等式 |
| 预算曲线统一口径 | `_evidence/r62_out/R67_SUBJEQ.json` | 由 `_evidence/r67_subjeq.py` 从 XEVAL66/67 逐帧 `frame_err` 重建：102 名受试者等权；Fig3b/Fig3d 与 G0a/G0b 共用（`FINAL67.table.*.err_px` 是关节等权 5 折均值，不得与配对差直接相减） |
| 确认/敏感性证据 | `_evidence/r62_out/R77C_CONFIRM.json` | 固定布局复算、逐主体误差、逐折 slack、条件 CI、有限敏感性 |
| 覆盖核查 | `_evidence/r62_out/R77C_COVERAGE.json` | 外层折/设计侧/历史链覆盖与主体隔离 |
| 证据 | `_evidence/r62_out/*.json` | 数字的机器源 |
| 表格 | `_release/figures/tables/T1–T11.{csv,tsv}` | R77 面板与新增确认/敏感性表的逐行数据 |

每个 `r77` 面板带 `meta`：`purpose` / `sample` / `model` / `budget` / `error_bar` /
`claims_supported` / `claims_not_supported`。**画新图前先读 `meta`**。

**单位纪律**：SLP 一律 px（14 关节平均欧氏距离 × `DIAG=209.57099`，主体等权，仅可见关节）；
BedPress 一律**原生质心单位**。两者**不可**画在同一坐标轴、不可相减、不可换算。

---

## 2. 面板清单（24 个）

### 2.1 paper 段（17 个）

| ID | 内容 | 单位 | 误差棒 | 主要主张 | 位置 |
|---|---|---|---|---|---|
| `G0a_budget` | k → 平均关节误差（plain，主体等权 frame_err） | px | 无（单条曲线） | 误差随 k 单调下降 | 正文 |
| `G0b_paired_delta` | 每 k 的 energy − 任务导向选点（同 102 主体配对，主体等权） | px | 95% 主体级配对 bootstrap CI（非重训方差） | 9 个预算点中 7 个 CI 不含 0；k=2/5/6 跨零（k=5 点估计为负），不得写"所有预算显著" | 正文 |
| `G1_external` | 6 个外部基线 − `nomopt`（k × 方法热图） | px | 无 | 几何基线全面更差 | 正文 |
| `F1_magnitude` | 4 类扰动的相对误差变化 | %Δ vs 标称 | SD（n=30 布局-折记录） | 扰动类别量级差异 | 正文 |
| `F2_scatter` | whole vs failure 逐布局散点 | %Δ | 无 | 两族风险相关性（ρ 存于数据） | 正文/补充 |
| `F3_methods` | 方法 × 扰动轴 − `nomopt` | px | 无 | 鲁棒重排的名义代价 | 补充 |
| `F4_rule_comparison` | `diff_sel` vs `diff_unseen` | px | 无 | 耦合量 = 两者差 | 补充 |
| `F5_satisfaction` | 候选满足率 vs ε | % | 无 | 逆向设计可用性 | 补充 |
| `F6_forest` | 方法 − `nomopt` 森林图 | px | 存储的簇 CI | 各方法排序 | 正文 |
| `F6b_failure` | 失效轴效应 vs MDD | px | MDD 阈值（**不是 CI**） | 失效轴上区分度 | 补充 |
| `F7a_missing_ratio` | 丢失/部分位移损伤比（跨解码器） | 比值 | 无 | 比值随解码器变化 | 正文 |
| `F7b_balanced_delta` | 净零 − 部分（pp） | pp | 无 | 净零不更糟 | 正文 |
| `F7c_transfer` | 跨解码器损伤排序 Spearman | ρ | 无 | 排序可迁移性 | 正文 |
| `F8_subadditive` | m → 实测 vs 一阶和 | % | 无 | 一阶可加性失效范围 | 正文 |
| `F9_kstar` | ε → 最小 k（逐折） | px, k | 无 | 反查表；缺点=未达阈值 | 正文 |
| `TC1_equal_nominal` | 合成反例：同名义风险、不同噪声敏感度 | 风险 / 方差 | 无 | C1 存在性 | 正文（理论） |
| `TC2_context_reversal` | 合成反例：单区排序在布局内反转 | 损伤贡献 | 无 | C2 存在性 | 正文（理论） |

> `TC1`/`TC2` 是**合成构造**，不是床垫实测；图注必须写明，数据来自 `theory/*/EVIDENCE.json`。

**G0a/G0b 口径（2026-12-24 统一）**：两图共用 `_evidence/r62_out/R67_SUBJEQ.json`——先按受试者取
逐帧 `frame_err` 均值，再对 102 名受试者等权（21/21/20/20/20 折拼接）。因此
`mean(energy) − mean(plain) = 主体级配对差均值` 逐 k 成立（同一批主体、同一评估帧）。
`FINAL67.json:table[k].*.err_px` 为关节等权 5 折均值，`delta_px`/`ci` 为主体等权配对差；
两者不可混用。`G0b` 的 k=2/5/6 区间跨零，写作只能报点估计+区间，不得宣称全部预算显著。

### 2.2 r77 段（7 个）

| ID | 内容 | 单位 | 误差棒 | 主要主张 | 位置 |
|---|---|---|---|---|---|
| `C1_joint` | 7 方法 × B=12/24 外层误差 | px | 折间 SD | 任务导向 ≫ 基线 | 正文 §4.1 |
| `C2_transfer` | 跨粒度迁移惩罚（k=12） | % | 无 | 迁移代价 ≤2.3% | 正文 §4.2 |
| `C3_equivalence` | 拓扑/归一化森林（族内等效着色） | px | 主体级 95% CI | A1−L1 等效；A1−I1 可检出 | 正文 §4.4 |
| `C6_joint_equiv` | JAGO vs 六基线森林 | px | 主体级 95% CI | JAGO 无净增益 | 正文 §4.3 / 补充 |
| `C4_robust` | 名义 / H_OPT 最坏绝对 / H_TEST 最坏绝对（6 方法 × 3 组柱） | px | **仅 `nominal_opt`/`robust_ls` 的 H_OPT/H_TEST 最坏绝对柱叠加主体级条件 95% CI**；其他柱无误差棒 | 绝对 −28~−31%、损伤 −41~−46%（H_OPT）；H_TEST 仅 −3.3%/−23.7%；新增 CI 与敏感性仅作有界/条件陈述 | 正文 §4.3 |
| `C5_bedpress` | BedPress 5 方法（13 主体等权） | **原生单位** | 折间 SD（非主体 CI） | 排序复现 | 正文 §4.6 |
| `C7_mlp_position` | 位置通道三变体效应 | px | 无 | 全 0（无信号） | **补充材料** |

**C4 读法**：每组三根柱 = 名义 `R_0`、H_OPT 最坏绝对、H_TEST 最坏绝对。两组"最坏"评价的是
**不同的扰动集合**，不能相减；`robust_ls_uncon` 的 H_OPT 最坏最低但**不可行**（0/5，违反名义约束），
必须在图注写明，否则会被误读为"最好的方法"。图中不画百分数——两个改善率分母不同，
画在同一根轴上会诱导错误比较。

**C4 本次更新**：保留 24 面板结构与 6 方法 × 3 组柱，仅对 `nominal_opt` 与 `robust_ls` 的
`h_opt_worst_abs` / `h_test_worst_abs` 柱叠加**主体级条件 95% CI 误差棒**（10,000 次配对主体
聚类 bootstrap，条件于固定权重/折划分/完整测试帧；见 `meta.error_bar` 与脚注）。
改善率 CI 与逐折 slack 在 `T5` 新增列与 `T11_robust_confirm_ci`；敏感性在 `T10_robust_sensitivity`。
`C5` 仅图注说明（折间 SD 非主体 CI），数据与图像不变；`C1/C2/C3/C6/C7` 数值与图像不受影响。

**C5 读法**：柱高为 **13 名受试者等权**的原生单位误差；误差棒是**折间 SD**，不是主体级 CI
（5 折的测试主体数为 3/3/3/2/2，不能给出有意义的主体级区间宽度）。主体级配对差见 T7。

---

## 3. 表格清单（T1–T11）

| 表 | 内容 | 关键列 |
|---|---|---|
| `T1_joint_layout` | 七方法 × 两预算 | `budget_scalars, method, err_px_mean, err_px_sd_fold, eval_calls_mean/min/max/cap` |
| `T2_transfer_grid` | 粒度 × k × (value/joint) | `granularity, k_regions, sel, err_px` |
| `T3_topology_equivalence` | 拓扑/归一化 12 格/族 | `compare, k_regions, layout, mean_px, ci_lo, ci_hi, p_holm_diff, p_holm_tost, claim` |
| `T4_joint_equivalence` | JAGO 六组配对 | 同上 |
| `T5_robust_design` | 六方法名义/最坏/可行/调用 + 两率两组 + 预算 + **条件 CI 尾列** | 旧列保留；新增 `h_opt_I_abs_pct, h_opt_I_damage_pct, delta_nominal_px, h_test_*, declared_eval_cap, eval_calls_min/max, cap_enforced`；投稿前新增 10 个 `*_ci95_lo/hi` 列（仅 `robust_ls` 行有值） |
| `T6_bedpress` | 五方法原生单位 | `err_native_config_equal, sd_fold, err_native_subject_equal, n_subject, sd_subject` |
| `T7_bedpress_paired` | 主体级配对（n=13） | `pair, mean_diff_native, ci_lo, ci_hi, mean_diff_from_subject_equal, matches_subject_equal` |
| `T8_mlp_position` | 位置通道三变体 × k | `variant, k_regions, position_effect_px` |
| `T9_decoders` | 交叉解码器 | `k_regions, condition, decoder, err_px_mean` |
| `T10_robust_sensitivity`（新） | 固定布局有限敏感性：4 `stuck` 幅值 + 25 随机实例 | `instance_id, kind, setting_or_amplitude, nominal_opt_px, robust_ls_px, diff_px, reduction_pct, folds_robust_better, direction` + 逐折 `nominal_opt_f0..4, robust_ls_f0..4, diff_f0..4` |
| `T11_robust_confirm_ci`（新） | 固定布局复算后的五类指标主体级条件 CI | `metric, contrast, point, ci95_lo, ci95_hi, unit`（18 行） |

CSV 与 TSV 内容相同（分隔符不同），UTF-8 无 BOM，数值 6 位有效数字，空串表示不适用。

---

## 4. 绘图纪律

1. **只画有真实数据的面板**；缺数据写 `status: pending`，不画假图、不插值补点。
2. **误差棒必须说明是什么**：SD（折间）/ CI（主体级配对）/ MDD（阈值，不是 CI）。三者不可混标。
3. **坐标轴必须带单位**；比例与像素不可共用一根轴。
4. **森林图必须标"是否族内等效"**（C3 用颜色区分：蓝=族内等效，红=未通过）。
5. **不得手工改数**：任何数值修正都改上游证据或 `build_figdata.py`，不直接编辑图。
6. **不改别人的成品图**：合作作者已完成的图保留，只在数据层面提供可重建入口。
7. **预算曲线与配对差用同一主体等权口径**：G0a/G0b/Fig3b/Fig3d 均读 `R67_SUBJEQ.json`；不得拿
   `FINAL67.table.*.err_px`（关节等权 5 折均值）与 `delta_px` 直接相减或混画。

---

## 5. 校验

```bash
python tools/build_figdata.py --check   # FIGDATA.json 与证据一致
python tools/plot_paper.py --out /tmp/fig
ls /tmp/fig | grep -c '\.png'           # 期望 24
ls /tmp/fig/tables | wc -l              # 期望 23（11 表 × {csv,tsv} + README_TABLES）
```

CI 在每次 push 上跑同样两条，并额外断言面板/表格计数与 `FIGDATA.json` 字节不变。

---

## 6. 合作作者图件更新清单

| 类别 | 图 | 动作 |
|---|---|---|
| **需要重绘/更新成品图** | `C4_robust`（png/svg） | 使用本次生成的 `_release/figures/C4_robust.{png,svg}`；误差棒仅叠加在 `nominal_opt`/`robust_ls` 的 H_OPT/H_TEST 最坏绝对柱；脚注注明"subject-clustered 95% conditional CI；仅两方法"；同时更新图注、`T5`/`T11` 引用 |
| **需要更新图数据/重绘（2026-12-24）** | `G0a_budget`（csv/png/svg） | 主体等权 `frame_err` 统一口径（与 `G0b` 同源 `R67_SUBJEQ.json`）；使用 `_release/figures/G0a_budget.{csv,png,svg}`；`G0b_paired_delta` 数值/图像未变，但图注需说明只有 7/9 个预算点 CI 不含 0（k=2/5/6 跨零） |
| **只需改图注/元信息** | `C5_bedpress`、`G0b_paired_delta` | 图与数据不变；`C5` 明确误差棒=折间 SD、非主体级 CI；`G0b` 明确主体级配对 CI 与跨零预算点 |
| **不受影响（仅确认数据重建一致）** | `C1_joint`、`C2_transfer`、`C3_equivalence`、`C6_joint_equiv`、`C7_mlp_position`、`G1/F1–F9/TC1/TC2` | 数值与图像未变；`FIGDATA.json` 仅 `version` 与 `r77.B4_robust` 的 confirm/sensitivity/meta 更新 |
| **新增表格** | `T10_robust_sensitivity`、`T11_robust_confirm_ci`；`T5_robust_design` 尾部 10 个 CI 列 | 同步到论文补充表/正文引用；不要改旧列名或 ID |
| **文字/数据入口** | `_release/FIGDATA.json`（`figdata-final-3`）、`VERIFIED_DATA_MASTER.md` §8.6–8.8/§15 | 合作作者只从这些入口取数 |

# 表格数据（Origin / Excel / pandas 可直接读）

所有 `.csv` 与 `.tsv` 内容相同，仅分隔符不同。UTF-8 无 BOM。
数值统一 6 位有效数字；空串表示该字段不适用。

| 表 | 内容 | 行数 | 关键列 |
|---|---|---|---|
| `T1_joint_layout.csv` | 见 `_release/FIGDATA.json` → `r77` 段对应面板 `meta` | — | — |
| `T2_transfer_grid.csv` | 见 `_release/FIGDATA.json` → `r77` 段对应面板 `meta` | — | — |
| `T3_topology_equivalence.csv` | 见 `_release/FIGDATA.json` → `r77` 段对应面板 `meta` | — | — |
| `T4_joint_equivalence.csv` | 见 `_release/FIGDATA.json` → `r77` 段对应面板 `meta` | — | — |
| `T5_robust_design.csv` | 见 `_release/FIGDATA.json` → `r77` 段对应面板 `meta` | — | — |
| `T11_robust_confirm_ci.csv` | 见 `_release/FIGDATA.json` → `r77` 段对应面板 `meta` | — | — |
| `T10_robust_sensitivity.csv` | 见 `_release/FIGDATA.json` → `r77` 段对应面板 `meta` | — | — |
| `T6_bedpress.csv` | 见 `_release/FIGDATA.json` → `r77` 段对应面板 `meta` | — | — |
| `T7_bedpress_paired.csv` | 见 `_release/FIGDATA.json` → `r77` 段对应面板 `meta` | — | — |
| `T8_mlp_position.csv` | 见 `_release/FIGDATA.json` → `r77` 段对应面板 `meta` | — | — |
| `T9_decoders.csv` | 见 `_release/FIGDATA.json` → `r77` 段对应面板 `meta` | — | — |

**单位纪律**：`px` 列一律为像素；`frac` 列为 0–1 比例；BedPress 的 `native` 列为原生质心单位，**不可**与 px 混算。

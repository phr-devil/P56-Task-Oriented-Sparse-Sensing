# REPRODUCIBILITY｜复现手册

**两条路**：
① 只重绘图表 + 跑协议测试 → **2 分钟**，不需要 GPU、不需要原始数据；
② 从零重算全部数字 → **约 1.5 CPU·h**（含 599 s 搜索与 239 s 位置诊断），需要原始数据缓存。

---

## 1. 你能得到什么 / 不能得到什么

**能**：交付面逐文件哈希、全部协议测试、24 个面板与 9 组表格、R77 系列重算（599 s + 239 s + 20 s）。
**不能**：从零重训 30 个 JAPI 权重（约 30 个模型，GPU 级成本，且与本轮结论无关）；
原始压力数据（许可限制，仓库不分发）。

---

## 2. 环境

| 依赖 | 版本 | 必需性 |
|---|---|---|
| Python | 3.11.9（CI 用 3.13） | 必需 |
| numpy | 2.5.4 | **必需** |
| pytest | 9.2.0 | 门禁必需 |
| h5py | 任意近期版 | 读取部分原始容器 |
| matplotlib | 3.11.2 | 仅绘图 |
| torch | 2.x | 仅 MLP 位置诊断与重训；搜索/判定路径已与 torch 解耦 |
| scipy | 任意近期版 | 可选：`tost` 优先用 t 分布，缺失时退回正态近似并自证 `dist` |

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install "numpy==2.5.4" "pytest==9.2.0" h5py "matplotlib==3.11.2"
# 需要重训或跑位置诊断时再装 torch；不需要 scipy 也能跑（会退化并标注）
```

---

## 3. 数据

### 3.1 主线唯一入口

```
<ROOT>/_data_staging/R55/slp_cache.npz
```
字节数 **30,194,068**；sha256 见 `_release/DATA_SPLITS.json: data_sha256`（前缀 `f1d97088…`）；
校验 `python tools/verify_release.py --data`。

### 3.2 缓存契约（与 `_evidence/r55_data.py` 一致）

| 键 | 形状 | 类型 | 含义 |
|---|---|---|---|
| `P` | (13770, 192, 84) | uint8 | 压力图原始计数 |
| `J` | (13770, 14, 2) | float16 | 14 关节 `(col, row)` |
| `V` | (13770, 14) | uint8 | 关节是否在视野内 |
| `sid` | (13770,) | int16 | 受试者 1–102（**折划分唯一依据**） |
| `cov` | (13770,) | uint8 | 覆盖条件 0/1/2 |
| `frm` | (13770,) | uint8 | 帧号 0–44 |
| `site` | (13770,) | uint8 | 采集站点（全 0，**无场景标签**） |

输入标度现算，**不要预先归一化**：

```python
x = np.log1p(P.astype(np.float32)) / np.log1p(64.0)
mu, sd = float(x.mean()), float(x.std())
```

`DIAG = 209.57`（栅格对角线像素数）。**不要**改归一化常数或 `DIAG`：全部已发布数字建立在这两个数上。

### 3.3 获取

SLP v2022 压力子集（102 人 × 45 帧 × 3 档 = 13,770 帧）**按官方渠道申请**，遵守非商业科研条款；
本项目不提供镜像。转换脚本 `_data_staging/tools/r32_slp_cache.py`（逐字节入库，sha256 `18cb0a5a…`），
跑法见 `_data_staging/tools/README.md`。

> 重建后 7 个数组与仓库现值**逐元素一致**，但 npz 的 sha256 可能不同
> （`np.savez_compressed` 输出依赖 NumPy/zlib 版本）。**判断是否同一份数据看数组，不要只看哈希。**

### 3.4 外部数据集（BedPress）

Zenodo `10.5281/zenodo.21714898`（CC BY 4.0）；放 `_data_staging/R55/bedpress_cfg.npz`。
325 配置 = 13 受试者 × 5 床垫 × 5 试次。缺失时 BedPress 相关断言自动 `skip`。

---

## 4. 权重

30 个权威权重，索引与 sha256 在 `_release/MODEL_INDEX.json`：

| 类别 | 模式 | 数量 | 用途 |
|---|---|---|---|
| 主线 | `JAPI3_m_f{F}s0.pt` | 5 | 主表（`FINAL67` / `KSTAR66`） |
| 评估侧 | `JAPI3_rep_m_f{F}.pt` | 5 | R70–R72 的**评估**读数 |
| 内层嵌套 | `JAPI3_sn_f{F}i{j}.pt` | 20 | 设计侧选点 |

参数规模 ≈**9.27×10⁵**（`MODEL_INDEX.json: params_main`）。`_evidence/r62_out/` 另有 93 个消融权重，
**不属于**冻结交付集。

---

## 5. 划分（必须逐字照抄）

```python
# 外层 5 折，受试者隔离
tr, te = r56_lib.Data.folds(k=5, seed=0)[F]      # 21/21/20/20/20

# 设计侧：外层训练折内再按主体切 25%
dtr, dva = design_split(seed=2026)               # 测试主体零交集（有断言）
```

换划分 = 换实验。`p_b/tests` 里有断言检查测试主体不会泄漏进设计侧。

---

## 6. 最小验证路径（约 2 分钟，零 GPU）

```bash
# (0) 交付面哈希 + 仓库面 + 未登记文件
python tools/verify_release.py
#   [1] ASSET_MANIFEST  N/N 通过
#   [2] REPO_MANIFEST   N/N 通过
#   [3] 受控 N / 清单 N / 未登记 0
#   [5] theory 27/27

# (1) 协议测试（CI 环境无 torch/数据 ⇒ 少量 skip，不是失败）
python -m pytest p_b/tests -q -rs

# (1b) 派生统计（纯读取冻结 JSON，不训练、不搜索）
python _evidence/r77c_derive.py --check
#   期望：13 名主体等权 / 两率两组 / 预算 / 粒度归因 全通过

# (2) SEALED 协议未改动
python -c "import hashlib;print(hashlib.sha256(open('p_b/protocol.py','rb').read()).hexdigest())"
# 期望 14678defeb9290586495c8b997f14a580ff235250de347860a9c046d99deb3c2

# (3) 图数据一致 + 24 面板可重建
python tools/build_figdata.py --check
python tools/plot_paper.py --out /tmp/fig && ls /tmp/fig | grep -c '\.png'   # 24
```

---

## 7. 完整复算（约 1.5 CPU·h，复用缓存，不重训主线）

```bash
# (1) 鲁棒约束搜索：字典序约束进入搜索 + 参考同集合重算（592 s）
python _evidence/r77c_iacs.py --folds 0,1,2,3,4 --budget 12 --max-calls 300 \
  --out _evidence/r62_out/R77C_IACS_V2.json

# (2) BedPress：尺度只由设计训练主体拟合 + 尺度对照（约 60 s）
python _evidence/r77c_bedpress.py --folds 5 --budget 12 --max-calls 6000 \
  --compare-scale --out _evidence/r62_out/R77C_BEDPRESS_V2.json

# (3) 统计：双族 Holm + 四象限判定 + 配对差方差（约 20 s，零训练）
python _evidence/r77c_stats.py --out _evidence/r62_out/R77C_STATS_V2.json

# (4) 位置通道诊断：三变体 × 5 折 × k=4/8（239 s，需 torch）
python _evidence/r77c_mlp_pos.py --folds 0,1,2,3,4 --ks 4,8 --epochs 150 \
  --out _evidence/r62_out/R77C_MLP_POS.json

# (5) 图与表：重建 FIGDATA.json + 24 面板 + T1–T9
python tools/build_figdata.py
python tools/plot_paper.py --out paper_figures
```

重训主线（**非必需**，只在你怀疑权重时做）：

```bash
python _evidence/r77_train.py --fold F --seed 0 --out _evidence/r62_out/JAPI3_m_f{F}s0.pt
```

---

## 8. 校验点（数字对不上时按序查）

| 检查 | 期望 | 若不符 |
|---|---|---|
| 约束是否真进了搜索 | `robust_ls` 与 `robust_ls_uncon` 的 `design_feasible` 必须不同（5/5 vs 0/5） | 约束未生效 |
| 参考是否同集合重算 | 设计侧 `R0_d_nominal` ∈ [14.34,15.37]；外层 `R0_o_nominal` ∈ [15.17,16.22] | 跨集合比较 |
| 调用预算 | **`used ≤ cap` 在本项目并不成立**：`nominal_opt` 200 → 2054–3181；`iacs` 300 → 259–450。只校验 `used_per_fold` 与 JSON 逐位一致，并核对 `cap_enforced` | 若文档声称"等计算预算"即为错；`r77c_derive.budget_audit` 给唯一口径 |
| 两种改善率 | `I_abs(robust_ls) ≈ 30.4506%`、`I_damage ≈ 44.7040%`（差 > 1%） | 分母未区分 / 口径被混用 |
| BedPress 主体等权 | `energy=3.191343`、`greedy=2.808697`、`jago=2.834561`（n=13） | 用了折等权（3.1777 / 2.8052 / 2.8257） |
| 配对差一致性 | `mean(greedy−base) == subj_equal[greedy]−subj_equal[base]` | 配对样本与均值样本不同源 |
| 粒度归因 | 6 个鲁棒方法的 5 折 `gran` 全为 `region_mean` | 联合粒度真产生过收益 ⇒ 归因段必须改写 |
| 等效与差异可否并存 | 必须存在 `equiv_single=True` 且 `diff_sig=True` 的格子（`L0−L1` 8/12） | 判定逻辑退回旧版 |
| 配对差方差 | `A1−I1` 的 `sd_seed` 必须为 `null` | 用了非配对口径 |
| BedPress 尺度 | `layout_identical=True`、`max|Δ|≈3e-9` | 标准化仍泄漏 |
| 位置通道 | 三变体效应全 `0.000`；`train_sd_min=0.0` | 坐标列有方差，机制不同 |

**CI 与本地的差异（不是失败）**：Actions 只装 numpy/pytest/h5py/matplotlib，不装 torch、无原始数据
⇒ torch 相关断言与数据相关断言按设计 `skip`（步骤名里已注明）。本地全量环境应全跑。

---

## 9. 口径陷阱（数字对不上先看这 11 条）

1. px vs 百分点 vs BedPress 原生单位——不可相减。
2. `25.49`（R72 交叉解码器口径）与 `20.20`（地板）不可相减。
3. 折间 SD ≠ 主体级 CI ≠ 配对差 SD。
4. `scalars` 才是成本；`samples`/`support_px` 不是预算。
5. 主体等权 ≠ 帧等权（后者会被帧多的受试者带偏）。
6. `H_opt` 与 `H_test` 是**两组扰动集合**（不是"设计侧 / 外层"），两者都在外层测试主体上评价。
   旧字段 `opt_*` / `test_*` 的前缀即此意；`test_worst_abs` 与"测试集"无关。
7. 参考布局（名义最优 vs 能量序）会让"可行"翻转。
8. 单种子变体（I1）的 `sd_seed` 是 `None`，不是 0。
9. **折等权 ≠ 主体等权**：BedPress 五折大小为 3/3/3/2/2，折等权会被大折主导。
10. **`I_abs` ≠ `I_damage`**：分母 `W_ref ≈ 50 px` 与 `D_ref ≈ 34 px` 不同，两个百分数不可互换。
11. **声明上限 ≠ 实际调用**：`nominal_opt` 的上限从未生效（计数包装器不自增），见 L24。

---

## 10. 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `MISSING` 文件 | 大小写不符（Windows 不敏感，Linux 敏感） | 按清单路径改名，别改清单 |
| `UNLISTED` 文件 | 新增文件未进清单 | `python tools/build_manifest.py` |
| 测试 `skip` 一片 | 缺 torch / 缺数据 | 正常；看 `-rs` 的跳过原因 |
| 图少几张 | 用了旧 `--data` | 默认走 `_release/FIGDATA.json`，别传 `FIGDATA72` |
| `FIGDATA.json` 不一致 | 证据变了但没重建 | `python tools/build_figdata.py` |
| 数字差 1e-6 量级 | 线程数 / 求和顺序 | 同 `--threads` 重跑 |

---

## 11. 许可与引用

代码 MIT（`LICENSE`）。SLP 与 BedPress 数据按各自原始许可；仓库不分发原始数据。
引用请注明仓库 URL 与所引结果对应的 `_evidence/r62_out/*.json`。

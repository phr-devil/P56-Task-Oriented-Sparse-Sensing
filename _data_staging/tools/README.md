# `_data_staging/tools/` — 数据重建脚本（**目录内无数据**）

> 本目录**唯一**的作用：让合作者能从原始 SLP v2022 重建 `_data_staging/R55/slp_cache.npz`。
> 这是 R73 交付缺口 **D1** 的修复（原记录："本仓库没有这一步的脚本"）。

---

## 1. 文件

| 文件 | 来源 | sha256 | 改动 |
|---|---|---|---|
| `r32_slp_cache.py` | `D:\workbuddy-work\55\analysis\r32_slp_cache.py`（项目 55，R32） | `18cb0a5ab0f0153ccff5ac9122bb394c8ba52d5a9b493e53ccebd090d32031bc` | **零改动**，逐字节复制 |

4,606 B。原脚本属于项目 55 的 R32 轮，项目 56 从未拥有过它——56 只读复制了它产出的 npz。
按"不凭猜测重写"的规则，这里**原样搬运**，不重构、不美化、不改路径常量。

---

## 2. 它做什么

对 `danaLab` / `simLab` 下每个受试者目录：

1. 读 `align_PTr_RGB.npy`（3×3 单应），把 `joints_gt_RGB.mat` 的 14 关节 RGB 像素映射到**压力栅格**坐标；
2. 可视野 `V = (第三通道 < 0.5) & 落在栅格内`（SLP 的第三通道语义是"被遮挡"）；
3. 按 `uncover / cover1 / cover2` 顺序读 `PMarray/<cov>/*`，各取前 45 帧；
4. 拼成 7 键 npz：`P / J / V / sid / cov / frm / site`。

产物契约与 `_evidence/r55_data.py::SLP` 完全一致（见 `../README.md` §3.1）。

---

## 3. 跑法

脚本按 `<父目录>/analysis/脚本` → `OUT=<父目录>/runs/r32/` 的约定定位输出，所以**不要在本目录直接跑**：

```bash
mkdir -p /tmp/slp_rebuild/analysis
cp _data_staging/tools/r32_slp_cache.py /tmp/slp_rebuild/analysis/
# 第 22 行 SLP = r"D:/Research-Datasets/SLP/v2022" 改成你的原始数据根
cd /tmp/slp_rebuild && python -u analysis/r32_slp_cache.py
# 产物：/tmp/slp_rebuild/runs/r32/slp_cache.npz（约 30.2 MB）
```

耗时：102 人 × 45 帧 × 3 档 ≈ 13,770 次 `np.load`，单核数分钟。

跑完把产物放到 `_data_staging/R55/slp_cache.npz`，再 `python tools/verify_release.py --data`。

---

## 4. 重建已验证（2026-12-04）

用本脚本从 `D:/Research-Datasets/SLP/v2022` 重新构建，与本仓库现值**逐数组比对**：

| 键 | 形状 | dtype | 结果 |
|---|---|---|---|
| `P` | (13770, 192, 84) | uint8 | **逐元素一致** |
| `J` | (13770, 14, 2) | float16 | **逐元素一致** |
| `V` | (13770, 14) | uint8 | **逐元素一致** |
| `sid` | (13770,) | int16 | **逐元素一致** |
| `cov` | (13770,) | uint8 | **逐元素一致** |
| `frm` | (13770,) | uint8 | **逐元素一致** |
| `site` | (13770,) | uint8 | **逐元素一致** |

**但 npz 的 sha256 不同**：重建 `21eb6963f50cb1f8…`，仓内记录 `f1d9708870eed1c3…`（字节数都是 30,194,068）。

原因是 **`np.savez_compressed` 的字节输出依赖 NumPy / zlib 版本**，不是数据差异。所以：

- 判断"是否同一份数据"请看**数组逐元素比对**，不要只看 npz 哈希；
- `_release/DATA_SPLITS.json` 里登记的 `f1d9708870ee…` 是**当年那次压缩**的哈希，用于确认"你手上这一个是主线的那个文件"；
- 若你重建出的 npz 哈希不同但数组一致，**可以正常复现全部数字**，不要为了凑哈希去换环境。

---

## 5. 边界

- 本目录**不放数据**，也不放数据处理后的中间件；
- 脚本会写 `runs/r32/`，不要把工作目录设成仓库内；
- 数据许可见 `../README.md` §1：SLP 仅非商业科研，本仓库不再分发。

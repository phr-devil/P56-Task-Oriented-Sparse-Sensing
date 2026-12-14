# G2 受限豁免方案（提案，**当前 NOT_EFFECTIVE**）｜H6A-GLOVE

- 日期：2026-11-23（R11）
- 状态：`DRAFT_NOT_EFFECTIVE` — **未经作者原文授权，本条不生效；执行方不得自行启用**
- 适用对象：**仅**本项目历史的 H3 / H4 / H6 三条回复的**来源核验**（G2）
- 不涉及：G1（数据）、G3（区域）、G4（协议冻结）、G5（DEV 授权），以及任何实验范围

---

## 一、为什么需要一个"受限豁免"，而不是继续等宿主认证

R10 已把证据强度分层，结论是硬的：

| 层级 | 依据 | 谁能伪造 | 本环境可达 |
|---|---|---|---|
| L0 | 自我声明 | 执行方 | ✅ 无价值 |
| L1 | 本地文件 + 自算哈希 | **执行方** | ✅ 本环境上限 |
| L2 | provider 签名 / 可解析公开链接 | 需 provider 私钥或平台侧存在 | ❌ |
| L3 | 宿主在工作区之外登记 | 需宿主权限 | ❌ |

由此产生一个僵局：**G2 在本环境内不可能被"认证"**，只能被"承认未认证"。
如果既不允许认证、也不允许承认，G2 就永久卡死，而卡死的代价并不会消失——它只是把
一个**已知的、有限的**不确定性（三条回复的出处）转化为一个**未知的**风险
（整条研究线永远停在准备阶段，或者有人在压力下偷偷把 `STATE.md` 改成已认证）。

受限豁免的意义是：把"未知"变成"已知未知"，并且**写进每一个产物**，让它无法在论文里被洗掉。

---

## 二、豁免的精确范围（三段式限域）

| 维度 | 允许 | 明确禁止 |
|---|---|---|
| 项目 | `H6A-GLOVE` | 任何其他项目（含 H6A-SLEEVE、跨床垫标定、DaRUS-4318） |
| 选项 | `H3`、`H4`、`H6` 各一条 | 少一条（把三条并成两条，即 R1 的原始误判） |
| 门禁 | 仅 `G2` | `G3`/`G4`/`G5`（尤其不得顺带放行 G5） |
| 时间 | 本次授权日 | 不追溯、不适用于未来新增的选项或数据版本 |

---

## 三、作者需要做的（只有一步）

回复一句原文，例如：

> 我豁免 H6A-GLOVE 项目 H3/H4/H6 三条历史回复的宿主来源核验，接受 UNAUTHENTICATED 标记。

执行方随后把这句话**逐字**写入 `DECISIONS.json` 的 `g2.waiver.quote`，并把
`STATE.md` 的 `AUTHOR_CHOICE_PROVENANCE` 改为 `AUTHOR_WAIVED_UNAUTHENTICATED`。

**执行方不会代写这句话，也不会在未收到这句话时预填任何字段。**
草案见 `_evidence/g2_waiver/G2_WAIVER_DRAFT.json`（含占位符，原样粘贴会被门禁拒绝）。

---

## 四、机器如何强制"不得伪称已认证"

`p_b/preflight.py::validate_g2_waiver()` 六条同时成立才放行，任一不满足即 `G2 未通过`：

| # | 规则 | 防的是什么 |
|---|---|---|
| 1 | `authentication` **字面等于** `UNAUTHENTICATED` | 把豁免写成 `HOST_AUTHENTICATED` —— 这是伪造认证 |
| 2 | 任何字段出现 `HOST_AUTHENTICATED`/`HOST_VERIFIED` 即整体拒绝 | 换个字段名规避（如 `g2.status`、`status_claim`） |
| 3 | `quote` 非占位符且 ≥ 12 字符 | 只有标记、没有作者原话 |
| 4 | `waived_at` 为 `YYYY-MM-DD` | 无日期的永久豁免 |
| 5 | `scope` 恰为 `H6A-GLOVE` + `H3/H4/H6` + `["G2"]` | 域外溢（顺带放行 G5、或并掉 H6） |
| 6 | `manifest_label = PROVENANCE_UNAUTHENTICATED_AUTHOR_WAIVER` | 产物不带标记，下游可被误读为已认证 |

第 1、2 条是**互斥断言**：`validate_g2()`（宿主路径）与 `validate_g2_waiver()`（豁免路径）
不可能同时成立，代码里也不存在任何把豁免映射成 `HOST_AUTHENTICATED` 的分支。

`run_pb` 每次运行的 `manifest.json` 与 `summary.json` 都会写入：

```json
"provenance": "PROVENANCE_UNAUTHENTICATED_AUTHOR_WAIVER",
"provenance_authenticated": false,
"provenance_note": "H3/H4/H6 来源未经宿主认证，仅经作者限域豁免；不得表述为已认证"
```

---

## 五、豁免**不**做的事（避免被过度解读）

1. **不改变任何科学结论的强度**。它只说"这三条选择的出处未经第三方核验"，不说它们是真的，
   也不说它们是假的。
2. **不关闭 G4**。协议仍需作者对 `f7e2b131…` 单独回签。
3. **不授予 G5**。真实数据拟合仍需独立、范围化的授权。
4. **不放宽数据与协议约束**。G1（md5）、G3（18 区）、预注册常量一律不变。
5. **不可撤回地"洗白"**。一旦启用，`PROVENANCE_UNAUTHENTICATED_AUTHOR_WAIVER` 会出现在
   每一份 run 产物中；即使日后补上宿主认证，也已运行的 run 仍带原标签（这是特性，不是缺陷）。

---

## 六、若启用，必须写进论文 Limitations 的原句

> 本项目 H3/H4/H6 三项研究方向的选定依据来自作者与外部助手的对话记录。该记录未经第三方宿主
> 认证，仅由作者以限域豁免方式确认（`PROVENANCE_UNAUTHENTICATED_AUTHOR_WAIVER`）。
> 因此本文不主张"选择过程可被独立复现"，仅主张"选择在数据分析之前完成且此后未被修改"。

---

## 七、当前状态

```
_evidence/g2/                     不存在            → 宿主认证路径未闭合
DECISIONS.g2.waiver               未写入            → 豁免路径未启用
STATE.md AUTHOR_CHOICE_PROVENANCE HOST_AUTHENTICATION_PENDING
preflight                          REFUSED (exit 2)  → G2/G4/G5 三项
```

**结论：G2 仍 `PENDING`。本方案是提案，不是授权。**

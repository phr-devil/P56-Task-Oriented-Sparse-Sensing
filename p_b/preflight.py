"""P-B 准入门禁（H6A-GLOVE）

设计意图：**未满足前提时，程序本身拒绝运行**，而不是依赖执行者记得。

门禁（TASKSPEC §11）：
  G1  数据完整性 —— dataset.mat md5 必须等于验收记录
  G2  作者选择来源 —— 两条**互斥**路径：
        (a) 宿主认证：`_evidence/g2/G2_PROVENANCE.json` 证据包（attested_by=HOST、
            H3/H4/H6 三条回复各一个互不相同的 message_id、每个 id 能在被哈希锁定的
            导出原文里逐字找到）；
        (b) 受限作者豁免：`g2.waiver` 必须 `authentication = UNAUTHENTICATED`、
            限域到本项目 H3/H4/H6 且仅 G2、附作者原文引用与日期，并把
            `PROVENANCE_UNAUTHENTICATED_AUTHOR_WAIVER` 写进每次运行的 manifest。
            **豁免路径禁止出现任何 HOST_AUTHENTICATED 自称**（那是伪造认证）。
  G3  区域定义 —— 并入数据验收，由 G1 覆盖（iColRegion 随 mat 一同校验留痕）
  G4  协议冻结 —— DECISIONS.json 的 frozen_protocol_sha256 必须存在且与现文件相符
  G5  本地 CPU DEV 授权 —— 必须存在**覆盖本次 version 与 arms**的具名授权，且带原文引用

任一不满足 -> 退出码 2，不产生任何输出文件。

结构：`evaluate()` 是**纯函数**（只接收字符串/字典，不读磁盘），因此门禁逻辑本身可以被
合成输入独立测试，而不需要制造真实授权或触碰数据。`check()` 只负责收集真实值再调用它。
用法：
    python p_b/preflight.py                # 真实门禁（当前必拒绝）
    python p_b/preflight.py --selftest     # 合成门禁矩阵自测（不读数据、不拟合）
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DECISIONS = Path(__file__).resolve().parent / "DECISIONS.json"
STATE = ROOT / "STATE.md"
MAT = ROOT / "_DATA_STAGING" / "D1_ZENODO_4607289" / "dataset.mat"
TASKSPEC = ROOT / "TASKSPEC_v1.md"
G2_DIR = ROOT / "_evidence" / "g2"
EXPECTED_MD5 = "b1c5d467036bbc71cb9f900ad2588b89"
G5_REQUIRED_TASK = "P-B"

AUTH_PENDING = "HOST_AUTHENTICATION_PENDING"
AUTH_WAIVED = "AUTHOR_WAIVED_UNAUTHENTICATED"

# ---- G2 受限豁免（R11）--------------------------------------------------------------
# 豁免只允许覆盖**本项目历史 H3/H4/H6 三条回复的来源**，且必须显式承认"未认证"。
# 三条硬约束，缺一不可：
#   1) authentication 必须**字面等于** UNAUTHENTICATED；任何含 HOST 的自称一律拒绝。
#      这不是措辞洁癖：一旦允许写 HOST_AUTHENTICATED，豁免就变成了伪造认证。
#   2) scope 必须恰好是本项目 + 三个选项 + 仅 G2；不得外溢到 G3/G4/G5。
#   3) 产物必须带 UNAUTHENTICATED 标签（manifest_label 写进每次运行的 manifest），
#      使结论在任何下游文件里都无法被误读成"宿主已认证"。
WAIVER_ACTIVE = "AUTHOR_GRANTED"
WAIVER_AUTH_MARK = "UNAUTHENTICATED"
WAIVER_PROJECT = "H6A-GLOVE"
WAIVER_CHOICES = ("H3", "H4", "H6")
WAIVER_GATES = ("G2",)
WAIVER_MANIFEST_LABEL = "PROVENANCE_UNAUTHENTICATED_AUTHOR_WAIVER"
WAIVER_MIN_QUOTE = 12

# G2 证据规格（R9 硬化）：H3/H4/H6 是三条**独立**回复，必须逐条可核。
G2_REQUIRED_CHOICES = ("H3", "H4", "H6")
G2_PLACEHOLDERS = {"", "tbd", "todo", "pending", "n/a", "na", "none", "null",
                   "unknown", "xxx", "placeholder", "self", "asserted", "fake"}
G2_ID_MIN_LEN = 8


def _placeholder(s: str) -> bool:
    """占位符判定。`<...>` 与 `todo*` 一律视为未填，避免"看起来像有值"。"""
    t = str(s).strip().lower()
    return t in G2_PLACEHOLDERS or t.startswith("<") or t.startswith("todo")


def md5_of(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


# ---------------------------------------------------------------- 纯函数门禁
def validate_g2(bundle: dict | None) -> list[str]:
    """校验 G2 证据包。返回阻塞原因；空列表 = 通过。

    `bundle` 由 `load_g2_bundle()` 组装：
        {"evidence": <G2_PROVENANCE.json 内容>,
         "export_text": <导出原文全文>,
         "export_sha256": <导出文件真实 sha256>}

    为什么不能只看 STATE.md 一行：字符串是可以手改的。G5 已经踩过这个坑
    （R7 之前门禁根本没有 G5 检查），G2 用的是同一种"自我声明"形状，
    若不改成"必须有产出物且产出物内容能支撑声明"，G2 就等于没有门。
    本函数要求四件事同时成立：
      1) 声明方是 HOST（AUTHOR/自述不算 provenance）；
      2) 三条回复逐条给出 message_id 与 thread_url，且 H3/H4/H6 各一条；
      3) 三个 id **互不相同**——这是"三条独立回复"唯一可机检的形式；
      4) 每个 id 必须能在导出原文里**逐字找到**，且导出文件的哈希与登记值一致。
    第 4 条是防止"填了格式合法的假 id"的关键：id 必须来自那份被哈希锁定的原文。
    """
    if not bundle:
        return ["G2 未通过：缺 G2 证据包（STATE.md 的自我声明不构成 provenance；"
                "需 _evidence/g2/G2_PROVENANCE.json + 导出原文）"]

    ev = bundle.get("evidence") or {}
    reasons: list[str] = []

    if str(ev.get("attested_by", "")).strip().upper() != "HOST":
        reasons.append(f"G2 未通过：attested_by={ev.get('attested_by')!r}，只接受 HOST"
                       "（AUTHOR 自述 / 执行方自设一律拒绝）")

    if _placeholder(ev.get("source_system", "")):
        reasons.append(f"G2 未通过：source_system={ev.get('source_system')!r} 缺失或为占位符")

    rec = str(ev.get("export_sha256", "")).strip().lower()
    act = str(bundle.get("export_sha256") or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", rec):
        reasons.append(f"G2 未通过：export_sha256 非法（{rec[:16]!r}…）")
    elif rec != act:
        reasons.append(f"G2 未通过：导出文件哈希不符（登记 {rec[:16]}… ≠ 实际 {act[:16]}…）")

    text = bundle.get("export_text")
    if not isinstance(text, str) or not text.strip():
        reasons.append("G2 未通过：缺导出原文（id 无法回溯到任何被哈希锁定的产物）")

    replies = ev.get("replies")
    if not isinstance(replies, list) or len(replies) != len(G2_REQUIRED_CHOICES):
        reasons.append(f"G2 未通过：replies 必须恰好 {len(G2_REQUIRED_CHOICES)} 条"
                       f"（H3/H4/H6），实得 {len(replies) if isinstance(replies, list) else 'N/A'}")
        replies = []

    seen_choices: list[str] = []
    seen_ids: list[str] = []
    for r in replies:
        if not isinstance(r, dict):
            reasons.append("G2 未通过：replies 中存在非对象条目")
            continue
        choice = str(r.get("choice", "")).strip().upper()
        seen_choices.append(choice)
        mid = str(r.get("message_id", "")).strip()
        if _placeholder(mid) or len(mid) < G2_ID_MIN_LEN or re.search(r"\s", mid):
            reasons.append(f"G2 未通过：{choice} 的 message_id 非法（{mid[:24]!r}）")
        else:
            seen_ids.append(mid)
            if isinstance(text, str) and text.strip() and mid not in text:
                reasons.append(f"G2 未通过：{choice} 的 message_id 未出现在导出原文中"
                               "（id 必须是导出产物里的真实串）")
        url = str(r.get("thread_url", "")).strip()
        if not url.lower().startswith(("http://", "https://")):
            reasons.append(f"G2 未通过：{choice} 的 thread_url 非法（{url[:24]!r}）")
        if _placeholder(r.get("captured_at", "")):
            reasons.append(f"G2 未通过：{choice} 缺 captured_at")

    if replies and sorted(seen_choices) != sorted(G2_REQUIRED_CHOICES):
        reasons.append(f"G2 未通过：choices={seen_choices}，必须恰为 "
                       f"{list(G2_REQUIRED_CHOICES)} 各一条")
    if len(seen_ids) == len(G2_REQUIRED_CHOICES) and len(set(seen_ids)) != len(seen_ids):
        reasons.append("G2 未通过：三条回复的 message_id 存在重复"
                       "（重复即意味着不是三条独立回复）")
    return reasons


def validate_g2_waiver(decisions: dict) -> list[str]:
    """校验**受限作者豁免**。返回阻塞原因；空列表 = 豁免成立。

    与 `validate_g2()` 的关系：两者是 G2 的**互斥**闭合方式，不可叠加。
      - `validate_g2()`   走"宿主认证"路径，要求 L2/L3 凭据；
      - `validate_g2_waiver()` 走"作者承认未认证"路径，要求**把未认证写进产物**。

    豁免**不提升**证据等级：它把"未知来源"变成"已知未知"，并以具名、限域、
    可审计的方式承担风险。因此禁止任何形式的 `HOST_AUTHENTICATED` 自称——那是伪造。
    """
    g2 = decisions.get("g2") or {}
    w = g2.get("waiver")

    # 先堵最危险的一种写法：豁免块里自称已认证（或顶层的 g2.status 这么写）。
    claims = [str(g2.get("status", "")), str(g2.get("authentication", ""))]
    if isinstance(w, dict):
        claims.append(str(w.get("authentication", "")))
        claims.append(str(w.get("status_claim", "")))
    if any("HOST_AUTHENTICATED" in c.upper() or "HOST_VERIFIED" in c.upper() for c in claims):
        return ["G2 未通过：豁免路径不得声称 HOST_AUTHENTICATED"
                "（豁免的含义就是承认未认证；如此声明等同伪造认证）"]

    if not isinstance(w, dict):
        return ["G2 未通过：选择 AUTHOR_WAIVED 但 DECISIONS.json 缺 g2.waiver 块"]

    reasons: list[str] = []

    if str(w.get("status", "")).strip().upper() != WAIVER_ACTIVE:
        reasons.append(f"G2 未通过：g2.waiver.status={w.get('status')!r}，"
                       f"须为 {WAIVER_ACTIVE}")

    auth = str(w.get("authentication", "")).strip().upper()
    if auth != WAIVER_AUTH_MARK:
        reasons.append(f"G2 未通过：g2.waiver.authentication={w.get('authentication')!r}，"
                       f"须字面等于 {WAIVER_AUTH_MARK}")

    quote = str(w.get("quote", "")).strip()
    if _placeholder(quote):
        reasons.append("G2 未通过：缺 quote（必须是作者授权豁免的原文引用，不接受执行方转述）")
    elif len(quote) < WAIVER_MIN_QUOTE:
        reasons.append(f"G2 未通过：quote 过短（{len(quote)} 字符 < {WAIVER_MIN_QUOTE}），"
                       "无法作为原文引用")

    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(w.get("waived_at", "")).strip()):
        reasons.append(f"G2 未通过：waived_at={w.get('waived_at')!r} 非法（须 YYYY-MM-DD）")

    scope = w.get("scope") or {}
    if str(scope.get("project", "")).strip() != WAIVER_PROJECT:
        reasons.append(f"G2 未通过：豁免域 project={scope.get('project')!r}，"
                       f"只允许 {WAIVER_PROJECT}")
    ch = [str(c).strip().upper() for c in (scope.get("choices") or [])]
    if sorted(ch) != sorted(WAIVER_CHOICES):
        reasons.append(f"G2 未通过：豁免域 choices={ch}，必须恰为 {list(WAIVER_CHOICES)}")
    gates = [str(g).strip().upper() for g in (scope.get("gates") or [])]
    if sorted(gates) != sorted(WAIVER_GATES):
        reasons.append(f"G2 未通过：豁免域 gates={gates}，只允许 {list(WAIVER_GATES)}"
                       "（不得顺带豁免 G3/G4/G5）")

    if str(w.get("manifest_label", "")).strip() != WAIVER_MANIFEST_LABEL:
        reasons.append(f"G2 未通过：manifest_label={w.get('manifest_label')!r}，"
                       f"须为 {WAIVER_MANIFEST_LABEL}（未认证标记必须随每次运行落盘）")
    return reasons


def provenance_label(decisions: dict) -> dict:
    """运行产物应携带的来源标签。**豁免生效时不得返回任何 HOST_* 字样**。

    三种状态，不含第四种：
      - 豁免生效 → `PROVENANCE_UNAUTHENTICATED_AUTHOR_WAIVER`（authenticated=False）
      - 宿主认证 → `HOST_AUTHENTICATED`（authenticated=True）
      - 两者都没有 → `UNRESOLVED`（此时门禁必先拒绝，正常不会走到落盘）
    刻意不把"未闭合"默认成 `HOST_AUTHENTICATED`：默认值偏袒任何一方都是谎。
    """
    g2 = decisions.get("g2") or {}
    w = g2.get("waiver") or {}
    if isinstance(w, dict) and str(w.get("status", "")).strip().upper() == WAIVER_ACTIVE:
        return {"label": WAIVER_MANIFEST_LABEL,
                "authenticated": False,
                "note": "H3/H4/H6 来源未经宿主认证，仅经作者限域豁免；不得表述为已认证"}
    if str(g2.get("status", "")).strip().upper() in ("HOST_AUTHENTICATED", "CLOSED"):
        return {"label": "HOST_AUTHENTICATED",
                "authenticated": True,
                "note": "由 _evidence/g2 证据包闭合"}
    return {"label": "UNRESOLVED",
            "authenticated": False,
            "note": "G2 未闭合；门禁应先拒绝，不应产生任何产物"}


def evaluate(state_text: str,
             decisions: dict,
             protocol_sha: str | None,
             data_md5: str | None,
             version: str = "S0",
             arms: tuple[str, ...] = ("region1", "freq", "freq_matched"),
             g2_bundle: dict | None = None) -> list[str]:
    """返回阻塞项列表；空列表 = 全部通过。**只做判断，不读磁盘、不写文件。**"""
    fails: list[str] = []

    # ---- G2 作者选择来源 ----
    auth_line = next((l for l in state_text.splitlines()
                      if "AUTHOR_CHOICE_PROVENANCE" in l), "")
    if not auth_line:
        fails.append("G2：STATE.md 中无可机读的 AUTHOR_CHOICE_PROVENANCE 行")
    elif AUTH_WAIVED in auth_line:
        # 受限作者豁免：不是"放行"，而是"以 UNAUTHENTICATED 名义继续"，且限域到 H3/H4/H6。
        fails.extend(validate_g2_waiver(decisions))
    elif AUTH_PENDING in auth_line:
        fails.append("G2 未通过：AUTHOR_CHOICE_PROVENANCE 仍为 "
                     f"{AUTH_PENDING}（需宿主侧证据包，或作者明示豁免 {AUTH_WAIVED}）")
    else:
        # 声称已认证 → 必须拿出可机读证据包，否则等同自设布尔位
        fails.extend(validate_g2(g2_bundle))

    # ---- 作者裁决 O1/O2/O3 ----
    for key in ("o1", "o2", "o3"):
        if str(decisions.get(key, "PENDING")).upper() == "PENDING":
            fails.append(f"O{key[-1]} 未裁决：仍为 PENDING")

    # ---- G4 协议冻结 ----
    freeze = decisions.get("frozen_protocol_sha256")
    if not freeze:
        fails.append("G4 未通过：DECISIONS.json 缺 frozen_protocol_sha256（协议未冻结）")
    elif protocol_sha is None:
        fails.append("G4 未通过：TASKSPEC_v1.md 缺失，无法核对冻结哈希")
    elif protocol_sha != freeze:
        fails.append(f"G4 未通过：协议哈希不匹配（现 {protocol_sha[:16]}… ≠ 记录 {freeze[:16]}…）")

    # ---- G5 本地 CPU DEV 授权（本轮新增；此前完全缺失） ----
    g5 = decisions.get("g5") or {}
    status = str(g5.get("status", "")).upper()
    if status != "GRANTED":
        fails.append(f"G5 未通过：本地 CPU DEV 未授权（status={status or 'MISSING'}；"
                     "需作者明确放行真实数据拟合）")
    else:
        scope = g5.get("scope") or {}
        tasks = [str(t) for t in (scope.get("tasks") or [])]
        versions = [str(v) for v in (scope.get("versions") or [])]
        arm_list = [str(a) for a in (scope.get("arms") or [])]
        if G5_REQUIRED_TASK not in tasks:
            fails.append(f"G5 未通过：授权范围未包含 {G5_REQUIRED_TASK}（tasks={tasks}）")
        if version not in versions:
            fails.append(f"G5 未通过：授权版本不含 {version}（versions={versions}）")
        missing = [a for a in arms if a not in arm_list]
        if missing:
            fails.append(f"G5 未通过：授权臂不含 {missing}（arms={arm_list}）")
        if not str(g5.get("raw_quote", "")).strip():
            fails.append("G5 未通过：缺 raw_quote（授权原文引用），不接受自设布尔位")
        if not str(g5.get("granted_at", "")).strip():
            fails.append("G5 未通过：缺 granted_at")

    # ---- G1 数据完整性 ----
    if data_md5 is None:
        fails.append("G1 未通过：dataset.mat 缺失")
    elif data_md5 != EXPECTED_MD5:
        fails.append(f"G1 未通过：dataset.mat md5 不匹配（{data_md5} ≠ {EXPECTED_MD5}）")

    return fails


# ---------------------------------------------------------------- 真实门禁
def load_g2_bundle() -> dict | None:
    """从磁盘组装 G2 证据包。任何一步缺失/越界/读失败都返回 None（等价于无证据）。"""
    ev_path = G2_DIR / "G2_PROVENANCE.json"
    if not ev_path.exists():
        return None
    try:
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    art = str(ev.get("export_artifact", "")).strip()
    if not art:
        return {"evidence": ev, "export_text": None, "export_sha256": None}
    target = (G2_DIR / art).resolve()
    try:
        target.relative_to(G2_DIR.resolve())      # 禁止 ../ 逃逸
    except ValueError:
        return {"evidence": ev, "export_text": None, "export_sha256": None}
    if not target.exists():
        return {"evidence": ev, "export_text": None, "export_sha256": None}
    return {"evidence": ev,
            "export_text": target.read_text(encoding="utf-8", errors="replace"),
            "export_sha256": hashlib.sha256(target.read_bytes()).hexdigest()}


def check(version: str = "S0",
          arms: tuple[str, ...] = ("region1", "freq", "freq_matched")) -> list[str]:
    state_text = STATE.read_text(encoding="utf-8") if STATE.exists() else ""
    decisions = (json.loads(DECISIONS.read_text(encoding="utf-8"))
                 if DECISIONS.exists() else {})
    protocol_sha = (hashlib.sha256(TASKSPEC.read_bytes()).hexdigest()
                    if TASKSPEC.exists() else None)
    data_md5 = md5_of(MAT) if MAT.exists() else None
    return evaluate(state_text, decisions, protocol_sha, data_md5, version, arms,
                    g2_bundle=load_g2_bundle())


def provenance_of_disk() -> dict:
    """本次运行的来源标签（不判断是否放行，只用于落盘标记）。"""
    try:
        decisions = (json.loads(DECISIONS.read_text(encoding="utf-8"))
                     if DECISIONS.exists() else {})
    except Exception:
        decisions = {}
    return provenance_label(decisions)


# ---------------------------------------------------------------- 合成自测
def selftest(verbose: bool = True) -> int:
    """合成门禁矩阵：不读数据、不读真实 DECISIONS、不拟合、不触碰任何实验产物。

    两条必须同时存在的用例：
      - "G2+G4 满足、仅缺 G5"：证明 G5 独立承重，不随别的门满足而自动通过；
      - "G2 只有自我声明、无证据包"：证明 G2 已不再是可手改的字符串（R9 硬化）。
    若缺后者，把 STATE.md 改成 HOST_AUTHENTICATED 就能过 G2。
    """
    STATE_OK = "AUTHOR_CHOICE_PROVENANCE: HOST_AUTHENTICATED (synthetic)"
    STATE_PEND = f"AUTHOR_CHOICE_PROVENANCE: {AUTH_PENDING}"
    STATE_WAIVED = f"AUTHOR_CHOICE_PROVENANCE: {AUTH_WAIVED} (synthetic)"
    SHA = "a" * 64
    MD5 = EXPECTED_MD5

    def dec(**over):
        d = {"o1": "A", "o2": "ADOPTED", "o3": "EVIDENCE_REQUESTED",
             "frozen_protocol_sha256": SHA}
        d.update(over)
        return d

    G5_OK = {"status": "GRANTED",
             "scope": {"tasks": ["P-B"], "versions": ["S0"],
                       "arms": ["region1", "freq", "freq_matched"]},
             "granted_at": "2026-11-23",
             "raw_quote": "synthetic quote"}

    WAIVER_OK = {"status": WAIVER_ACTIVE,
                 "authentication": WAIVER_AUTH_MARK,
                 "quote": "synthetic author waiver: H3/H4/H6 来源核验予以豁免，接受未认证标记",
                 "waived_at": "2026-11-23",
                 "scope": {"project": WAIVER_PROJECT,
                           "choices": list(WAIVER_CHOICES),
                           "gates": list(WAIVER_GATES)},
                 "manifest_label": WAIVER_MANIFEST_LABEL}

    # 合成 G2 证据包：三条独立回复 + 一份被哈希锁定的导出原文。
    EXPORT_SHA = "c" * 64
    EXPORT_TEXT = ("synthetic-host-export\n"
                   "message 7f3a91c2-h3\n"
                   "message 4b18ee07-h4\n"
                   "message 9d2c55a1-h6\n")

    def g2_ok(**over):
        b = {"evidence": {"attested_by": "HOST", "source_system": "chatgpt",
                          "export_artifact": "G2_EXPORT.txt",
                          "export_sha256": EXPORT_SHA,
                          "replies": [
                              {"choice": "H3", "message_id": "7f3a91c2-h3",
                               "thread_url": "https://chat.example/t/h3",
                               "captured_at": "2026-11-23"},
                              {"choice": "H4", "message_id": "4b18ee07-h4",
                               "thread_url": "https://chat.example/t/h4",
                               "captured_at": "2026-11-23"},
                              {"choice": "H6", "message_id": "9d2c55a1-h6",
                               "thread_url": "https://chat.example/t/h6",
                               "captured_at": "2026-11-23"}]},
             "export_text": EXPORT_TEXT,
             "export_sha256": EXPORT_SHA}
        for k, v in over.items():
            if k in ("export_text", "export_sha256"):
                b[k] = v
            else:
                b["evidence"][k] = v
        return b

    def g2_bad_replies():
        b = g2_ok()
        b["evidence"]["replies"] = b["evidence"]["replies"][:2]
        return b

    def g2_dup_ids():
        b = g2_ok()
        for r in b["evidence"]["replies"]:
            r["message_id"] = "7f3a91c2-h3"
        return b

    cases = [
        # name, kwargs, 期望是否拒绝, 期望命中的门
        ("全部门禁满足（阳性对照）",
         dict(state_text=STATE_OK, decisions=dec(g5=G5_OK), g2_bundle=g2_ok(),
              protocol_sha=SHA, data_md5=MD5), False, None),

        ("G2 仍待认证",
         dict(state_text=STATE_PEND, decisions=dec(g5=G5_OK), g2_bundle=g2_ok(),
              protocol_sha=SHA, data_md5=MD5), True, "G2"),

        ("G2 只有自我声明、无证据包  ← 本轮硬化点",
         dict(state_text=STATE_OK, decisions=dec(g5=G5_OK), g2_bundle=None,
              protocol_sha=SHA, data_md5=MD5), True, "G2"),

        ("G2 三条回复 id 重复（不是三条独立回复）",
         dict(state_text=STATE_OK, decisions=dec(g5=G5_OK), g2_bundle=g2_dup_ids(),
              protocol_sha=SHA, data_md5=MD5), True, "G2"),

        ("G2 id 在导出原文中查不到",
         dict(state_text=STATE_OK, decisions=dec(g5=G5_OK),
              g2_bundle=g2_ok(replies=[
                  {"choice": "H3", "message_id": "deadbeef-h3",
                   "thread_url": "https://chat.example/t/h3", "captured_at": "2026-11-23"},
                  {"choice": "H4", "message_id": "4b18ee07-h4",
                   "thread_url": "https://chat.example/t/h4", "captured_at": "2026-11-23"},
                  {"choice": "H6", "message_id": "9d2c55a1-h6",
                   "thread_url": "https://chat.example/t/h6", "captured_at": "2026-11-23"}]),
              protocol_sha=SHA, data_md5=MD5), True, "G2"),

        ("G2 attested_by 为 AUTHOR（自述不算 provenance）",
         dict(state_text=STATE_OK, decisions=dec(g5=G5_OK),
              g2_bundle=g2_ok(attested_by="AUTHOR"),
              protocol_sha=SHA, data_md5=MD5), True, "G2"),

        ("G2 导出文件哈希与登记不符",
         dict(state_text=STATE_OK, decisions=dec(g5=G5_OK),
              g2_bundle=g2_ok(export_sha256="d" * 64),
              protocol_sha=SHA, data_md5=MD5), True, "G2"),

        ("G2 回复条数不足",
         dict(state_text=STATE_OK, decisions=dec(g5=G5_OK), g2_bundle=g2_bad_replies(),
              protocol_sha=SHA, data_md5=MD5), True, "G2"),

        ("G2+G4 满足，仅缺 G5  ← 核心用例",
         dict(state_text=STATE_OK, decisions=dec(), g2_bundle=g2_ok(),
              protocol_sha=SHA, data_md5=MD5), True, "G5"),

        ("G5 状态为 REVOKED",
         dict(state_text=STATE_OK, decisions=dec(g5={**G5_OK, "status": "REVOKED"}),
              g2_bundle=g2_ok(), protocol_sha=SHA, data_md5=MD5), True, "G5"),

        ("G5 已授予但版本范围不含本次",
         dict(state_text=STATE_OK,
              decisions=dec(g5={**G5_OK, "scope": {**G5_OK["scope"], "versions": ["S1"]}}),
              g2_bundle=g2_ok(), protocol_sha=SHA, data_md5=MD5), True, "G5"),

        ("G5 已授予但臂不含 freq_matched",
         dict(state_text=STATE_OK,
              decisions=dec(g5={**G5_OK, "scope": {**G5_OK["scope"],
                                                   "arms": ["region1", "freq"]}}),
              g2_bundle=g2_ok(), protocol_sha=SHA, data_md5=MD5), True, "G5"),

        ("G5 无原文引用（只给布尔位）",
         dict(state_text=STATE_OK,
              decisions=dec(g5={**G5_OK, "raw_quote": "   "}),
              g2_bundle=g2_ok(), protocol_sha=SHA, data_md5=MD5), True, "G5"),

        ("G4 哈希与现文件不符",
         dict(state_text=STATE_OK, decisions=dec(frozen_protocol_sha256="b" * 64, g5=G5_OK),
              g2_bundle=g2_ok(), protocol_sha=SHA, data_md5=MD5), True, "G4"),

        ("G4 未冻结",
         dict(state_text=STATE_OK,
              decisions={k: v for k, v in dec(g5=G5_OK).items()
                         if k != "frozen_protocol_sha256"},
              g2_bundle=g2_ok(), protocol_sha=SHA, data_md5=MD5), True, "G4"),

        ("O1 未裁决",
         dict(state_text=STATE_OK, decisions=dec(o1="PENDING", g5=G5_OK),
              g2_bundle=g2_ok(), protocol_sha=SHA, data_md5=MD5), True, "O1"),

        # ---- R11：受限豁免的五条（1 正 4 负）----
        ("受限豁免成立：UNAUTHENTICATED + 限域 H3/H4/H6 + 仅 G2",
         dict(state_text=STATE_WAIVED,
              decisions=dec(g5=G5_OK, g2={"waiver": WAIVER_OK}),
              g2_bundle=None, protocol_sha=SHA, data_md5=MD5), False, None),

        ("豁免块自称 HOST_AUTHENTICATED  ← 等同伪造认证",
         dict(state_text=STATE_WAIVED,
              decisions=dec(g5=G5_OK, g2={"waiver": {**WAIVER_OK,
                                                   "authentication": "HOST_AUTHENTICATED"}}),
              g2_bundle=None, protocol_sha=SHA, data_md5=MD5), True, "G2"),

        ("豁免缺 quote（只有标记）",
         dict(state_text=STATE_WAIVED,
              decisions=dec(g5=G5_OK, g2={"waiver": {**WAIVER_OK, "quote": "  "}}),
              g2_bundle=None, protocol_sha=SHA, data_md5=MD5), True, "G2"),

        ("豁免域外溢到 G5（顺带豁免其他门）",
         dict(state_text=STATE_WAIVED,
              decisions=dec(g5=G5_OK,
                            g2={"waiver": {**WAIVER_OK,
                                          "scope": {**WAIVER_OK["scope"],
                                                    "gates": ["G2", "G5"]}}}),
              g2_bundle=None, protocol_sha=SHA, data_md5=MD5), True, "G2"),

        ("豁免 choices 缺 H6（把三条并成两条）",
         dict(state_text=STATE_WAIVED,
              decisions=dec(g5=G5_OK,
                            g2={"waiver": {**WAIVER_OK,
                                          "scope": {**WAIVER_OK["scope"],
                                                    "choices": ["H3", "H4"]}}}),
              g2_bundle=None, protocol_sha=SHA, data_md5=MD5), True, "G2"),

        ("数据 md5 不符",
         dict(state_text=STATE_OK, decisions=dec(g5=G5_OK), g2_bundle=g2_ok(),
              protocol_sha=SHA, data_md5=MD5), True, "G1"),
    ]
    # 仅最后一个用例改数据哈希，避免上面每个 dict 重复抄写
    cases[-1][1]["data_md5"] = "0" * 32

    ok = True
    rows = []
    for name, kw, expect_refuse, gate in cases:
        fails = evaluate(**kw)
        refused = bool(fails)
        if expect_refuse:
            # 必须拒绝，且必须由**指定的那一道门**拒绝（避免被别的门顺手拦住而误判通过）
            good = refused and (gate is None or any(gate in f for f in fails))
        else:
            # 阳性对照：必须放行。缺了这条，一个"永远拒绝"的坏门禁也能通过全部测试。
            good = not refused
        ok = ok and good
        rows.append((good, name, "REFUSED" if refused else "PASSED",
                     "; ".join(fails) if fails else "-"))

    if verbose:
        print("GATE SELFTEST（合成输入，未读数据、未拟合）")
        print(f"{'结果':<6} {'场景':<34} {'门禁':<8} {'命中'}")
        for good, name, verdict, detail in rows:
            print(f"{'OK' if good else 'FAIL':<6} {name:<34} {verdict:<8} {detail}")
        print(f"\n{sum(1 for r in rows if r[0])}/{len(rows)} 通过")
    return 0 if ok else 1


def main() -> int:
    if "--selftest" in sys.argv:
        return selftest()

    fails = check()
    if fails:
        print("PREFLIGHT: REFUSED")
        for f in fails:
            print("  -", f)
        print("\n未产生任何输出。P-B 未执行。")
        return 2
    print("PREFLIGHT: PASSED — 可执行 P-B")
    return 0


if __name__ == "__main__":
    sys.exit(main())

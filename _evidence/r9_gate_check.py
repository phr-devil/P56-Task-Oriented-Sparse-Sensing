"""R9 G2 门禁接线核查（静态，不读数据、不拟合）

存在的理由：`validate_g2()` 写对了但没接进 `evaluate()`，门仍然不存在。
本脚本检查"这个门真的在承重位置上"，而不是"文件里有个函数"。
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))

import preflight as PF  # noqa: E402

PRE = (ROOT / "p_b" / "preflight.py").read_text(encoding="utf-8")
STATE = (ROOT / "STATE.md").read_text(encoding="utf-8")
GATES = (ROOT / "p_b" / "tests" / "test_gates.py").read_text(encoding="utf-8")
DEC = json.loads((ROOT / "p_b" / "DECISIONS.json").read_text(encoding="utf-8"))

results: list[dict] = []


def check(name: str, ok: bool, detail: str) -> None:
    results.append({"check": name, "ok": bool(ok), "detail": detail})


# 1. 函数存在且签名带 g2_bundle（默认 None，保持旧调用兼容）
import inspect  # noqa: E402

sig = inspect.signature(PF.evaluate)
check("evaluate() 接受 g2_bundle 且默认 None",
      "g2_bundle" in sig.parameters
      and sig.parameters["g2_bundle"].default is None,
      str(sig.parameters.get("g2_bundle")))

# 2. evaluate 真的调用了校验器（不是定义了不用）
check("evaluate() 实际调用 validate_g2()",
      "validate_g2(g2_bundle)" in PRE,
      "承重位置：G2 分支的 else 分支")

# 3. 真实门禁把磁盘证据装进 bundle
check("check() 调用 load_g2_bundle()",
      "g2_bundle=load_g2_bundle()" in PRE, "磁盘 -> 纯函数的桥")

# 4. 证据包缺位时必须返回 None（而不是空 dict 被当成"有证据"）
check("load_g2_bundle() 无文件时返回 None",
      'if not ev_path.exists():' in PRE and "return None" in PRE,
      "_evidence/g2/G2_PROVENANCE.json 不存在 -> None")

# 5. 禁止路径逃逸（../ 读出证据目录之外的文件）
check("load_g2_bundle() 有路径逃逸防护",
      "relative_to(G2_DIR.resolve())" in PRE, "禁止 export_artifact=../../x")

# 6. 关键单测必须在场：否则门可能被静默改回字符串判断
for t in ("test_declaration_alone_does_not_pass",
          "test_duplicate_ids_rejected",
          "test_id_absent_from_export_rejected"):
    check(f"单测在场：{t}", f"def {t}(" in GATES, "test_gates.py")

# 7. 登记状态必须与磁盘一致（R12 改为不变量：三条路径各自自洽，而非固定为"未闭合"）
g2 = DEC.get("g2") or {}
g2dir = ROOT / "_evidence" / "g2"
has_files = g2dir.exists() and any(p.is_file() for p in g2dir.iterdir())
_closed = g2.get("closed")
check("G2 闭合状态与证据目录双向一致",
      (has_files and _closed is not False) or (not has_files and _closed is not True),
      f"有证据文件={has_files}, closed={_closed!r}")
check("G2 若走豁免路径则豁免校验必须通过",
      _closed != "WAIVED_NOT_AUTHENTICATED" or not PF.validate_g2_waiver(DEC),
      f"closed={_closed!r}")

# 8. STATE 的来源行必须落在三种合法状态之一，且与 DECISIONS 自洽
line = next((l for l in STATE.splitlines() if "AUTHOR_CHOICE_PROVENANCE" in l), "")
_pending = PF.AUTH_PENDING in line
_waived = PF.AUTH_WAIVED in line
_ok_state = _pending or _waived or ("HOST_AUTHENTICATED" in line)
check("STATE 来源行处于合法状态", _ok_state, (line or "<缺行>")[:80])
check("STATE 与 DECISIONS 的 G2 状态自洽",
      (_waived and _closed == "WAIVED_NOT_AUTHENTICATED")
      or (_pending and _closed is False)
      or (not _waived and not _pending and bool(has_files)),
      f"waived={_waived}, pending={_pending}, closed={_closed!r}, 有文件={has_files}")

n_ok = sum(1 for r in results if r["ok"])
payload = {
    "checked_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
    "n_checks": len(results),
    "n_ok": n_ok,
    "all_ok": n_ok == len(results),
    "preflight_sha256": hashlib.sha256((ROOT / "p_b" / "preflight.py").read_bytes()).hexdigest(),
    "checks": results,
}
out = ROOT / "_evidence" / "R9_GATE_CHECK_2026-11-23.json"
out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"{'OK' if payload['all_ok'] else 'FAIL':<5} {'检查':<44} 详情")
for r in results:
    print(f"{'OK' if r['ok'] else 'FAIL':<5} {r['check']:<44} {r['detail']}")
print(f"\n{n_ok}/{len(results)} 通过 -> {out.name}")
sys.exit(0 if payload["all_ok"] else 1)

"""R12 授权生效核查（静态，不拟合、不读数据矩阵）。

逐条验证作者三项决定**确实落到了承重位置**，而不只是写了一行字符串：
  A. G2 豁免已生效且仍为 UNAUTHENTICATED（不得被读成"已认证"）
  B. G4 冻结哈希 = 磁盘哈希 = 作者签署目标（精确版本）
  C. G5 范围恰好是被授权的 S0/三臂，未夹带 S1–S3
  D. 门禁在真实输入下放行（阳性），且缺任一项即拒绝（已在 --selftest 覆盖）
  E. 产物来源标记为未认证
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))

import preflight as PF  # noqa: E402

SIGNED = "f7e2b131fcd56a9d9540b1d536c13cea9afdd78b14721fc450f5b3e8d3e0db43"
results: list[tuple[bool, str]] = []


def chk(name: str, cond: bool, detail: str = "") -> None:
    results.append((bool(cond), f"{name}{('  [' + detail + ']') if detail else ''}"))


d = json.loads((ROOT / "p_b" / "DECISIONS.json").read_text(encoding="utf-8"))

# ---------------- A. G2 豁免 ----------------
w = (d.get("g2") or {}).get("waiver") or {}
chk("A1 waiver.status = AUTHOR_GRANTED", w.get("status") == "AUTHOR_GRANTED", str(w.get("status")))
chk("A2 waiver.authentication 字面 UNAUTHENTICATED",
    str(w.get("authentication", "")).strip().upper() == "UNAUTHENTICATED",
    str(w.get("authentication")))
chk("A3 quote 为作者原文（>=12 字符，非占位符）",
    len(str(w.get("quote", "")).strip()) >= 12 and not PF._placeholder(w.get("quote", "")))
chk("A4 waived_at 为 YYYY-MM-DD", bool(__import__("re").fullmatch(r"\d{4}-\d{2}-\d{2}",
                                                                 str(w.get("waived_at", "")))))
_S = w.get("scope") or {}
chk("A5 豁免域 = H6A-GLOVE / H3,H4,H6 / 仅 G2",
    _S.get("project") == "H6A-GLOVE"
    and sorted(_S.get("choices") or []) == ["H3", "H4", "H6"]
    and sorted(_S.get("gates") or []) == ["G2"],
    json.dumps(_S, ensure_ascii=False))
chk("A6 manifest_label 带未认证字样",
    w.get("manifest_label") == "PROVENANCE_UNAUTHENTICATED_AUTHOR_WAIVER")
# 只检查**承重声明字段**，与 validate_g2_waiver 同口径。
# 不能对整个 g2 子树做子串搜索：`waiver_proposal.forbidden` 里就写着
# "authentication=HOST_AUTHENTICATED（等同伪造认证）"这句**禁令**，会被误判为自称。
_claim_fields = [str((d.get("g2") or {}).get("status", "")),
                 str((d.get("g2") or {}).get("authentication", "")),
                 str(w.get("authentication", "")),
                 str(w.get("status_claim", ""))]
chk("A7 承重字段中不存在 HOST_AUTHENTICATED 自称",
    not any("HOST_AUTHENTICATED" in c.upper() or "HOST_VERIFIED" in c.upper()
            for c in _claim_fields), str(_claim_fields))

lab = PF.provenance_label(d)
chk("A8 provenance_label = 未认证", lab["label"] == "PROVENANCE_UNAUTHENTICATED_AUTHOR_WAIVER"
    and lab["authenticated"] is False, lab["label"])

# ---------------- B. G4 冻结 ----------------
disk = hashlib.sha256((ROOT / "TASKSPEC_v1.md").read_bytes()).hexdigest()
chk("B1 frozen_protocol_sha256 = 作者签署目标", d.get("frozen_protocol_sha256") == SIGNED,
    str(d.get("frozen_protocol_sha256"))[:16])
chk("B2 磁盘哈希 = 签署目标", disk == SIGNED, disk[:16])
chk("B3 候选块标记 frozen", bool((d.get("frozen_protocol_candidate") or {}).get("frozen")))
chk("B4 签署人 = AUTHOR 且范围为精确版本",
    (d["frozen_protocol_candidate"].get("signature") or {}).get("signed_by") == "AUTHOR"
    and (d["frozen_protocol_candidate"]["signature"] or {}).get("scope") == "EXACT_VERSION_ONLY")

# ---------------- C. G5 范围 ----------------
g5 = d.get("g5") or {}
sc = g5.get("scope") or {}
chk("C1 status = GRANTED", g5.get("status") == "GRANTED", str(g5.get("status")))
chk("C2 tasks 恰为 [P-B]", sc.get("tasks") == ["P-B"], json.dumps(sc.get("tasks")))
chk("C3 versions 恰为 [S0]（未夹带 S1–S3）", sc.get("versions") == ["S0"],
    json.dumps(sc.get("versions")))
chk("C4 arms 恰为三臂",
    sc.get("arms") == ["region1", "freq", "freq_matched"], json.dumps(sc.get("arms")))
chk("C5 k=18 且 LOSO 22 折", (g5.get("design") or {}).get("k") == 18
    and (g5.get("design") or {}).get("folds") == 22, json.dumps(g5.get("design")))
chk("C6 raw_quote 与 granted_at 齐备",
    bool(str(g5.get("raw_quote", "")).strip()) and bool(str(g5.get("granted_at", "")).strip()))
chk("C7 排除项含 SEALED/GPU/写稿",
    all(x in (g5.get("explicitly_excluded") or []) for x in ("SEALED", "GPU", "论文写作")))

# ---------------- D. 门禁真实放行（S0 三臂） ----------------
fails = PF.check(version="S0", arms=("region1", "freq", "freq_matched"))
chk("D1 preflight 对 S0+三臂放行", fails == [], f"{len(fails)} 项阻塞")
# 未授权版本仍必须拒绝（证明放行不是"全放开"）
f1 = PF.check(version="S1", arms=("region1", "freq", "freq_matched"))
chk("D2 未授权版本 S1 仍被拒", any("G5" in x for x in f1), f"{len(f1)} 项")
f2 = PF.check(version="S0", arms=("region1", "freq"))
chk("D3 删掉 freq_matched 臂仍放行（子集合法）", f2 == [], f"{len(f2)} 项")
f3 = PF.check(version="S0", arms=("region1", "freq", "freq_matched", "pca"))
chk("D4 未授权臂 pca 被拒", any("G5" in x for x in f3), f"{len(f3)} 项")

# ---------------- E. 产物 ----------------
runs = ROOT / "_runs"
chk("E1 _runs 存在（真实运行已落盘）", runs.exists())
if runs.exists():
    for name in ("per_subject.json", "summary.json", "folds.json", "manifest.json"):
        p = runs / "PB_S0_20261123" / name
        chk(f"E2 {name} 存在", p.exists())
    mp = runs / "PB_S0_20261123" / "manifest.json"
    if mp.exists():
        m = json.loads(mp.read_text(encoding="utf-8"))
        chk("E3 manifest.protocol_sha256 = 冻结哈希", m.get("protocol_sha256") == SIGNED)
        chk("E4 manifest.provenance = 未认证标记",
            m.get("provenance") == "PROVENANCE_UNAUTHENTICATED_AUTHOR_WAIVER"
            and m.get("provenance_authenticated") is False)
        chk("E5 manifest.data_md5 = 验收值", m.get("data_md5") == PF.EXPECTED_MD5)
        chk("E6 manifest.constants.K = 18", (m.get("constants") or {}).get("K") == 18)
        chk("E7 S0 未启用 S3 剔帧（版本语义正确）",
            (m.get("s3_frame_filter") or {}).get("enabled") is False)

ok = sum(1 for c, _ in results if c)
for c, msg in results:
    print(("OK   " if c else "FAIL ") + msg)
print(f"\n{ok}/{len(results)} 通过")
sys.exit(0 if ok == len(results) else 1)

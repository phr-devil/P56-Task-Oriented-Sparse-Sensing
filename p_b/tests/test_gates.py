"""门禁独立测试（G2/G4/G5）——合成输入，不读数据、不拟合、不触碰实验产物

目的不是"证明门禁能拒绝"，而是证明**它在正确的条件下才放行**。因此必须有阳性对照：
若门禁无条件拒绝，任何"拒绝测试"都会通过，但门禁其实已经坏了。

核心用例 `test_g2_g4_satisfied_but_g5_missing_still_refuses`：
    G2 与 G4 都模拟为满足，仅缺 G5（真实 CPU DEV 授权）时，仍必须拒绝。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import preflight as PF  # noqa: E402

SHA = "a" * 64
MD5 = PF.EXPECTED_MD5
STATE_OK = "AUTHOR_CHOICE_PROVENANCE: HOST_AUTHENTICATED (synthetic)"
STATE_PENDING = f"AUTHOR_CHOICE_PROVENANCE: {PF.AUTH_PENDING}"
STATE_WAIVED = f"AUTHOR_CHOICE_PROVENANCE: {PF.AUTH_WAIVED}"


def decisions(**over):
    d = {"o1": "A", "o2": "ADOPTED", "o3": "EVIDENCE_REQUESTED",
         "frozen_protocol_sha256": SHA}
    d.update(over)
    return d


def g5(**over):
    d = {"status": "GRANTED",
         "scope": {"tasks": ["P-B"], "versions": ["S0"],
                   "arms": ["region1", "freq", "freq_matched"]},
         "granted_at": "2026-11-23",
         "raw_quote": "synthetic quote"}
    d.update(over)
    return d


EXPORT_SHA = "c" * 64
EXPORT_TEXT = ("synthetic-host-export\n"
               "message 7f3a91c2-h3\n"
               "message 4b18ee07-h4\n"
               "message 9d2c55a1-h6\n")


def g2_bundle(**over):
    """合成 G2 证据包：三条独立回复 + 被哈希锁定的导出原文。"""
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


def replies(ids):
    ch = ("H3", "H4", "H6")
    return [{"choice": c, "message_id": i,
             "thread_url": f"https://chat.example/t/{c.lower()}",
             "captured_at": "2026-11-23"} for c, i in zip(ch, ids)]


def waiver(**over):
    """受限豁免的合成样本（R11）。默认经 `validate_g2_waiver` 应通过。"""
    d = {"status": "AUTHOR_GRANTED",
         "authentication": "UNAUTHENTICATED",
         "quote": "synthetic: 我豁免本项目 H3/H4/H6 的来源核验，接受未认证标记",
         "waived_at": "2026-11-23",
         "scope": {"project": "H6A-GLOVE", "choices": ["H3", "H4", "H6"], "gates": ["G2"]},
         "manifest_label": PF.WAIVER_MANIFEST_LABEL}
    d.update(over)
    return d


def run(**kw):
    base = dict(state_text=STATE_OK, decisions=decisions(g5=g5()),
                protocol_sha=SHA, data_md5=MD5, version="S0",
                arms=("region1", "freq", "freq_matched"),
                g2_bundle=g2_bundle())
    base.update(kw)
    return PF.evaluate(**base)


class TestPositiveControl(unittest.TestCase):
    def test_all_gates_satisfied_passes(self):
        """阳性对照：全满足时必须放行，否则"拒绝"毫无信息量。"""
        self.assertEqual(run(), [])

    def test_restricted_waiver_also_unblocks_g2(self):
        """受限豁免可以放行 G2 —— 但它携带的是 UNAUTHENTICATED，不是认证。"""
        self.assertEqual(run(state_text=STATE_WAIVED,
                             decisions=decisions(g5=g5(), g2={"waiver": waiver()})), [])


class TestG2WaiverIsRestricted(unittest.TestCase):
    """R11：豁免必须是"承认未认证"的限域豁免，不是换一种说法的认证。"""

    def test_claiming_host_authenticated_is_rejected(self):
        """最危险的一种写法：豁免块里自称 HOST_AUTHENTICATED。"""
        fails = run(state_text=STATE_WAIVED,
                    decisions=decisions(g5=g5(),
                                        g2={"waiver": waiver(authentication="HOST_AUTHENTICATED")}))
        self.assertTrue(any("HOST_AUTHENTICATED" in f for f in fails), fails)

    def test_top_level_status_claim_rejected(self):
        """把 g2.status 写成 HOST_AUTHENTICATED 也一样拒绝：不能靠换个字段规避。"""
        fails = run(state_text=STATE_WAIVED,
                    decisions=decisions(g5=g5(), g2={"status": "HOST_AUTHENTICATED",
                                                     "waiver": waiver()}))
        self.assertTrue(any("HOST_AUTHENTICATED" in f for f in fails), fails)

    def test_missing_quote_rejected(self):
        fails = run(state_text=STATE_WAIVED,
                    decisions=decisions(g5=g5(), g2={"waiver": waiver(quote="   ")}))
        self.assertTrue(any("quote" in f for f in fails), fails)

    def test_short_quote_rejected(self):
        fails = run(state_text=STATE_WAIVED,
                    decisions=decisions(g5=g5(), g2={"waiver": waiver(quote="同意")}))
        self.assertTrue(any("过短" in f for f in fails), fails)

    def test_missing_date_rejected(self):
        fails = run(state_text=STATE_WAIVED,
                    decisions=decisions(g5=g5(), g2={"waiver": waiver(waived_at="")}))
        self.assertTrue(any("waived_at" in f for f in fails), fails)

    def test_broader_gate_scope_rejected(self):
        """豁免不得顺带放行 G5（或 G3/G4）。"""
        w = waiver(scope={"project": "H6A-GLOVE", "choices": ["H3", "H4", "H6"],
                          "gates": ["G2", "G5"]})
        fails = run(state_text=STATE_WAIVED,
                    decisions=decisions(g5=g5(), g2={"waiver": w}))
        self.assertTrue(any("gates" in f for f in fails), fails)

    def test_other_project_rejected(self):
        w = waiver(scope={"project": "H6A-SLEEVE", "choices": ["H3", "H4", "H6"],
                          "gates": ["G2"]})
        fails = run(state_text=STATE_WAIVED,
                    decisions=decisions(g5=g5(), g2={"waiver": w}))
        self.assertTrue(any("project" in f for f in fails), fails)

    def test_missing_choice_rejected(self):
        """三条独立回复是 R1 误判的核心，豁免也不得把它们并成两条。"""
        w = waiver(scope={"project": "H6A-GLOVE", "choices": ["H3", "H4"], "gates": ["G2"]})
        fails = run(state_text=STATE_WAIVED,
                    decisions=decisions(g5=g5(), g2={"waiver": w}))
        self.assertTrue(any("choices" in f for f in fails), fails)

    def test_manifest_label_required(self):
        """未认证标记必须能落进 manifest，否则下游可被误读为已认证。"""
        fails = run(state_text=STATE_WAIVED,
                    decisions=decisions(g5=g5(), g2={"waiver": waiver(manifest_label="")}))
        self.assertTrue(any("manifest_label" in f for f in fails), fails)

    def test_provenance_label_never_says_host_when_waived(self):
        lab = PF.provenance_label({"g2": {"waiver": waiver()}})
        self.assertFalse(lab["authenticated"])
        self.assertNotIn("HOST", lab["label"])
        self.assertEqual(lab["label"], PF.WAIVER_MANIFEST_LABEL)

    def test_provenance_label_defaults_to_unresolved(self):
        """未闭合时不得默认成 HOST_AUTHENTICATED —— 默认值偏袒任何一方都是谎。"""
        lab = PF.provenance_label({"g2": {"status": "HOST_AUTHENTICATION_PENDING"}})
        self.assertFalse(lab["authenticated"])
        self.assertEqual(lab["label"], "UNRESOLVED")

    def test_provenance_label_host_only_when_closed(self):
        lab = PF.provenance_label({"g2": {"status": "HOST_AUTHENTICATED"}})
        self.assertTrue(lab["authenticated"])
        self.assertEqual(lab["label"], "HOST_AUTHENTICATED")


class TestG2EvidenceIsLoadBearing(unittest.TestCase):
    """G2 是本轮硬化的门：只改 STATE 一行字不得放行。"""

    def test_declaration_alone_does_not_pass(self):
        fails = run(g2_bundle=None)
        self.assertTrue(fails)
        self.assertTrue(all("G2" in f for f in fails), fails)

    def test_author_attestation_rejected(self):
        fails = run(g2_bundle=g2_bundle(attested_by="AUTHOR"))
        self.assertTrue(any("attested_by" in f for f in fails))

    def test_duplicate_ids_rejected(self):
        """三条回复共用一个 id ⇒ 不是三条独立回复。"""
        fails = run(g2_bundle=g2_bundle(replies=replies(["7f3a91c2-h3"] * 3)))
        self.assertTrue(any("重复" in f for f in fails), fails)

    def test_id_absent_from_export_rejected(self):
        """格式合法但原文里没有的 id 必须被拒——否则等于填假 id。"""
        fails = run(g2_bundle=g2_bundle(replies=replies(
            ["7f3a91c2-h3", "4b18ee07-h4", "ffffffff-h6"])))
        self.assertTrue(any("未出现在导出原文" in f for f in fails), fails)

    def test_export_hash_mismatch_rejected(self):
        fails = run(g2_bundle=g2_bundle(export_sha256="d" * 64))
        self.assertTrue(any("哈希不符" in f for f in fails), fails)

    def test_wrong_choice_set_rejected(self):
        """H3 重复两次、缺 H6：choices 必须恰为 H3/H4/H6。"""
        r = replies(["7f3a91c2-h3", "4b18ee07-h4", "9d2c55a1-h6"])
        r[2]["choice"] = "H3"
        fails = run(g2_bundle=g2_bundle(replies=r))
        self.assertTrue(any("choices" in f for f in fails), fails)

    def test_missing_thread_url_rejected(self):
        r = replies(["7f3a91c2-h3", "4b18ee07-h4", "9d2c55a1-h6"])
        r[0]["thread_url"] = ""
        fails = run(g2_bundle=g2_bundle(replies=r))
        self.assertTrue(any("thread_url" in f for f in fails), fails)


class TestG5IsLoadBearing(unittest.TestCase):
    def test_g2_g4_satisfied_but_g5_missing_still_refuses(self):
        """核心用例：这是本轮要求独立验证的那一条。"""
        fails = run(decisions=decisions())          # 无 g5 键
        self.assertTrue(fails)
        self.assertTrue(any("G5" in f for f in fails))
        # 且失败**只**来自 G5 —— 证明 G2/G4 确实已满足，不是被别的门顺手拦住
        self.assertTrue(all("G5" in f for f in fails), fails)

    def test_g5_revoked_refuses(self):
        fails = run(decisions=decisions(g5=g5(status="REVOKED")))
        self.assertTrue(any("G5" in f for f in fails))

    def test_g5_paused_refuses(self):
        fails = run(decisions=decisions(g5=g5(status="PAUSED")))
        self.assertTrue(any("G5" in f for f in fails))

    def test_g5_scope_version_mismatch_refuses(self):
        """授权只覆盖 S1 时，跑 S0 必须被拒 —— 范围必须逐项匹配，不能笼统放行。"""
        fails = run(decisions=decisions(g5=g5(scope={"tasks": ["P-B"], "versions": ["S1"],
                                                     "arms": ["region1", "freq",
                                                              "freq_matched"]})))
        self.assertTrue(any("G5" in f for f in fails))

    def test_g5_scope_arms_mismatch_refuses(self):
        fails = run(decisions=decisions(g5=g5(scope={"tasks": ["P-B"], "versions": ["S0"],
                                                     "arms": ["region1", "freq"]})))
        self.assertTrue(any("freq_matched" in f for f in fails))

    def test_g5_scope_task_mismatch_refuses(self):
        fails = run(decisions=decisions(g5=g5(scope={"tasks": ["P-A"], "versions": ["S0"],
                                                     "arms": ["region1", "freq",
                                                              "freq_matched"]})))
        self.assertTrue(any("G5" in f for f in fails))

    def test_g5_without_raw_quote_refuses(self):
        """只写一个布尔位不算授权：必须留原文引用。"""
        fails = run(decisions=decisions(g5=g5(raw_quote="   ")))
        self.assertTrue(any("raw_quote" in f for f in fails))

    def test_g5_without_granted_at_refuses(self):
        fails = run(decisions=decisions(g5=g5(granted_at="")))
        self.assertTrue(any("granted_at" in f for f in fails))


class TestOtherGates(unittest.TestCase):
    def test_g2_pending_refuses(self):
        fails = run(state_text=STATE_PENDING)
        self.assertTrue(any("G2" in f for f in fails))

    def test_g2_missing_line_refuses(self):
        fails = run(state_text="# STATE\n")
        self.assertTrue(any("G2" in f for f in fails))

    def test_g4_missing_freeze_refuses(self):
        d = decisions(g5=g5())
        d.pop("frozen_protocol_sha256")
        fails = run(decisions=d)
        self.assertTrue(any("G4" in f for f in fails))

    def test_g4_hash_mismatch_refuses(self):
        fails = run(decisions=decisions(frozen_protocol_sha256="b" * 64, g5=g5()))
        self.assertTrue(any("G4" in f for f in fails))

    def test_g1_md5_mismatch_refuses(self):
        fails = run(data_md5="0" * 32)
        self.assertTrue(any("G1" in f for f in fails))

    def test_g1_missing_data_refuses(self):
        fails = run(data_md5=None)
        self.assertTrue(any("G1" in f for f in fails))

    def test_pending_decision_refuses(self):
        fails = run(decisions=decisions(o1="PENDING", g5=g5()))
        self.assertTrue(any("O1" in f for f in fails))


class TestNoSideEffects(unittest.TestCase):
    def test_evaluate_does_not_touch_disk(self):
        """纯函数：给出完全合成的输入，不得改动 STATE / DECISIONS / TASKSPEC / 数据。"""
        watched = [PF.STATE, PF.DECISIONS, PF.TASKSPEC, PF.MAT]
        before = [(p.exists(), p.stat().st_mtime_ns if p.exists() else None) for p in watched]
        self.assertEqual(run(), [])
        after = [(p.exists(), p.stat().st_mtime_ns if p.exists() else None) for p in watched]
        self.assertEqual(before, after)

    def test_selftest_matrix_all_pass(self):
        """内置合成矩阵整体通过（含阳性对照）。"""
        self.assertEqual(PF.selftest(verbose=False), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

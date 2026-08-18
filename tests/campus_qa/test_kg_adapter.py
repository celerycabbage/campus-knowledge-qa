"""Tests for KGAdapter and policy sidecar behavior."""

from __future__ import annotations

import unittest
from pathlib import Path

from campus_ai_algorithm.campus_qa.kg_adapter import (  # noqa: E402
    load_knowledge_records,
)
from campus_ai_algorithm.campus_qa.knowledge_policy import (  # noqa: E402
    KnowledgePolicy,
    resolve_policy_for_environment,
)

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures"
KG_PATH = FIXTURE_ROOT / "kg_adapter_synthetic.jsonl"
SIDECAR_PATH = FIXTURE_ROOT / "policy_sidecar_synthetic.jsonl"


class TestKGAdapter(unittest.TestCase):
    def test_alias_mapping_and_policy_join(self) -> None:
        result = load_knowledge_records(
            KG_PATH,
            kb_version="v2_synthetic",
            sidecar_path=SIDECAR_PATH,
            environment="test",
        )

        self.assertEqual(6, result.audit.raw_row_count)
        self.assertEqual(6, result.audit.parse_success_count)
        self.assertEqual(5, result.audit.required_field_complete_count)
        self.assertEqual(6, result.audit.unique_key_count)
        self.assertEqual(5, result.audit.policy_join_count)

        by_id = {record.knowledge_id: record for record in result.records}
        self.assertEqual("校园卡如何补办？", by_id["KB_SYN_001"].canonical_question)
        self.assertEqual(
            "统一认证登录失败怎么办？", by_id["KB_SYN_002"].canonical_question
        )
        self.assertEqual("allow", by_id["KB_SYN_001"].answer_policy)
        self.assertEqual(
            "synthetic student service manual",
            by_id["KB_SYN_001"].source_reference,
        )
        self.assertFalse(by_id["KB_SYN_001"].is_virtual)
        self.assertEqual("reference_only", by_id["KB_SYN_002"].answer_policy)
        self.assertEqual(
            "synthetic account support note",
            by_id["KB_SYN_002"].source_reference,
        )
        self.assertTrue(by_id["KB_SYN_002"].is_virtual)
        self.assertIn("source_unknown", by_id["KB_SYN_002"].policy_reason_codes)

    def test_missing_sidecar_is_explicit_reference_only_in_test(self) -> None:
        result = load_knowledge_records(
            KG_PATH,
            kb_version="v2_synthetic",
            sidecar_path=SIDECAR_PATH,
            environment="test",
        )
        missing = {record.knowledge_id: record for record in result.records}[
            "KB_SYN_004"
        ]

        self.assertEqual("reference_only", missing.answer_policy)
        self.assertIn("sidecar_missing", missing.policy_reason_codes)
        self.assertIn("sidecar_default_reference_only", missing.policy_reason_codes)

    def test_missing_sidecar_fails_closed_in_production(self) -> None:
        result = load_knowledge_records(
            KG_PATH,
            kb_version="v2_synthetic",
            sidecar_path=SIDECAR_PATH,
            environment="production",
        )
        missing = {record.knowledge_id: record for record in result.records}[
            "KB_SYN_004"
        ]

        self.assertEqual("fail_closed", missing.answer_policy)
        self.assertIn("sidecar_default_fail_closed", missing.policy_reason_codes)

    def test_test_allow_does_not_auto_upgrade_to_production_allow(self) -> None:
        result = load_knowledge_records(
            KG_PATH,
            kb_version="v2_synthetic",
            sidecar_path=SIDECAR_PATH,
            environment="production",
        )
        record = {record.knowledge_id: record for record in result.records}[
            "KB_SYN_001"
        ]

        self.assertEqual("fail_closed", record.answer_policy)
        self.assertIn("environment_mismatch", record.policy_reason_codes)

    def test_expired_policy_is_reference_only_in_test(self) -> None:
        result = load_knowledge_records(
            KG_PATH,
            kb_version="v2_synthetic",
            sidecar_path=SIDECAR_PATH,
            environment="test",
        )
        expired = {record.knowledge_id: record for record in result.records}[
            "KB_SYN_003"
        ]

        self.assertEqual("reference_only", expired.answer_policy)
        self.assertIn("policy_expired", expired.policy_reason_codes)
        self.assertEqual(1, result.audit.expired_policy_count)

    def test_unverified_allow_fails_closed(self) -> None:
        result = load_knowledge_records(
            KG_PATH,
            kb_version="v2_synthetic",
            sidecar_path=SIDECAR_PATH,
            environment="test",
        )
        record = {record.knowledge_id: record for record in result.records}[
            "KB_SYN_005"
        ]

        self.assertEqual("fail_closed", record.answer_policy)
        self.assertIn("unverified_allow", record.policy_reason_codes)

    def test_test_allow_only_works_in_test_environment(self) -> None:
        policy = KnowledgePolicy(
            kb_version="v2_synthetic",
            knowledge_id="KB_DEMO",
            source_status="unverified",
            officially_verified=False,
            answer_environment="test",
            answer_policy="test_allow",
        )

        test_policy = resolve_policy_for_environment(policy, environment="test")
        production_policy = resolve_policy_for_environment(
            policy,
            environment="production",
        )

        self.assertEqual("test_allow", test_policy.answer_policy)
        self.assertEqual("fail_closed", production_policy.answer_policy)
        self.assertIn(
            "test_allow_outside_test",
            production_policy.policy_reason_codes,
        )

    def test_missing_required_field_fails_closed(self) -> None:
        result = load_knowledge_records(
            KG_PATH,
            kb_version="v2_synthetic",
            sidecar_path=SIDECAR_PATH,
            environment="test",
        )
        record = {record.knowledge_id: record for record in result.records}[
            "KB_SYN_006"
        ]

        self.assertEqual("fail_closed", record.answer_policy)
        self.assertIn("missing_required_field", record.policy_reason_codes)
        self.assertIn("missing_answer", record.policy_reason_codes)
        self.assertIn("required_field_fail_closed", record.policy_reason_codes)

    def test_to_knowledge_item_keeps_legacy_loader_compatibility(self) -> None:
        result = load_knowledge_records(
            KG_PATH,
            kb_version="v2_synthetic",
            sidecar_path=SIDECAR_PATH,
            environment="test",
        )
        item = result.records[0].to_knowledge_item()

        self.assertEqual("KB_SYN_001", item.knowledge_id)
        self.assertEqual("校园卡如何补办？", item.canonical_question)
        self.assertEqual("yes", item.auto_answer_policy)
        self.assertEqual("low", item.risk_level)
        self.assertEqual("synthetic student service manual", item.source)
        self.assertFalse(item.is_virtual)


if __name__ == "__main__":
    unittest.main()

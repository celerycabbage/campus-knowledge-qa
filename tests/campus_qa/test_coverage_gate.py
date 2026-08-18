"""Unit tests for the standalone CoverageGate policy."""

from __future__ import annotations

import unittest

from campus_ai_algorithm.campus_qa.coverage_gate import (  # noqa: E402
    DIRECT_ANSWER,
    NO_COVERAGE,
    RELATED_ONLY,
    CoverageConfig,
    CoverageGate,
    core_question_bigram_recall,
    extract_coverage_features,
)
from campus_ai_algorithm.campus_qa.schemas import (  # noqa: E402
    KnowledgeItem,
    RetrievalCandidate,
)


def candidate(
    score: float,
    rank: int,
    category: str = "图书馆自习",
    retrieval_text: str = "图书馆座位预约与开放时间",
) -> RetrievalCandidate:
    item = KnowledgeItem(
        knowledge_id=f"KB_TEST_{rank:03d}",
        raw_question="测试问题",
        canonical_question="测试标准问题",
        category=category,
        answer="测试答案",
        source="测试来源",
        is_virtual=True,
        production_usable=False,
        risk_level="low",
        auto_answer_policy="test_only",
        retrieval_text=retrieval_text,
    )
    return RetrievalCandidate(
        item=item,
        score=score,
        rank=rank,
        retriever="sentence_transformers:BAAI/bge-small-zh-v1.5",
    )


class TestCoverageGate(unittest.TestCase):
    def setUp(self) -> None:
        self.config = CoverageConfig(
            version="coverage_test_v1",
            direct_min_top1_score=0.70,
            direct_min_margin=0.05,
            related_min_top1_score=0.55,
            direct_min_signal_coverage=0.0,
            direct_min_same_category_ratio=0.0,
            direct_min_candidates=2,
        )
        self.gate = CoverageGate(self.config)

    def test_direct_answer_when_score_and_margin_pass(self) -> None:
        decision = self.gate.decide(
            "图书馆怎么预约",
            [candidate(0.81, 1), candidate(0.70, 2), candidate(0.65, 3)],
        )
        self.assertEqual(DIRECT_ANSWER, decision.coverage_action)
        self.assertEqual("coverage_test_v1", decision.threshold_version)
        self.assertIn("direct_thresholds_passed", decision.reason_codes)

    def test_related_only_when_score_passes_but_margin_does_not(self) -> None:
        decision = self.gate.decide(
            "图书馆怎么预约",
            [candidate(0.72, 1), candidate(0.70, 2), candidate(0.66, 3)],
        )
        self.assertEqual(RELATED_ONLY, decision.coverage_action)
        self.assertIn("direct_margin_not_met", decision.reason_codes)
        self.assertIn("related_score_passed", decision.reason_codes)

    def test_canonical_match_can_override_only_margin_failure(self) -> None:
        config = CoverageConfig(
            version="coverage_override_test",
            direct_min_top1_score=0.70,
            direct_min_margin=0.08,
            related_min_top1_score=0.62,
            canonical_override_min_margin=0.03,
            canonical_override_min_bigram_recall=0.60,
        )
        gate = CoverageGate(config)
        top1 = candidate(0.7021, 1)
        top1 = RetrievalCandidate(
            item=top1.item.__class__(
                **{
                    **top1.item.__dict__,
                    "canonical_question": "考试成绩查询方式是什么？",
                }
            ),
            score=top1.score,
            rank=top1.rank,
            retriever=top1.retriever,
        )
        decision = gate.decide(
            "怎么查成绩",
            [top1, candidate(0.6635, 2), candidate(0.6037, 3)],
        )
        self.assertEqual(DIRECT_ANSWER, decision.coverage_action)
        self.assertEqual(
            ("direct_canonical_match_override",),
            decision.reason_codes,
        )

    def test_single_exact_canonical_match_can_override_candidate_count(self) -> None:
        config = CoverageConfig(
            version="coverage_single_match_override_test",
            direct_min_top1_score=0.70,
            direct_min_margin=0.08,
            related_min_top1_score=0.62,
            direct_min_signal_coverage=0.0,
            direct_min_same_category_ratio=0.0,
            direct_min_candidates=2,
            canonical_override_min_margin=0.03,
            canonical_override_min_bigram_recall=0.60,
        )
        top1 = candidate(0.81, 1)
        top1 = RetrievalCandidate(
            item=top1.item.__class__(
                **{
                    **top1.item.__dict__,
                    "canonical_question": "library weekend hours",
                    "retrieval_text": "library weekend hours",
                }
            ),
            score=top1.score,
            rank=top1.rank,
            retriever=top1.retriever,
        )
        decision = CoverageGate(config).decide("library weekend hours", [top1])
        self.assertEqual(DIRECT_ANSWER, decision.coverage_action)
        self.assertEqual(
            ("direct_canonical_match_override",),
            decision.reason_codes,
        )

    def test_canonical_match_override_does_not_rescue_low_score(self) -> None:
        config = CoverageConfig(
            version="coverage_override_test",
            direct_min_top1_score=0.70,
            direct_min_margin=0.08,
            related_min_top1_score=0.62,
            canonical_override_min_margin=0.03,
            canonical_override_min_bigram_recall=0.60,
        )
        gate = CoverageGate(config)
        top1 = candidate(0.65, 1)
        top1 = RetrievalCandidate(
            item=top1.item.__class__(
                **{
                    **top1.item.__dict__,
                    "canonical_question": "考试成绩查询方式是什么？",
                }
            ),
            score=top1.score,
            rank=top1.rank,
            retriever=top1.retriever,
        )
        decision = gate.decide("怎么查成绩", [top1, candidate(0.60, 2)])
        self.assertEqual(RELATED_ONLY, decision.coverage_action)

    def test_core_question_match_normalizes_common_query_wording(self) -> None:
        self.assertGreaterEqual(
            core_question_bigram_recall(
                "怎么查成绩",
                "考试成绩查询方式是什么？",
            ),
            0.60,
        )

    def test_no_coverage_when_related_score_does_not_pass(self) -> None:
        decision = self.gate.decide(
            "图书馆怎么预约",
            [candidate(0.49, 1), candidate(0.47, 2), candidate(0.45, 3)],
        )
        self.assertEqual(NO_COVERAGE, decision.coverage_action)
        self.assertIn("related_score_not_met", decision.reason_codes)

    def test_empty_query_is_no_coverage(self) -> None:
        decision = self.gate.decide("   ", [candidate(0.90, 1), candidate(0.50, 2)])
        self.assertEqual(NO_COVERAGE, decision.coverage_action)
        self.assertEqual(("empty_query",), decision.reason_codes)

    def test_no_candidates_is_no_coverage(self) -> None:
        decision = self.gate.decide("图书馆怎么预约", [])
        self.assertEqual(NO_COVERAGE, decision.coverage_action)
        self.assertEqual(("no_retrieval_candidates",), decision.reason_codes)

    def test_signal_coverage_can_block_direct_answer(self) -> None:
        config = CoverageConfig(
            version="coverage_signal_test",
            direct_min_top1_score=0.70,
            direct_min_margin=0.05,
            related_min_top1_score=0.55,
            direct_min_signal_coverage=1.0,
            direct_min_candidates=2,
        )
        gate = CoverageGate(config)
        decision = gate.decide(
            "图书馆座位怎么预约",
            [
                candidate(0.82, 1, retrieval_text="宿舍电费充值"),
                candidate(0.70, 2),
            ],
        )
        self.assertEqual(RELATED_ONLY, decision.coverage_action)
        self.assertIn("query_signal_coverage_not_met", decision.reason_codes)

    def test_features_report_score_distribution_and_category_ratio(self) -> None:
        features = extract_coverage_features(
            "图书馆怎么预约",
            [
                candidate(0.80, 1, category="图书馆自习"),
                candidate(0.70, 2, category="图书馆自习"),
                candidate(0.60, 3, category="校园生活"),
            ],
        )
        self.assertAlmostEqual(0.10, features.top1_top2_margin)
        self.assertAlmostEqual(0.70, features.top3_score_mean)
        self.assertAlmostEqual(2 / 3, features.same_category_ratio)

    def test_invalid_threshold_order_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CoverageConfig(
                version="bad",
                direct_min_top1_score=0.60,
                direct_min_margin=0.05,
                related_min_top1_score=0.70,
            ).validate()

    def test_default_config_is_loadable(self) -> None:
        gate = CoverageGate.from_default_config()
        self.assertEqual("coverage_v0.1", gate.config.version)
        self.assertLessEqual(
            gate.config.related_min_top1_score,
            gate.config.direct_min_top1_score,
        )

    def test_decision_serializes_without_candidate_content(self) -> None:
        decision = self.gate.decide(
            "图书馆怎么预约",
            [candidate(0.81, 1), candidate(0.70, 2)],
        )
        payload = decision.to_dict()
        self.assertEqual(DIRECT_ANSWER, payload["coverage_action"])
        self.assertNotIn("query", payload)
        self.assertNotIn("answer", payload)


if __name__ == "__main__":
    unittest.main()

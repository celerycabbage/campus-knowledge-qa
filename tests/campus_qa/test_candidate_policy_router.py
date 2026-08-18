"""Tests for policy-aware routing of retrieval candidates."""

from __future__ import annotations

from campus_ai_algorithm.campus_qa.candidate_policy_router import (  # noqa: E402
    route_candidates,
)
from campus_ai_algorithm.campus_qa.schemas import (  # noqa: E402
    KnowledgeItem,
    RetrievalCandidate,
)


def make_candidate(
    knowledge_id: str,
    policy: str,
    rank: int,
) -> RetrievalCandidate:
    item = KnowledgeItem(
        knowledge_id=knowledge_id,
        raw_question="测试问题",
        canonical_question=f"{knowledge_id} 标准问题",
        category="校园生活",
        answer="测试答案",
        source="测试来源",
        is_virtual=False,
        production_usable=policy == "allow",
        risk_level="low",
        auto_answer_policy="yes" if policy == "allow" else "no",
        retrieval_text="测试问题",
        answer_policy=policy,
    )
    return RetrievalCandidate(
        item=item,
        score=0.9 - rank * 0.1,
        rank=rank,
        retriever="test",
    )


def test_blocked_top1_is_removed_but_top2_allow_survives():
    routing = route_candidates(
        [
            make_candidate("KB_BLOCK", "block", 1),
            make_candidate("KB_ALLOW", "allow", 2),
        ],
        environment="test",
    )

    assert [c.item.knowledge_id for c in routing.visible_candidates] == ["KB_ALLOW"]
    assert routing.to_counts() == {
        "visible": 1,
        "allow": 1,
        "reference_only": 0,
        "blocked": 1,
    }


def test_test_allow_is_visible_only_in_test():
    candidate = make_candidate("KB_DEMO", "test_allow", 1)

    test_routing = route_candidates([candidate], environment="test")
    production_routing = route_candidates([candidate], environment="production")

    assert test_routing.allow_candidates == [candidate]
    assert production_routing.blocked_candidates == [candidate]

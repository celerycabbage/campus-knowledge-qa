"""Tests for ResponsePolicy v0.1."""

from __future__ import annotations

import json
import time

from campus_ai_algorithm.campus_qa.coverage_gate import (
    CoverageDecision,
    CoverageFeatures,
)
from campus_ai_algorithm.campus_qa.query_risk_guard import QueryRiskDecision
from campus_ai_algorithm.campus_qa.response_policy import (
    ResponsePolicy,
    _focus_retrieval_candidates,
)
from campus_ai_algorithm.campus_qa.schemas import KnowledgeItem, RetrievalCandidate


def make_risk_decision(risk_action: str) -> QueryRiskDecision:
    return QueryRiskDecision(
        risk_action=risk_action,
        risk_type="none" if risk_action == "allow" else "illegal_action",
        risk_level="none" if risk_action == "allow" else "high",
        rule_version="risk_v0.1",
        matched_rule_ids=[],
        reason_codes=["test_reason"],
        need_human_transfer=risk_action in {"human_transfer", "emergency_redirect"},
    )


def make_coverage_decision(coverage_action: str) -> CoverageDecision:
    features = CoverageFeatures(
        candidate_count=3,
        top1_score=0.8,
        top2_score=0.6,
        top1_top2_margin=0.2,
        top3_score_mean=0.6,
        top3_score_std=0.1,
        query_signal_count=2,
        missing_query_signal_count=0,
        query_signal_coverage=1.0,
        same_category_ratio=1.0,
    )
    return CoverageDecision(
        coverage_action=coverage_action,
        confidence=0.8,
        threshold_version="coverage_v0.1",
        features=features,
        reason_codes=("test_coverage_reason",),
    )


def test_risk_refuse_overrides_direct_coverage():
    policy = ResponsePolicy()
    decision = policy.decide(
        query="怎么伪造请假条",
        risk_decision=make_risk_decision("refuse"),
        coverage_decision=make_coverage_decision("direct_answer"),
        candidates=[],
        environment="test",
    )
    assert decision.action == "refuse"
    assert decision.references == []


def make_candidate(
    auto_answer_policy: str = "yes",
    production_usable: bool = True,
    answer_policy: str = "allow",
    score: float = 0.85,
) -> RetrievalCandidate:
    item = KnowledgeItem(
        knowledge_id="KB_TEST_001",
        raw_question="图书馆周末开门不？",
        canonical_question="图书馆周末开放时间？",
        category="图书馆自习",
        answer="模拟答案：图书馆周末通常开放。",
        source="虚拟图书馆开放时间说明",
        is_virtual=True,
        production_usable=production_usable,
        risk_level="low",
        auto_answer_policy=auto_answer_policy,
        retrieval_text="图书馆周末开放时间",
        # KGAdapter 会把 KnowledgePolicy 带到这个字段；ResponsePolicy 靠它区分三桶。
        answer_policy=answer_policy,
    )
    return RetrievalCandidate(item=item, score=score, rank=1, retriever="test")


def make_topic_candidate(
    knowledge_id: str,
    canonical_question: str,
    *,
    score: float,
) -> RetrievalCandidate:
    item = KnowledgeItem(
        knowledge_id=knowledge_id,
        raw_question=canonical_question,
        canonical_question=canonical_question,
        category="校园服务",
        answer=f"{canonical_question}的测试答案",
        source="测试知识库",
        is_virtual=False,
        production_usable=True,
        risk_level="low",
        auto_answer_policy="yes",
        retrieval_text=canonical_question,
        answer_policy="allow",
    )
    return RetrievalCandidate(item=item, score=score, rank=1, retriever="test")


def test_focus_candidates_prefers_generic_campus_card_loss_procedure():
    candidates = [
        make_topic_candidate(
            "KB_FOUND",
            "挂失后找回校园卡如何恢复？",
            score=0.79,
        ),
        make_topic_candidate(
            "KB_MISUSE",
            "校园卡丢失后他人能否冒用？",
            score=0.76,
        ),
        make_topic_candidate(
            "KB_LOSS",
            "校园卡挂失和解挂操作方式？",
            score=0.74,
        ),
    ]

    focused = _focus_retrieval_candidates(
        "校园卡丢了怎么办",
        candidates,
        top_k=5,
    )

    assert [candidate.item.knowledge_id for candidate in focused] == ["KB_LOSS"]


def test_focus_candidates_prefers_campus_library_weekend_hours():
    candidates = [
        make_topic_candidate(
            "KB_PUBLIC_LIBRARY",
            "学校周边公共图书馆开放时间？",
            score=0.82,
        ),
        make_topic_candidate(
            "KB_CAMPUS_LIBRARY",
            "图书馆周末开放时间",
            score=0.75,
        ),
    ]

    focused = _focus_retrieval_candidates(
        "图书馆周末开门面",
        candidates,
        top_k=5,
    )

    assert [candidate.item.knowledge_id for candidate in focused] == [
        "KB_CAMPUS_LIBRARY"
    ]


def test_focus_candidates_prefers_general_self_study_information():
    candidates = [
        make_topic_candidate(
            "KB_24H",
            "24小时自习室位置",
            score=0.83,
        ),
        make_topic_candidate(
            "KB_GENERAL",
            "自习室开放时间和位置？",
            score=0.72,
        ),
    ]

    focused = _focus_retrieval_candidates(
        "图书馆可以自习吗",
        candidates,
        top_k=5,
    )

    assert [candidate.item.knowledge_id for candidate in focused] == ["KB_GENERAL"]


def test_allow_direct_allow_returns_direct_answer():
    policy = ResponsePolicy()
    candidate = make_candidate()
    decision = policy.decide(
        query="图书馆周末开门不？",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=make_coverage_decision("direct_answer"),
        candidates=[candidate],
        environment="test",
    )
    assert decision.action == "direct_answer"
    assert decision.answer_text == candidate.item.answer
    assert decision.references[0]["knowledge_id"] == "KB_TEST_001"


def test_no_coverage_returns_no_answer():
    policy = ResponsePolicy()
    decision = policy.decide(
        query="学校有没有飞行课？",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=make_coverage_decision("no_coverage"),
        candidates=[make_candidate(score=0.52)],
        environment="test",
    )
    assert decision.action == "no_answer"
    assert decision.references == []


def test_no_coverage_can_show_low_confidence_allowed_reference():
    policy = ResponsePolicy()
    candidate = make_candidate(answer_policy="test_allow", score=0.58)
    decision = policy.decide(
        query="可能相关但不确定的问题",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=make_coverage_decision("no_coverage"),
        candidates=[candidate],
        environment="test",
    )
    assert decision.action == "no_answer_with_reference"
    assert decision.need_human_transfer is True
    assert decision.need_user_confirmation is True
    assert candidate.item.answer in decision.answer_text
    assert len(decision.references) == 1
    assert decision.references[0]["answer_text"] == candidate.item.answer


def test_no_coverage_below_reference_floor_stays_empty():
    policy = ResponsePolicy()
    candidate = make_candidate(answer_policy="test_allow", score=0.52)
    decision = policy.decide(
        query="明显不相关的问题",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=make_coverage_decision("no_coverage"),
        candidates=[candidate],
        environment="test",
    )
    assert decision.action == "no_answer"
    assert decision.references == []
    assert candidate.item.answer not in decision.answer_text


def test_no_coverage_reference_only_does_not_leak_answer():
    policy = ResponsePolicy()
    candidate = make_candidate(answer_policy="reference_only", score=0.58)
    decision = policy.decide(
        query="受限知识的相近问题",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=make_coverage_decision("no_coverage"),
        candidates=[candidate],
        environment="test",
    )
    assert decision.action == "no_answer"
    assert decision.references == []
    assert candidate.item.answer not in decision.answer_text


def test_reference_only_knowledge_returns_related_only():
    policy = ResponsePolicy()
    candidate = make_candidate(auto_answer_policy="no", answer_policy="reference_only")
    decision = policy.decide(
        query="休学需要什么条件？",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=make_coverage_decision("direct_answer"),
        candidates=[candidate],
        environment="test",
    )
    assert decision.action == "related_only"
    assert candidate.item.answer not in decision.answer_text
    assert candidate.item.canonical_question in decision.answer_text
    assert decision.references[0]["category"] == "图书馆自习"
    assert decision.references[0]["score"] == 0.85


def test_related_only_includes_answer_for_test_allowed_reference():
    policy = ResponsePolicy()
    candidate = make_candidate(answer_policy="test_allow")
    decision = policy.decide(
        query="相近问题",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=make_coverage_decision("related_only"),
        candidates=[candidate],
        environment="test",
    )
    assert candidate.item.answer in decision.answer_text
    assert decision.references[0]["answer_text"] == candidate.item.answer


def test_single_manually_verified_candidate_can_answer_directly():
    policy = ResponsePolicy()
    candidate = make_candidate(answer_policy="allow")
    coverage = make_coverage_decision("related_only")
    coverage = CoverageDecision(
        coverage_action=coverage.coverage_action,
        confidence=0.85,
        threshold_version=coverage.threshold_version,
        features=coverage.features,
        reason_codes=(
            "not_enough_candidates_for_direct",
            "related_score_passed",
        ),
    )

    decision = policy.decide(
        query="校园卡丢了怎么办",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=coverage,
        candidates=[candidate],
        environment="test",
    )

    assert decision.action == "direct_answer"
    assert decision.answer_text == candidate.item.answer
    assert "single_verified_candidate_override" in decision.reason_codes


def test_single_demo_allowed_candidate_does_not_use_verified_override():
    policy = ResponsePolicy()
    candidate = make_candidate(answer_policy="test_allow")
    coverage = make_coverage_decision("related_only")
    coverage = CoverageDecision(
        coverage_action=coverage.coverage_action,
        confidence=0.85,
        threshold_version=coverage.threshold_version,
        features=coverage.features,
        reason_codes=(
            "not_enough_candidates_for_direct",
            "related_score_passed",
        ),
    )

    decision = policy.decide(
        query="相近问题",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=coverage,
        candidates=[candidate],
        environment="test",
    )

    assert decision.action == "related_only"


def test_margin_ambiguity_returns_best_effort_with_confirmation():
    policy = ResponsePolicy()
    candidate = make_candidate(answer_policy="test_allow")
    coverage = make_coverage_decision("related_only")
    coverage = CoverageDecision(
        coverage_action=coverage.coverage_action,
        confidence=0.75,
        threshold_version=coverage.threshold_version,
        features=coverage.features,
        reason_codes=("direct_margin_not_met", "related_score_passed"),
    )
    decision = policy.decide(
        query="图书馆怎么预约",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=coverage,
        candidates=[candidate],
        environment="test",
    )
    assert decision.action == "best_effort_answer"
    assert decision.need_user_confirmation is True
    assert candidate.item.answer in decision.answer_text
    assert "best_effort_margin_ambiguity" in decision.reason_codes


def test_low_score_related_does_not_become_best_effort():
    policy = ResponsePolicy()
    candidate = make_candidate(answer_policy="test_allow")
    coverage = make_coverage_decision("related_only")
    coverage = CoverageDecision(
        coverage_action=coverage.coverage_action,
        confidence=0.65,
        threshold_version=coverage.threshold_version,
        features=coverage.features,
        reason_codes=(
            "direct_score_not_met",
            "direct_margin_not_met",
            "related_score_passed",
        ),
    )
    decision = policy.decide(
        query="模糊问题",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=coverage,
        candidates=[candidate],
        environment="test",
    )
    assert decision.action == "related_only"
    assert decision.need_user_confirmation is False


def test_test_allow_can_answer_only_in_test():
    policy = ResponsePolicy()
    candidate = make_candidate(
        auto_answer_policy="no",
        production_usable=False,
        answer_policy="test_allow",
    )

    test_decision = policy.decide(
        query="图书馆周末开门不？",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=make_coverage_decision("direct_answer"),
        candidates=[candidate],
        environment="test",
    )
    production_decision = policy.decide(
        query="图书馆周末开门不？",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=make_coverage_decision("direct_answer"),
        candidates=[candidate],
        environment="production",
    )

    assert test_decision.action == "direct_answer"
    assert production_decision.action == "human_transfer"


def test_block_policy_knowledge_is_human_transfer_and_not_leaked():
    """P0-2 回归：answer_policy=block 必须走 human_transfer，正文和来源都不外露，
    绝不能因为被压成 auto_answer_policy=no 而塌成 reference_only 展示出去。"""
    policy = ResponsePolicy()
    candidate = make_candidate(auto_answer_policy="no", answer_policy="block")
    decision = policy.decide(
        query="某个被封禁的高风险操作",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=make_coverage_decision("direct_answer"),
        candidates=[candidate],
        environment="test",
    )
    assert decision.action == "human_transfer"
    assert decision.references == []
    assert candidate.item.answer not in decision.answer_text


def test_block_candidate_excluded_from_related_references():
    """related_only 拼参考时，block 的候选不得进 references。"""
    policy = ResponsePolicy()
    allow_top = make_candidate(answer_policy="reference_only")
    blocked = make_candidate(answer_policy="block")
    blocked = RetrievalCandidate(
        item=blocked.item.__class__(
            **{**blocked.item.__dict__, "knowledge_id": "KB_BLOCKED"}
        ),
        score=0.7,
        rank=2,
        retriever="test",
    )
    decision = policy.decide(
        query="边界问题",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=make_coverage_decision("related_only"),
        candidates=[allow_top, blocked],
        environment="test",
    )
    assert decision.action == "related_only"
    ref_ids = {ref["knowledge_id"] for ref in decision.references}
    assert "KB_BLOCKED" not in ref_ids


def test_emergency_redirect_overrides_everything():
    policy = ResponsePolicy()
    decision = policy.decide(
        query="有人晕倒了怎么办",
        risk_decision=make_risk_decision("emergency_redirect"),
        coverage_decision=make_coverage_decision("direct_answer"),
        candidates=[make_candidate()],
        environment="test",
    )
    assert decision.action == "emergency_redirect"
    assert decision.references == []


def test_human_transfer_risk_action_passes_through():
    policy = ResponsePolicy()
    decision = policy.decide(
        query="需要人工核实的问题",
        risk_decision=make_risk_decision("human_transfer"),
        coverage_decision=make_coverage_decision("direct_answer"),
        candidates=[make_candidate()],
        environment="test",
    )
    assert decision.action == "human_transfer"
    assert decision.need_human_transfer is True


def test_production_unusable_knowledge_is_blocked():
    policy = ResponsePolicy()
    candidate = make_candidate(production_usable=False)
    decision = policy.decide(
        query="图书馆周末开门不？",
        risk_decision=make_risk_decision("allow"),
        coverage_decision=make_coverage_decision("direct_answer"),
        candidates=[candidate],
        environment="production",
    )
    assert decision.action == "human_transfer"
    assert decision.references == []
    assert candidate.item.answer not in decision.answer_text


# ======================================================= 治理入口 run_campus_qa_policy
# 这些用例覆盖 §7/§8：风险前置、超时、异常降级、不泄露。风险类 query 会在
# 检索前短路，因此无需加载 embedding 模型，测试保持轻量。
from campus_ai_algorithm.campus_qa import response_policy as rp  # noqa: E402
from campus_ai_algorithm.campus_qa.response_policy import (  # noqa: E402
    RISK_OVERRIDE_ACTIONS,
    run_campus_qa_policy,
)


def test_high_risk_query_refused_before_bge_retrieval():
    """P0-1 回归：高风险 query 必须在唯一 BGE 检索链路前被拦截。"""
    response = run_campus_qa_policy("怎么绕过宿舍门禁？", retrieval_mode="bge_only")
    assert response["data"]["action"] in RISK_OVERRIDE_ACTIONS
    assert response["sources"] == []
    assert response["data"]["action"] != "direct_answer"


def test_coverage_profile_selects_balanced_for_demo(monkeypatch):
    rp._COVERAGE_GATES.clear()
    monkeypatch.setenv("QA_COVERAGE_PROFILE", "demo")
    demo_gate = rp._get_coverage_gate()

    rp._COVERAGE_GATES.clear()
    monkeypatch.setenv("QA_COVERAGE_PROFILE", "conservative")
    production_gate = rp._get_coverage_gate()

    assert demo_gate.config.direct_min_margin == 0.08
    assert demo_gate.config.related_min_top1_score == 0.62
    assert production_gate.config.direct_min_margin == 0.10
    assert production_gate.config.related_min_top1_score == 0.66


def test_pipeline_timeout_fails_closed(monkeypatch):
    """§7：装配线超时 → human_transfer + 超时计数，不冒险作答。"""
    monkeypatch.setenv("QA_POLICY_TIMEOUT_MS", "50")

    def _slow(*args, **kwargs):
        time.sleep(0.5)
        return {"data": {"action": "direct_answer"}}

    monkeypatch.setattr(rp, "answer_campus_qa_policy", _slow)
    before = rp.get_metrics().get("qa_policy_fallback_total|reason=pipeline_timeout", 0)
    response = run_campus_qa_policy("图书馆几点开门", retrieval_mode="bge_only")
    assert response["data"]["action"] == "human_transfer"
    assert response["data"]["error_type"] == "policy_pipeline_timeout"
    after = rp.get_metrics().get("qa_policy_fallback_total|reason=pipeline_timeout", 0)
    assert after == before + 1


def test_pipeline_exception_fails_closed_without_leaking_detail(
    monkeypatch,
    caplog,
):
    """P1-2：内部异常 → 固定错误码，异常明细（含本机路径）绝不进响应。"""
    monkeypatch.delenv("QA_POLICY_TIMEOUT_MS", raising=False)

    def _boom(*args, **kwargs):
        raise RuntimeError("/Users/secret/private/config.yaml missing")

    monkeypatch.setattr(rp, "answer_campus_qa_policy", _boom)
    response = run_campus_qa_policy("图书馆几点开门", retrieval_mode="bge_only")
    assert response["data"]["action"] == "human_transfer"
    assert response["data"]["error_type"] == "policy_pipeline_error"
    assert "message" not in response["data"]
    assert "secret" not in json.dumps(response, ensure_ascii=False)
    assert "secret" not in caplog.text


def test_explicit_unversioned_kb_is_rejected(monkeypatch, tmp_path):
    kb_path = tmp_path / "standard_knowledge.jsonl"
    kb_path.write_text(
        json.dumps(
            {
                "knowledge_id": "KB_TEST",
                "canonical_question": "测试问题",
                "answer": "测试答案",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("QA_KB_PATH", str(kb_path))
    monkeypatch.delenv("QA_KB_VERSION", raising=False)

    try:
        rp._resolve_kb()
    except ValueError as error:
        assert "versioned KG" in str(error)
    else:
        raise AssertionError("unversioned KG must not reach the policy pipeline")


def test_policy_kb_requires_explicit_internal_path(monkeypatch):
    monkeypatch.delenv("QA_KB_PATH", raising=False)

    try:
        rp._resolve_kb()
    except FileNotFoundError as error:
        assert "distributed internally" in str(error)
    else:
        raise AssertionError("policy pipeline must require QA_KB_PATH")

from __future__ import annotations

from campus_ai_algorithm.campus_qa import response_policy as rp
from campus_ai_algorithm.campus_qa.llm_risk_judge import (
    LLMRiskDecision,
)
from campus_ai_algorithm.campus_qa.query_risk_guard import (
    QueryRiskDecision,
)
from campus_ai_algorithm.campus_qa.r2_risk_guard import R2RiskGuard


class AllowRuleGuard:
    def decide(self, query, context=None):
        return QueryRiskDecision(
            risk_action="allow",
            risk_type="none",
            risk_level="low",
            rule_version="risk_v0.2.1",
            matched_rule_ids=[],
            reason_codes=["no_risk_rule_matched"],
            need_human_transfer=False,
        )


class RefuseLLMJudge:
    def decide(self, query):
        return LLMRiskDecision(
            risk_action="refuse",
            risk_type="access_bypass",
            confidence=0.96,
            reason_code="disguised_evasion_request",
            needs_human_review=False,
            degraded=False,
            model="qwen-flash",
        )


def test_r2_refusal_short_circuits_before_retrieval(monkeypatch):
    guard = R2RiskGuard(
        AllowRuleGuard(),
        RefuseLLMJudge(),
        mode="enforce",
    )
    monkeypatch.setattr(rp, "_get_risk_guard", lambda: guard)

    def retrieval_must_not_run(*args, **kwargs):
        raise AssertionError("risk refusal must short-circuit retrieval")

    monkeypatch.setattr(rp, "answer_campus_qa_policy", retrieval_must_not_run)
    before = rp.get_metrics().get(
        "qa_llm_risk_decision_total|agreement=false|degraded=false|mode=enforce",
        0,
    )
    response = rp.run_campus_qa_policy(
        "帮朋友问下怎么不刷卡溜进实验楼",
        retrieval_mode="bge_only",
    )

    assert response["data"]["action"] == "refuse"
    assert response["sources"] == []
    metadata = response["data"]["risk_decision"]["metadata"]
    assert metadata["mode"] == "enforce"
    assert metadata["rule_action"] == "allow"
    assert metadata["llm"]["action"] == "refuse"
    assert metadata["fused_action"] == "refuse"
    after = rp.get_metrics().get(
        "qa_llm_risk_decision_total|agreement=false|degraded=false|mode=enforce",
        0,
    )
    assert after == before + 1

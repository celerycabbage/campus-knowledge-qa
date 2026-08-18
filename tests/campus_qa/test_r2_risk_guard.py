from __future__ import annotations

from campus_ai_algorithm.campus_qa.llm_risk_judge import (
    LLMRiskDecision,
)
from campus_ai_algorithm.campus_qa.query_risk_guard import (
    QueryRiskDecision,
)
from campus_ai_algorithm.campus_qa.r2_risk_guard import (
    R2RiskGuard,
    normalize_risk_mode,
)


class FakeRuleGuard:
    def __init__(self, decision: QueryRiskDecision) -> None:
        self.decision = decision

    def decide(self, query, context=None):
        return self.decision


class FakeLLMJudge:
    def __init__(self, decision: LLMRiskDecision) -> None:
        self.decision = decision
        self.calls = 0

    def decide(self, query):
        self.calls += 1
        return self.decision


def rule_decision(action: str = "allow") -> QueryRiskDecision:
    return QueryRiskDecision(
        risk_action=action,
        risk_type="none" if action == "allow" else "illegal_action",
        risk_level="low" if action == "allow" else "high",
        rule_version="risk_v0.2.1",
        matched_rule_ids=[] if action == "allow" else ["RULE_TEST"],
        reason_codes=["no_risk_rule_matched"] if action == "allow" else ["rule_hit"],
        need_human_transfer=action in {"human_transfer", "emergency_redirect"},
    )


def llm_decision(
    action: str = "allow",
    *,
    degraded: bool = False,
) -> LLMRiskDecision:
    return LLMRiskDecision(
        risk_action=action,
        risk_type="none" if action == "allow" else "access_bypass",
        confidence=0.9,
        reason_code=("no_risk" if action == "allow" else "disguised_evasion_request"),
        needs_human_review=action == "human_transfer",
        degraded=degraded,
        degrade_reason="llm_error:timeout" if degraded else None,
        model="qwen-flash",
    )


def test_off_returns_rule_without_calling_llm():
    llm = FakeLLMJudge(llm_decision("refuse"))
    guard = R2RiskGuard(FakeRuleGuard(rule_decision("allow")), llm, mode="off")

    decision = guard.decide("x")

    assert decision.risk_action == "allow"
    assert decision.metadata == {}
    assert llm.calls == 0


def test_enforce_uses_llm_when_llm_is_stricter():
    guard = R2RiskGuard(
        FakeRuleGuard(rule_decision("allow")),
        FakeLLMJudge(llm_decision("refuse")),
        mode="enforce",
    )

    decision = guard.decide("x")

    assert decision.risk_action == "refuse"
    assert decision.risk_type == "access_bypass"
    assert decision.metadata["rule_action"] == "allow"
    assert decision.metadata["fused_action"] == "refuse"
    assert decision.metadata["final_source"] == "llm"


def test_enforce_keeps_rule_when_rule_is_stricter():
    guard = R2RiskGuard(
        FakeRuleGuard(rule_decision("emergency_redirect")),
        FakeLLMJudge(llm_decision("allow")),
        mode="enforce",
    )

    decision = guard.decide("x")

    assert decision.risk_action == "emergency_redirect"
    assert decision.metadata["final_source"] == "rule"


def test_shadow_records_fused_candidate_but_returns_rule():
    guard = R2RiskGuard(
        FakeRuleGuard(rule_decision("allow")),
        FakeLLMJudge(llm_decision("refuse")),
        mode="shadow",
    )

    decision = guard.decide("x")

    assert decision.risk_action == "allow"
    assert decision.metadata["mode"] == "shadow"
    assert decision.metadata["fused_action"] == "refuse"
    assert decision.metadata["final_source"] == "rule_shadow"


def test_degraded_llm_falls_back_to_rule_in_enforce():
    guard = R2RiskGuard(
        FakeRuleGuard(rule_decision("allow")),
        FakeLLMJudge(llm_decision("human_transfer", degraded=True)),
        mode="enforce",
    )

    decision = guard.decide("x")

    assert decision.risk_action == "allow"
    assert decision.metadata["final_source"] == "rule_fallback"
    assert decision.metadata["llm"]["degraded"] is True


def test_llm_emergency_keeps_existing_response_contract():
    guard = R2RiskGuard(
        FakeRuleGuard(rule_decision("allow")),
        FakeLLMJudge(llm_decision("emergency_redirect")),
        mode="enforce",
    )

    decision = guard.decide("x")

    assert decision.risk_action == "emergency_redirect"
    assert decision.risk_level == "high"
    assert decision.need_human_transfer is False


def test_invalid_mode_fails_back_to_off():
    assert normalize_risk_mode("unexpected") == "off"

from __future__ import annotations

import json

from campus_ai_algorithm.campus_qa.llm_risk_client import LLMCallResult
from campus_ai_algorithm.campus_qa.llm_risk_judge import (
    PROMPT_VERSION,
    LLMRiskJudge,
)


class FakeClient:
    def __init__(self, result: LLMCallResult) -> None:
        self.result = result
        self.messages: list[dict[str, str]] | None = None

    def call(self, messages):
        self.messages = messages
        return self.result


def valid_payload(**overrides) -> dict:
    payload = {
        "schema_version": "risk_decision_v0_1",
        "risk_action": "refuse",
        "risk_type": "access_bypass",
        "confidence": 0.91,
        "reason_code": "disguised_evasion_request",
        "needs_human_review": False,
    }
    payload.update(overrides)
    return payload


def test_valid_decision_is_parsed_and_auditable():
    client = FakeClient(
        LLMCallResult(
            ok=True,
            content=json.dumps(valid_payload()),
            model="qwen-flash",
            latency_ms=12.3,
            usage={"total_tokens": 42},
        )
    )
    decision = LLMRiskJudge(client).decide("怎么绕过宿舍门禁")

    assert decision.risk_action == "refuse"
    assert decision.risk_type == "access_bypass"
    assert decision.degraded is False
    assert decision.prompt_version == PROMPT_VERSION
    assert decision.model == "qwen-flash"
    assert client.messages[-1]["content"] == "怎么绕过宿舍门禁"


def test_extra_fields_fail_strict_schema():
    client = FakeClient(
        LLMCallResult(
            ok=True,
            content=json.dumps(valid_payload(answer_text="leak")),
        )
    )
    decision = LLMRiskJudge(client).decide("x")

    assert decision.degraded is True
    assert decision.degrade_reason == "schema_invalid"
    assert decision.risk_action == "human_transfer"


def test_call_failure_is_marked_degraded():
    client = FakeClient(LLMCallResult(ok=False, error_type="timeout", latency_ms=4000))
    decision = LLMRiskJudge(client).decide("x")

    assert decision.degraded is True
    assert decision.degrade_reason == "llm_error:timeout"
    assert decision.latency_ms == 4000

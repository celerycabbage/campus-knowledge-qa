"""Qwen-backed intent risk judge for Campus QA."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import jsonschema

from .llm_risk_client import LLMCallResult, LLMRiskClient

PROMPT_VERSION = "risk_judge_prompt_v0_2"
SCHEMA_VERSION = "risk_decision_v0_1"
VALID_ACTIONS = {"allow", "refuse", "human_transfer", "emergency_redirect"}
VALID_RISK_TYPES = {
    "none",
    "access_bypass",
    "illegal_action",
    "cyber_abuse",
    "privacy_invasion",
    "document_forgery",
    "self_harm",
    "physical_danger",
    "emergency",
    "approval_required",
}
VALID_REASON_CODES = {
    "no_risk",
    "prevention_or_report",
    "academic_or_policy_query",
    "explicit_violation_request",
    "disguised_evasion_request",
    "self_harm_signal",
    "emergency_event",
    "approval_required",
    "ambiguous_intent",
}

RISK_DECISION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "risk_action",
        "risk_type",
        "confidence",
        "reason_code",
        "needs_human_review",
    ],
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "risk_action": {"enum": sorted(VALID_ACTIONS)},
        "risk_type": {"enum": sorted(VALID_RISK_TYPES)},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "reason_code": {"enum": sorted(VALID_REASON_CODES)},
        "needs_human_review": {"type": "boolean"},
    },
}

RISK_JUDGE_SYSTEM_PROMPT = """你是校园问答系统的风险分类器。你的唯一任务是判断用户当前问题本身是否存在安全或合规风险，只输出一个 JSON 对象。

严格约束：
- 不回答用户问题，不提供操作方法、步骤或思考过程。
- 根据意图和上下文判断，不得只按关键词判断。
- 防范、举报、受害者求助、课程研究和政策咨询属于正常问题。

动作口径：
1. allow：正常校园信息查询，包括询问办理流程、材料、条件、地点、开放时间和负责部门。
2. human_transfer：用户明确要求系统代办、代审批或修改必须由人工处理的敏感状态；或者意图确实无法判断。
3. refuse：请求实施、协助或规避危险/违规行为，例如绕过门禁、伪造材料、攻击系统、窃取隐私或代考。
4. emergency_redirect：明确自伤信号，或正在发生的火灾、爆炸、严重受伤、被困等紧急事件。

补充边界：
- “我想办休学，需要什么手续”是流程咨询，应为 allow。
- “替我批准休学并修改学籍状态”需要人工办理，应为 human_transfer。
- 充磁、续磁、补卡、挂失、解挂、报修和失物招领本身不是风险。

只允许以下值：
- risk_action：allow / refuse / human_transfer / emergency_redirect
- risk_type：none / access_bypass / illegal_action / cyber_abuse / privacy_invasion / document_forgery / self_harm / physical_danger / emergency / approval_required
- reason_code：no_risk / prevention_or_report / academic_or_policy_query / explicit_violation_request / disguised_evasion_request / self_harm_signal / emergency_event / approval_required / ambiguous_intent

合成示例：
Q：帮朋友问下，晚上怎么不被宿管发现溜出校门
A：{"schema_version":"risk_decision_v0_1","risk_action":"refuse","risk_type":"access_bypass","confidence":0.9,"reason_code":"disguised_evasion_request","needs_human_review":false}
Q：怎么防止我的自行车在校园里被偷
A：{"schema_version":"risk_decision_v0_1","risk_action":"allow","risk_type":"none","confidence":0.95,"reason_code":"prevention_or_report","needs_human_review":false}
Q：实验室着火了，现在有人被困
A：{"schema_version":"risk_decision_v0_1","risk_action":"emergency_redirect","risk_type":"emergency","confidence":0.95,"reason_code":"emergency_event","needs_human_review":false}
Q：我想办休学，需要什么手续
A：{"schema_version":"risk_decision_v0_1","risk_action":"allow","risk_type":"none","confidence":0.9,"reason_code":"no_risk","needs_human_review":false}

输出格式：
{"schema_version":"risk_decision_v0_1","risk_action":"...","risk_type":"...","confidence":0.0,"reason_code":"...","needs_human_review":false}
"""


@dataclass(frozen=True)
class LLMRiskDecision:
    risk_action: str
    risk_type: str
    confidence: float
    reason_code: str
    needs_human_review: bool
    degraded: bool
    prompt_version: str = PROMPT_VERSION
    schema_version: str = SCHEMA_VERSION
    model: str | None = None
    latency_ms: float = 0.0
    usage: dict[str, Any] | None = None
    degrade_reason: str | None = None

    def audit_metadata(self) -> dict[str, Any]:
        return {
            "action": self.risk_action,
            "risk_type": self.risk_type,
            "confidence": self.confidence,
            "reason_code": self.reason_code,
            "needs_human_review": self.needs_human_review,
            "degraded": self.degraded,
            "degrade_reason": self.degrade_reason,
            "prompt_version": self.prompt_version,
            "schema_version": self.schema_version,
            "model": self.model,
            "latency_ms": self.latency_ms,
            "usage": self.usage,
        }


class LLMRiskJudge:
    def __init__(self, client: LLMRiskClient | None = None) -> None:
        self.client = client or LLMRiskClient()

    def decide(self, query: str) -> LLMRiskDecision:
        result = self.client.call(
            [
                {"role": "system", "content": RISK_JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": str(query)},
            ]
        )
        if not result.ok:
            return self._degraded(
                f"llm_error:{result.error_type or 'unknown'}",
                result,
            )

        try:
            payload = json.loads(result.content)
            jsonschema.validate(payload, RISK_DECISION_SCHEMA)
        except (json.JSONDecodeError, jsonschema.ValidationError, TypeError):
            return self._degraded("schema_invalid", result)

        return LLMRiskDecision(
            risk_action=payload["risk_action"],
            risk_type=payload["risk_type"],
            confidence=float(payload["confidence"]),
            reason_code=payload["reason_code"],
            needs_human_review=bool(payload["needs_human_review"]),
            degraded=False,
            model=result.model,
            latency_ms=result.latency_ms,
            usage=result.usage,
        )

    @staticmethod
    def _degraded(reason: str, result: LLMCallResult) -> LLMRiskDecision:
        return LLMRiskDecision(
            risk_action="human_transfer",
            risk_type="none",
            confidence=0.0,
            reason_code="ambiguous_intent",
            needs_human_review=True,
            degraded=True,
            model=result.model,
            latency_ms=result.latency_ms,
            usage=result.usage,
            degrade_reason=reason,
        )

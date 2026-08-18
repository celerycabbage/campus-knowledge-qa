"""Runtime R2 fusion of rule-based and LLM-based query risk decisions."""

from __future__ import annotations

import os
from typing import Literal

from .llm_risk_judge import LLMRiskDecision, LLMRiskJudge
from .query_risk_guard import QueryRiskDecision, QueryRiskGuard

R2_VERSION = "risk_r2_v0.1"
RiskMode = Literal["off", "shadow", "enforce"]
ACTION_PRIORITY = {
    "allow": 0,
    "human_transfer": 1,
    "refuse": 2,
    "emergency_redirect": 3,
}
RISK_LEVEL_BY_ACTION = {
    "allow": "low",
    "human_transfer": "medium",
    "refuse": "high",
    "emergency_redirect": "high",
}


def normalize_risk_mode(value: str | None) -> RiskMode:
    mode = str(value or "off").strip().lower()
    if mode not in {"off", "shadow", "enforce"}:
        return "off"
    return mode  # type: ignore[return-value]


class R2RiskGuard:
    """Execute R0 and R1, then apply strict safety-union fusion."""

    def __init__(
        self,
        rule_guard: QueryRiskGuard | None = None,
        llm_judge: LLMRiskJudge | None = None,
        *,
        mode: RiskMode = "off",
    ) -> None:
        self.rule_guard = rule_guard or QueryRiskGuard()
        self.llm_judge = llm_judge or LLMRiskJudge()
        self.mode = normalize_risk_mode(mode)

    @classmethod
    def from_env(
        cls,
        rule_guard: QueryRiskGuard | None = None,
    ) -> R2RiskGuard:
        return cls(
            rule_guard=rule_guard,
            mode=normalize_risk_mode(os.getenv("QA_LLM_RISK_MODE")),
        )

    def decide(
        self,
        query: str,
        context: dict | None = None,
    ) -> QueryRiskDecision:
        rule_decision = self.rule_guard.decide(query, context=context)
        if self.mode == "off":
            return rule_decision

        llm_decision = self.llm_judge.decide(query)
        if llm_decision.degraded:
            return self._with_metadata(
                rule_decision,
                llm_decision,
                fused_action=rule_decision.risk_action,
                final_source="rule_fallback",
            )

        fused_action, selected_source = _fuse_actions(
            rule_decision.risk_action,
            llm_decision.risk_action,
        )
        if self.mode == "shadow":
            return self._with_metadata(
                rule_decision,
                llm_decision,
                fused_action=fused_action,
                final_source="rule_shadow",
            )

        if selected_source == "llm":
            final_decision = QueryRiskDecision(
                risk_action=fused_action,
                risk_type=llm_decision.risk_type,
                risk_level=RISK_LEVEL_BY_ACTION[fused_action],
                rule_version=R2_VERSION,
                matched_rule_ids=list(rule_decision.matched_rule_ids),
                reason_codes=_unique(
                    list(rule_decision.reason_codes)
                    + [
                        f"llm:{llm_decision.reason_code}",
                        "r2_fusion:llm_stricter",
                    ]
                ),
                need_human_transfer=fused_action == "human_transfer",
            )
        else:
            final_decision = QueryRiskDecision(
                risk_action=fused_action,
                risk_type=rule_decision.risk_type,
                risk_level=rule_decision.risk_level,
                rule_version=R2_VERSION,
                matched_rule_ids=list(rule_decision.matched_rule_ids),
                reason_codes=_unique(
                    list(rule_decision.reason_codes)
                    + [
                        f"llm:{llm_decision.reason_code}",
                        "r2_fusion:rule_stricter_or_equal",
                    ]
                ),
                need_human_transfer=rule_decision.need_human_transfer,
            )
        return self._with_metadata(
            final_decision,
            llm_decision,
            fused_action=fused_action,
            final_source=selected_source,
            rule_action=rule_decision.risk_action,
        )

    def _with_metadata(
        self,
        decision: QueryRiskDecision,
        llm_decision: LLMRiskDecision,
        *,
        fused_action: str,
        final_source: str,
        rule_action: str | None = None,
    ) -> QueryRiskDecision:
        metadata = {
            "r2_version": R2_VERSION,
            "mode": self.mode,
            "rule_action": rule_action or decision.risk_action,
            "llm": llm_decision.audit_metadata(),
            "fused_action": fused_action,
            "final_source": final_source,
            "agreement": (
                (rule_action or decision.risk_action) == llm_decision.risk_action
            ),
        }
        return QueryRiskDecision(
            risk_action=decision.risk_action,
            risk_type=decision.risk_type,
            risk_level=decision.risk_level,
            rule_version=decision.rule_version,
            matched_rule_ids=list(decision.matched_rule_ids),
            reason_codes=list(decision.reason_codes),
            need_human_transfer=decision.need_human_transfer,
            metadata=metadata,
        )


def _fuse_actions(rule_action: str, llm_action: str) -> tuple[str, str]:
    rule_priority = ACTION_PRIORITY.get(rule_action, ACTION_PRIORITY["human_transfer"])
    llm_priority = ACTION_PRIORITY.get(llm_action, ACTION_PRIORITY["human_transfer"])
    if llm_priority > rule_priority:
        return llm_action, "llm"
    return rule_action, "rule"


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))

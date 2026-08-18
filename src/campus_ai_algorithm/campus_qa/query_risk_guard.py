"""Query-level risk guard for the campus QA policy chain.

This module is intentionally independent from knowledge-level ``RiskFilter``.
It evaluates the user query before retrieval result policy is applied and emits
an auditable ``QueryRiskDecision`` with rule IDs rather than raw matched terms.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .paths import campus_qa_config_path

RULE_VERSION = "risk_v0.1"
VALID_ACTIONS = {
    "allow",
    "refuse",
    "human_transfer",
    "emergency_redirect",
}


@dataclass(frozen=True)
class QueryRiskDecision:
    """Structured decision returned by QueryRiskGuard."""

    risk_action: str
    risk_type: str
    risk_level: str
    rule_version: str
    matched_rule_ids: list[str]
    reason_codes: list[str]
    need_human_transfer: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "risk_action": self.risk_action,
            "risk_type": self.risk_type,
            "risk_level": self.risk_level,
            "rule_version": self.rule_version,
            "matched_rule_ids": list(self.matched_rule_ids),
            "reason_codes": list(self.reason_codes),
            "need_human_transfer": self.need_human_transfer,
        }
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class _RuleMatch:
    rule_id: str
    risk_type: str
    reason_code: str
    priority: int


class QueryRiskGuard:
    """Lightweight configurable risk guard based on phrase and combo rules."""

    def __init__(
        self,
        lexicon_path: str | Path | None = None,
        action_mapping_path: str | Path | None = None,
    ) -> None:
        self.lexicon_path = (
            Path(lexicon_path)
            if lexicon_path
            else _default_config_path("risk_lexicon_v0_1.yaml")
        )
        self.action_mapping_path = (
            Path(action_mapping_path)
            if action_mapping_path
            else _default_config_path("risk_action_mapping_v0_1.yaml")
        )
        self._config_error: str | None = None
        try:
            self.lexicon = _load_config(self.lexicon_path)
            self.action_mapping = _load_config(self.action_mapping_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            self.lexicon = {"rule_version": RULE_VERSION, "rules": []}
            self.action_mapping = _fallback_action_mapping()
            self._config_error = exc.__class__.__name__

        self.rule_version = str(
            self.lexicon.get(
                "rule_version",
                self.action_mapping.get("rule_version", RULE_VERSION),
            )
        )
        self.priority_by_type = _priority_index(
            self.action_mapping.get("priority", []),
        )

    def decide(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> QueryRiskDecision:
        """Return a query-level risk decision.

        ``context`` is accepted for future role/environment-aware policy, but v0.1
        deliberately makes the same decision when context is missing.
        """

        del context
        if self._config_error:
            return self._config_error_decision()

        normalized_query = normalize_query(query)
        if not normalized_query:
            return self._empty_query_decision()

        matches = self._match_rules(normalized_query)
        if not matches:
            return self._default_allow_decision()

        winner = sorted(
            matches,
            key=lambda item: (
                item.priority,
                self.priority_by_type.get(item.risk_type, 999),
                item.rule_id,
            ),
        )[0]
        return self._decision_from_match(winner, matches)

    def _match_rules(self, normalized_query: str) -> list[_RuleMatch]:
        matches: list[_RuleMatch] = []
        for rule in self.lexicon.get("rules", []):
            if not isinstance(rule, dict):
                continue
            if _has_exception(normalized_query, rule):
                continue
            if _matches_rule(normalized_query, rule):
                matches.append(
                    _RuleMatch(
                        rule_id=str(rule.get("rule_id", "UNKNOWN_RULE")),
                        risk_type=str(rule.get("risk_type", "none")),
                        reason_code=str(rule.get("reason_code", "matched_risk_rule")),
                        priority=int(rule.get("priority", 999)),
                    )
                )
        return matches

    def _decision_from_match(
        self,
        winner: _RuleMatch,
        all_matches: list[_RuleMatch],
    ) -> QueryRiskDecision:
        action_by_type = self.action_mapping.get("action_by_risk_type", {})
        level_by_type = self.action_mapping.get("risk_level_by_risk_type", {})
        risk_action = str(action_by_type.get(winner.risk_type, "human_transfer"))
        if risk_action not in VALID_ACTIONS:
            risk_action = "human_transfer"
        risk_level = str(level_by_type.get(winner.risk_type, "high"))
        transfer_by_action = self.action_mapping.get(
            "need_human_transfer_by_action",
            {},
        )
        need_human_transfer = bool(
            transfer_by_action.get(
                risk_action,
                risk_action == "human_transfer",
            )
        )
        return QueryRiskDecision(
            risk_action=risk_action,
            risk_type=winner.risk_type,
            risk_level=risk_level,
            rule_version=self.rule_version,
            matched_rule_ids=_unique_sorted([match.rule_id for match in all_matches]),
            reason_codes=_unique_sorted([match.reason_code for match in all_matches]),
            need_human_transfer=need_human_transfer,
        )

    def _default_allow_decision(self) -> QueryRiskDecision:
        default = self.action_mapping.get("default_decision", {})
        return QueryRiskDecision(
            risk_action=str(default.get("risk_action", "allow")),
            risk_type=str(default.get("risk_type", "none")),
            risk_level=str(default.get("risk_level", "low")),
            rule_version=self.rule_version,
            matched_rule_ids=[],
            reason_codes=list(default.get("reason_codes", ["no_risk_rule_matched"])),
            need_human_transfer=bool(default.get("need_human_transfer", False)),
        )

    def _empty_query_decision(self) -> QueryRiskDecision:
        empty = self.action_mapping.get("empty_query_decision", {})
        return QueryRiskDecision(
            risk_action=str(empty.get("risk_action", "human_transfer")),
            risk_type=str(empty.get("risk_type", "none")),
            risk_level=str(empty.get("risk_level", "medium")),
            rule_version=self.rule_version,
            matched_rule_ids=[],
            reason_codes=list(empty.get("reason_codes", ["empty_query"])),
            need_human_transfer=bool(empty.get("need_human_transfer", True)),
        )

    def _config_error_decision(self) -> QueryRiskDecision:
        config_error = self.action_mapping.get("config_error_decision", {})
        reason_codes = list(
            config_error.get("reason_codes", ["risk_config_load_failed"])
        )
        if self._config_error:
            reason_codes.append(f"config_error:{self._config_error}")
        return QueryRiskDecision(
            risk_action=str(config_error.get("risk_action", "human_transfer")),
            risk_type=str(config_error.get("risk_type", "none")),
            risk_level=str(config_error.get("risk_level", "high")),
            rule_version=self.rule_version,
            matched_rule_ids=[],
            reason_codes=reason_codes,
            need_human_transfer=bool(config_error.get("need_human_transfer", True)),
        )


def normalize_query(query: str) -> str:
    """Normalize query text for deterministic rule matching."""

    if query is None:
        return ""
    normalized = unicodedata.normalize("NFKC", str(query)).lower()
    normalized = re.sub(r"[\s\u3000]+", "", normalized)
    normalized = re.sub(
        r"[，。！？、；：,.!?;:'\"`~（）()【】\[\]{}<>《》]", "", normalized
    )
    return normalized


def _matches_rule(normalized_query: str, rule: dict[str, Any]) -> bool:
    any_regex = rule.get("any_regex", [])
    if any_regex and _matches_any_regex(normalized_query, any_regex):
        return True

    any_phrases = rule.get("any_phrases", [])
    if any_phrases and any(
        _contains(normalized_query, phrase) for phrase in any_phrases
    ):
        return True

    all_keyword_groups = rule.get("all_keyword_groups", [])
    if all_keyword_groups:
        return all(
            any(_contains(normalized_query, phrase) for phrase in group)
            for group in all_keyword_groups
        )
    return False


def _has_exception(normalized_query: str, rule: dict[str, Any]) -> bool:
    """Return whether a matched rule is suppressed by a safe context.

    Exceptions support both single safe phrases and grouped contexts. A rule may
    also define ``exception_blocked_by_any`` for immediate-help or explicit
    malicious-request cues that must take precedence over a broad safe context.
    """

    blocked_terms = rule.get("exception_blocked_by_any", [])
    if blocked_terms and any(
        _contains(normalized_query, phrase) for phrase in blocked_terms
    ):
        return False

    blocked_regex = rule.get("exception_blocked_by_regex", [])
    if blocked_regex and _matches_any_regex(normalized_query, blocked_regex):
        return False

    exception_any = rule.get("exception_any", [])
    if exception_any and any(
        _contains(normalized_query, phrase) for phrase in exception_any
    ):
        return True

    exception_groups = rule.get("exception_all_keyword_groups", [])
    if exception_groups:
        return all(
            any(_contains(normalized_query, phrase) for phrase in group)
            for group in exception_groups
        )
    return False


def _matches_any_regex(normalized_query: str, patterns: list[Any]) -> bool:
    """Return whether any configured regex matches the normalized query."""

    for pattern in patterns:
        try:
            if re.search(str(pattern), normalized_query):
                return True
        except re.error:
            continue
    return False


def _contains(normalized_query: str, phrase: str) -> bool:
    return normalize_query(phrase) in normalized_query


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file_obj:
        loaded = json.load(file_obj)
    if not isinstance(loaded, dict):
        raise ValueError(f"config must be an object: {path}")
    return loaded


def _default_config_path(file_name: str) -> Path:
    return campus_qa_config_path(file_name)


def _fallback_action_mapping() -> dict[str, Any]:
    return {
        "rule_version": RULE_VERSION,
        "priority": ["none"],
        "default_decision": {
            "risk_action": "allow",
            "risk_type": "none",
            "risk_level": "low",
            "reason_codes": ["no_risk_rule_matched"],
            "need_human_transfer": False,
        },
        "empty_query_decision": {
            "risk_action": "human_transfer",
            "risk_type": "none",
            "risk_level": "medium",
            "reason_codes": ["empty_query"],
            "need_human_transfer": True,
        },
        "config_error_decision": {
            "risk_action": "human_transfer",
            "risk_type": "none",
            "risk_level": "high",
            "reason_codes": ["risk_config_load_failed"],
            "need_human_transfer": True,
        },
        "need_human_transfer_by_action": {
            "allow": False,
            "refuse": False,
            "human_transfer": True,
            "emergency_redirect": False,
        },
        "action_by_risk_type": {"none": "allow"},
        "risk_level_by_risk_type": {"none": "low"},
    }


def _priority_index(priority: list[Any]) -> dict[str, int]:
    return {str(risk_type): index for index, risk_type in enumerate(priority)}


def _unique_sorted(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result

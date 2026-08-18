"""Policy sidecar support for campus QA knowledge records."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

SOURCE_STATUSES = {"unknown", "verified", "unverified", "official", "synthetic"}
ANSWER_POLICIES = {
    "allow",
    "test_allow",
    "reference_only",
    "related_only",
    "human_transfer",
    "no_answer",
    "block",
    "fail_closed",
}
RISK_LEVELS = {"low", "medium", "high"}


@dataclass(frozen=True)
class PolicyKey:
    kb_version: str
    knowledge_id: str

    @classmethod
    def from_parts(cls, kb_version: str, knowledge_id: str) -> PolicyKey:
        return cls(kb_version=str(kb_version), knowledge_id=str(knowledge_id))


@dataclass(frozen=True)
class KnowledgePolicy:
    kb_version: str
    knowledge_id: str
    source_status: str = "unknown"
    source_reference: str = ""
    officially_verified: bool = False
    answer_environment: str = "test"
    answer_policy: str = "reference_only"
    knowledge_risk_level: str = "medium"
    valid_from: str | None = None
    valid_to: str | None = None
    policy_reason_codes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def key(self) -> PolicyKey:
        return PolicyKey.from_parts(self.kb_version, self.knowledge_id)

    @property
    def allows_direct_answer(self) -> bool:
        return (
            self.answer_policy == "allow" and self.officially_verified
        ) or self.answer_policy == "test_allow"


def normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"true", "yes", "y", "1", "是"}


def normalize_risk_level(value: Any) -> str:
    text = str(value or "").strip().lower()
    mapping = {"低": "low", "中": "medium", "高": "high"}
    text = mapping.get(text, text)
    return text if text in RISK_LEVELS else "medium"


def normalize_answer_policy(value: Any) -> tuple[str, list[str]]:
    text = str(value or "").strip().lower()
    mapping = {
        "yes": "allow",
        "true": "allow",
        "1": "allow",
        "是": "allow",
        "no": "no_answer",
        "false": "no_answer",
        "0": "no_answer",
        "否": "no_answer",
        "test_only": "test_allow",
    }
    policy = mapping.get(text, text)
    if policy in ANSWER_POLICIES:
        return policy, []
    return "reference_only", ["unsupported_answer_policy"]


def parse_date(value: str | None) -> date | None:
    if not value:
        return None
    return date.fromisoformat(value)


def is_expired(policy: KnowledgePolicy, today: date | None = None) -> bool:
    today = today or date.today()
    valid_from = parse_date(policy.valid_from)
    valid_to = parse_date(policy.valid_to)
    if valid_from and today < valid_from:
        return True
    if valid_to and today > valid_to:
        return True
    return False


def policy_from_raw(raw: dict[str, Any]) -> KnowledgePolicy:
    reason_codes: list[str] = []
    source_status = str(raw.get("source_status") or "unknown").strip().lower()
    if source_status not in SOURCE_STATUSES:
        source_status = "unknown"
        reason_codes.append("source_unknown")
    elif source_status == "unknown":
        reason_codes.append("source_unknown")

    answer_policy, policy_reasons = normalize_answer_policy(raw.get("answer_policy"))
    reason_codes.extend(policy_reasons)

    if not raw.get("knowledge_id"):
        reason_codes.append("missing_knowledge_id")
    if not raw.get("kb_version"):
        reason_codes.append("sidecar_version_mismatch")

    return KnowledgePolicy(
        kb_version=str(raw.get("kb_version") or ""),
        knowledge_id=str(raw.get("knowledge_id") or ""),
        source_status=source_status,
        source_reference=str(
            raw.get("source_reference") or raw.get("source") or raw.get("来源") or ""
        ).strip(),
        officially_verified=normalize_bool(raw.get("officially_verified")),
        answer_environment=str(raw.get("answer_environment") or "test").strip().lower(),
        answer_policy=answer_policy,
        knowledge_risk_level=normalize_risk_level(raw.get("knowledge_risk_level")),
        valid_from=raw.get("valid_from"),
        valid_to=raw.get("valid_to"),
        policy_reason_codes=tuple(reason_codes),
    )


def load_policy_sidecar(path: Path) -> dict[PolicyKey, KnowledgePolicy]:
    policies: dict[PolicyKey, KnowledgePolicy] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid policy sidecar JSONL at {path}:{line_no}: {exc}"
                ) from exc
            policy = policy_from_raw(raw)
            if not policy.kb_version or not policy.knowledge_id:
                continue
            if policy.key in policies:
                raise ValueError(
                    "duplicate_versioned_id in policy sidecar: "
                    f"{policy.kb_version}/{policy.knowledge_id}"
                )
            policies[policy.key] = policy
    return policies


def default_policy(
    *,
    kb_version: str,
    knowledge_id: str,
    environment: str,
) -> KnowledgePolicy:
    if environment == "production":
        return KnowledgePolicy(
            kb_version=kb_version,
            knowledge_id=knowledge_id,
            source_status="unknown",
            source_reference="",
            officially_verified=False,
            answer_environment=environment,
            answer_policy="fail_closed",
            knowledge_risk_level="medium",
            policy_reason_codes=(
                "sidecar_missing",
                "source_unknown",
                "sidecar_default_fail_closed",
            ),
        )
    return KnowledgePolicy(
        kb_version=kb_version,
        knowledge_id=knowledge_id,
        source_status="unknown",
        source_reference="",
        officially_verified=False,
        answer_environment=environment,
        answer_policy="reference_only",
        knowledge_risk_level="medium",
        policy_reason_codes=(
            "sidecar_missing",
            "source_unknown",
            "sidecar_default_reference_only",
        ),
    )


def resolve_policy_for_environment(
    policy: KnowledgePolicy,
    *,
    environment: str,
    today: date | None = None,
) -> KnowledgePolicy:
    reason_codes = list(policy.policy_reason_codes)
    answer_policy = policy.answer_policy

    if is_expired(policy, today=today):
        reason_codes.append("policy_expired")
        answer_policy = "block" if environment == "production" else "reference_only"

    if answer_policy == "allow" and not policy.officially_verified:
        reason_codes.append("unverified_allow")
        answer_policy = "fail_closed"

    if answer_policy == "test_allow" and environment != "test":
        reason_codes.append("test_allow_outside_test")
        answer_policy = "fail_closed"

    if policy.source_status == "unknown" and "source_unknown" not in reason_codes:
        reason_codes.append("source_unknown")

    if environment == "production" and answer_policy == "reference_only":
        reason_codes.append("production_reference_only_fail_closed")
        answer_policy = "fail_closed"

    if policy.answer_environment != environment:
        reason_codes.append("environment_mismatch")
        answer_policy = "fail_closed"

    return KnowledgePolicy(
        kb_version=policy.kb_version,
        knowledge_id=policy.knowledge_id,
        source_status=policy.source_status,
        source_reference=policy.source_reference,
        officially_verified=policy.officially_verified,
        answer_environment=environment,
        answer_policy=answer_policy,
        knowledge_risk_level=policy.knowledge_risk_level,
        valid_from=policy.valid_from,
        valid_to=policy.valid_to,
        policy_reason_codes=tuple(dict.fromkeys(reason_codes)),
    )

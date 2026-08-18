"""KG adapter for the latest private Campus QA knowledge base."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .knowledge_policy import (
    KnowledgePolicy,
    PolicyKey,
    default_policy,
    load_policy_sidecar,
    resolve_policy_for_environment,
)
from .schemas import KnowledgeItem

FIELD_ALIASES = {
    "knowledge_id": ["knowledge_id", "id", "doc_id"],
    "raw_question": ["raw_question", "原始问题", "用户问法"],
    "canonical_question": ["canonical_question", "标准问题", "question"],
    "category": ["category", "一级分类", "分类"],
    "subcategory": ["subcategory", "secondary_category", "二级分类"],
    "answer": ["answer", "标准答案", "标准回答"],
    "retrieval_text": ["retrieval_text", "检索文本", "content", "text"],
    "source_reference": ["source_reference", "source", "来源", "模拟来源"],
    "is_virtual": ["is_virtual", "是否虚拟数据", "virtual"],
}

REQUIRED_FIELDS = ("knowledge_id", "canonical_question", "answer")


@dataclass(frozen=True)
class KnowledgeRecord:
    kb_version: str
    knowledge_id: str
    raw_question: str
    canonical_question: str
    category: str
    subcategory: str
    answer: str
    retrieval_text: str
    source_status: str
    source_reference: str
    is_virtual: bool
    officially_verified: bool
    answer_environment: str
    answer_policy: str
    knowledge_risk_level: str
    policy_reason_codes: tuple[str, ...] = field(default_factory=tuple)
    source_row_number: int | None = None

    def to_knowledge_item(self) -> KnowledgeItem:
        return KnowledgeItem(
            knowledge_id=self.knowledge_id,
            raw_question=self.raw_question,
            canonical_question=self.canonical_question,
            category=self.category,
            answer=self.answer,
            source=self.source_reference,
            is_virtual=self.is_virtual,
            production_usable=(
                self.answer_environment == "production"
                and self.answer_policy == "allow"
                and self.officially_verified
            ),
            risk_level=self.knowledge_risk_level,
            auto_answer_policy="yes" if self.answer_policy == "allow" else "no",
            retrieval_text=self.retrieval_text,
            answer_policy=self.answer_policy,
            source_status=self.source_status,
            officially_verified=self.officially_verified,
            answer_environment=self.answer_environment,
            knowledge_risk_level=self.knowledge_risk_level,
            policy_reason_codes=self.policy_reason_codes,
        )


@dataclass(frozen=True)
class KGAdapterAudit:
    raw_row_count: int
    parse_success_count: int
    required_field_complete_count: int
    unique_key_count: int
    policy_join_count: int
    duplicate_versioned_id_count: int
    duplicate_question_count: int
    expired_policy_count: int
    production_allow_count: int
    reason_code_counts: dict[str, int]
    answer_policy_counts: dict[str, int]
    source_status_counts: dict[str, int]

    @property
    def parse_success_rate(self) -> float:
        return (
            self.parse_success_count / self.raw_row_count if self.raw_row_count else 0.0
        )

    @property
    def required_field_completeness(self) -> float:
        if not self.parse_success_count:
            return 0.0
        return self.required_field_complete_count / self.parse_success_count

    @property
    def unique_key_rate(self) -> float:
        if not self.parse_success_count:
            return 0.0
        return self.unique_key_count / self.parse_success_count

    @property
    def policy_join_coverage(self) -> float:
        if not self.parse_success_count:
            return 0.0
        return self.policy_join_count / self.parse_success_count


@dataclass(frozen=True)
class KGAdapterResult:
    records: list[KnowledgeRecord]
    audit: KGAdapterAudit

    def to_knowledge_items(self) -> list[KnowledgeItem]:
        return [record.to_knowledge_item() for record in self.records]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid KG JSONL at {path}:{line_no}: {exc}"
                ) from exc
            if not isinstance(raw, dict):
                raise ValueError(
                    f"Invalid KG row at {path}:{line_no}: row must be object"
                )
            raw.setdefault("_source_row_number", line_no)
            records.append(raw)
    return records


def value_by_alias(raw: dict[str, Any], canonical_field: str) -> str:
    for alias in FIELD_ALIASES[canonical_field]:
        value = raw.get(alias)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def bool_by_alias(raw: dict[str, Any], canonical_field: str, default: bool) -> bool:
    for alias in FIELD_ALIASES[canonical_field]:
        value = raw.get(alias)
        if value is None or str(value).strip() == "":
            continue
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in {"true", "yes", "y", "1", "是"}:
            return True
        if text in {"false", "no", "n", "0", "否"}:
            return False
    return default


def build_retrieval_text(
    *,
    category: str,
    subcategory: str,
    raw_question: str,
    canonical_question: str,
    answer: str,
) -> str:
    return "\n".join(
        part
        for part in [
            f"一级分类：{category}" if category else "",
            f"二级分类：{subcategory}" if subcategory else "",
            f"原始问题：{raw_question}" if raw_question else "",
            f"标准问题：{canonical_question}" if canonical_question else "",
            f"标准答案：{answer}" if answer else "",
        ]
        if part
    )


def adapt_raw_record(
    raw: dict[str, Any],
    *,
    kb_version: str,
    policy: KnowledgePolicy,
) -> KnowledgeRecord:
    knowledge_id = value_by_alias(raw, "knowledge_id")
    raw_question = value_by_alias(raw, "raw_question")
    canonical_question = value_by_alias(raw, "canonical_question")
    category = value_by_alias(raw, "category")
    subcategory = value_by_alias(raw, "subcategory")
    answer = value_by_alias(raw, "answer")
    source_reference = (
        value_by_alias(raw, "source_reference") or policy.source_reference
    )
    is_virtual = bool_by_alias(raw, "is_virtual", default=False)
    retrieval_text = value_by_alias(raw, "retrieval_text") or build_retrieval_text(
        category=category,
        subcategory=subcategory,
        raw_question=raw_question,
        canonical_question=canonical_question,
        answer=answer,
    )
    return KnowledgeRecord(
        kb_version=kb_version,
        knowledge_id=knowledge_id,
        raw_question=raw_question or canonical_question,
        canonical_question=canonical_question,
        category=category,
        subcategory=subcategory,
        answer=answer,
        retrieval_text=retrieval_text,
        source_status=policy.source_status,
        source_reference=source_reference,
        is_virtual=is_virtual,
        officially_verified=policy.officially_verified,
        answer_environment=policy.answer_environment,
        answer_policy=policy.answer_policy,
        knowledge_risk_level=policy.knowledge_risk_level,
        policy_reason_codes=policy.policy_reason_codes,
        source_row_number=raw.get("_source_row_number"),
    )


def load_knowledge_records(
    kg_path: Path,
    *,
    kb_version: str,
    sidecar_path: Path | None = None,
    environment: str = "test",
) -> KGAdapterResult:
    raw_rows = load_jsonl(kg_path)
    sidecar = load_policy_sidecar(sidecar_path) if sidecar_path else {}

    records: list[KnowledgeRecord] = []
    keys: list[PolicyKey] = []
    questions: list[str] = []
    reason_codes: Counter[str] = Counter()
    answer_policies: Counter[str] = Counter()
    source_statuses: Counter[str] = Counter()
    policy_join_count = 0
    expired_policy_count = 0
    required_field_complete_count = 0

    for raw in raw_rows:
        knowledge_id = value_by_alias(raw, "knowledge_id")
        key = PolicyKey.from_parts(kb_version, knowledge_id)
        raw_policy = sidecar.get(key)
        if raw_policy is None:
            policy = default_policy(
                kb_version=kb_version,
                knowledge_id=knowledge_id,
                environment=environment,
            )
        else:
            policy_join_count += 1
            resolved = resolve_policy_for_environment(
                raw_policy,
                environment=environment,
            )
            if "policy_expired" in resolved.policy_reason_codes:
                expired_policy_count += 1
            policy = resolved

        record = adapt_raw_record(raw, kb_version=kb_version, policy=policy)
        missing_fields = [
            field for field in REQUIRED_FIELDS if not getattr(record, field)
        ]
        if missing_fields:
            extra_reasons = tuple(f"missing_{field}" for field in missing_fields)
            record = KnowledgeRecord(
                kb_version=record.kb_version,
                knowledge_id=record.knowledge_id,
                raw_question=record.raw_question,
                canonical_question=record.canonical_question,
                category=record.category,
                subcategory=record.subcategory,
                answer=record.answer,
                retrieval_text=record.retrieval_text,
                source_status=record.source_status,
                source_reference=record.source_reference,
                is_virtual=record.is_virtual,
                officially_verified=record.officially_verified,
                answer_environment=record.answer_environment,
                answer_policy="fail_closed",
                knowledge_risk_level=record.knowledge_risk_level,
                policy_reason_codes=tuple(
                    dict.fromkeys(
                        (
                            *record.policy_reason_codes,
                            "missing_required_field",
                            *extra_reasons,
                            "required_field_fail_closed",
                        )
                    )
                ),
                source_row_number=record.source_row_number,
            )
        else:
            required_field_complete_count += 1

        records.append(record)
        keys.append(key)
        questions.append(record.canonical_question)
        reason_codes.update(record.policy_reason_codes)
        answer_policies[record.answer_policy] += 1
        source_statuses[record.source_status] += 1

    key_counts = Counter(keys)
    question_counts = Counter(question for question in questions if question)
    audit = KGAdapterAudit(
        raw_row_count=len(raw_rows),
        parse_success_count=len(records),
        required_field_complete_count=required_field_complete_count,
        unique_key_count=sum(1 for count in key_counts.values() if count == 1),
        policy_join_count=policy_join_count,
        duplicate_versioned_id_count=sum(
            1 for count in key_counts.values() if count > 1
        ),
        duplicate_question_count=sum(
            1 for count in question_counts.values() if count > 1
        ),
        expired_policy_count=expired_policy_count,
        production_allow_count=sum(
            1
            for record in records
            if record.answer_environment == "production"
            and record.answer_policy == "allow"
        ),
        reason_code_counts=dict(reason_codes),
        answer_policy_counts=dict(answer_policies),
        source_status_counts=dict(source_statuses),
    )
    return KGAdapterResult(records=records, audit=audit)

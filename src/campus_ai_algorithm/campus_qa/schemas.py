"""Schemas for the campus QA PoC."""

from __future__ import annotations

from dataclasses import dataclass, field

REQUIRED_RESPONSE_KEYS = {
    "intent",
    "answer_text",
    "confidence",
    "data",
    "sources",
    "actions",
    "need_user_confirmation",
    "need_human_transfer",
    "risk_level",
    "debug_trace_id",
}


@dataclass(frozen=True)
class KnowledgeItem:
    knowledge_id: str
    raw_question: str
    canonical_question: str
    category: str
    answer: str
    source: str
    is_virtual: bool
    production_usable: bool
    risk_level: str
    auto_answer_policy: str
    retrieval_text: str
    # Policy fields are optional for legacy loaders and populated by KGAdapter.
    answer_policy: str = "reference_only"
    source_status: str = "unknown"
    officially_verified: bool = False
    answer_environment: str = "test"
    knowledge_risk_level: str = "medium"
    policy_reason_codes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RetrievalCandidate:
    item: KnowledgeItem
    score: float
    rank: int
    retriever: str = "sentence_transformers:BAAI/bge-small-zh-v1.5"


@dataclass(frozen=True)
class RiskDecision:
    allowed_to_answer: bool
    need_human_transfer: bool
    need_user_confirmation: bool
    risk_level: str
    reason: str

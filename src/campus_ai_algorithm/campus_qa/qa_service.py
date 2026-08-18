"""Campus QA service boundary used by API integration."""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any

from .embedding_retriever import BgeSmallZhRetriever
from .knowledge_loader import load_knowledge
from .risk_filter import RiskFilter
from .schemas import REQUIRED_RESPONSE_KEYS, KnowledgeItem, RetrievalCandidate
from .text_normalizer import (
    campus_card_uncovered_intent,
    expand_retrieval_query,
    is_campus_card_query,
    is_campus_card_specific_context_query,
    is_campus_card_transfer_query,
    is_library_self_study_query,
    is_library_weekend_opening_query,
    normalize_query_text,
    retrieval_focus_terms,
    should_expand_campus_card_loss_query,
)


def default_knowledge_path() -> Path:
    explicit = os.getenv("QA_KB_PATH")
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if path.is_file():
            return path
        raise FileNotFoundError("Configured QA_KB_PATH does not exist.")
    raise FileNotFoundError(
        "Campus QA knowledge is distributed internally. "
        "Set QA_KB_PATH to the approved standard_knowledge.jsonl file."
    )


class CampusQAService:
    """Compatibility service with one fixed BGE retrieval implementation."""

    def __init__(self, knowledge_path: Path, retrieval_mode: str = "bge_only"):
        if retrieval_mode != "bge_only":
            raise ValueError("Campus QA only supports retrieval_mode='bge_only'.")
        self.knowledge_path = knowledge_path
        self.retrieval_mode = "bge_only"
        self.items = load_knowledge(knowledge_path)
        self.retriever = BgeSmallZhRetriever(self.items)
        self.min_trusted_score = self.retriever.min_trusted_score
        self.risk_filter = RiskFilter()

    def answer_campus_qa(
        self,
        query: str,
        environment: str = "test",
        top_k: int = 5,
        user_id: str | None = None,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        start = time.perf_counter()
        candidates = self._retrieve_candidates(query, top_k=top_k)
        top_candidate = self.risk_filter.trusted_top_candidate(
            query,
            candidates,
            min_score=self.min_trusted_score,
        )
        decision = self.risk_filter.decide(top_candidate, environment=environment)
        confidence = self._confidence(top_candidate)

        if top_candidate is None:
            related_references = self._related_reference_payloads(candidates[:3])
            answer_text = self._no_answer_text(related_references)
            sources = [
                {
                    **self._source_payload(candidate.item),
                    "match_type": "related_reference",
                }
                for candidate in candidates[:3]
            ]
            matched_knowledge_id = None
            category = None
        else:
            related_references = []
            item = top_candidate.item
            matched_knowledge_id = item.knowledge_id
            category = item.category
            sources = [self._source_payload(item)]
            if decision.allowed_to_answer:
                answer_text = item.answer
                if item.is_virtual:
                    answer_text += " 当前为虚拟测试数据，不能作为真实校园官方信息使用。"
            else:
                answer_text = self._blocked_answer(item, decision.reason)

        return {
            "intent": "campus_qa",
            "answer_text": answer_text,
            "confidence": confidence,
            "data": {
                "matched_knowledge_id": matched_knowledge_id,
                "category": category,
                "retrieval_candidates": [
                    {
                        "knowledge_id": candidate.item.knowledge_id,
                        "score": round(candidate.score, 4),
                        "rank": candidate.rank,
                        "retriever": candidate.retriever,
                        "category": candidate.item.category,
                    }
                    for candidate in candidates
                ],
                "min_retrieval_score": self.min_trusted_score,
                "retrieval_mode": self.retrieval_mode,
                "retriever_backend": self.retriever.backend_name,
                "risk_decision_reason": decision.reason,
                "related_references": related_references,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "user_id": user_id,
                "conversation_id": conversation_id,
                "knowledge_path": str(self.knowledge_path),
            },
            "sources": sources,
            "actions": [
                {"type": "feedback", "label": "反馈"},
                {"type": "human_transfer", "label": "转人工"},
            ],
            "need_user_confirmation": decision.need_user_confirmation,
            "need_human_transfer": decision.need_human_transfer,
            "risk_level": decision.risk_level,
            "debug_trace_id": f"trace_{uuid.uuid4().hex[:12]}",
        }

    def _retrieve_candidates(
        self,
        query: str,
        *,
        top_k: int,
    ) -> list[RetrievalCandidate]:
        """Apply semantic topic gates on top of the fixed BGE retriever."""

        retrieval_query = expand_retrieval_query(query)
        focus_terms = retrieval_focus_terms(retrieval_query)
        needs_pool = bool(
            focus_terms
            or is_campus_card_query(query)
            or is_library_self_study_query(query)
            or is_library_weekend_opening_query(query)
        )
        pool_size = min(len(self.items), max(top_k, 50)) if needs_pool else top_k
        candidates = self.retriever.retrieve(
            retrieval_query,
            top_k=pool_size,
        )

        if campus_card_uncovered_intent(query) is not None:
            return []

        if is_library_self_study_query(query):
            self_study_candidates = [
                candidate
                for candidate in candidates
                if "自习"
                in normalize_query_text(candidate.item.canonical_question)
            ]
            if self_study_candidates:
                preferred_self_study = [
                    candidate
                    for candidate in self_study_candidates
                    if all(
                        term
                        in normalize_query_text(
                            candidate.item.canonical_question
                        )
                        for term in ("自习室", "开放时间", "位置")
                    )
                ]
                candidates = preferred_self_study or self_study_candidates

        if is_library_weekend_opening_query(query):
            weekend_opening_candidates = [
                candidate
                for candidate in candidates
                if all(
                    term
                    in normalize_query_text(candidate.item.canonical_question)
                    for term in ("图书馆", "周末", "开放")
                )
                and "周边"
                not in normalize_query_text(candidate.item.canonical_question)
                and "公共图书馆"
                not in normalize_query_text(candidate.item.canonical_question)
            ]
            if weekend_opening_candidates:
                candidates = weekend_opening_candidates

        if focus_terms:
            canonical_focused = [
                candidate
                for candidate in candidates
                if all(
                    term
                    in normalize_query_text(candidate.item.canonical_question)
                    for term in focus_terms
                )
            ]
            retrieval_focused = [
                candidate
                for candidate in candidates
                if all(
                    term in normalize_query_text(candidate.item.retrieval_text)
                    for term in focus_terms
                )
            ]
            if canonical_focused or retrieval_focused:
                candidates = canonical_focused or retrieval_focused

        if is_campus_card_query(query):
            card_candidates = [
                candidate
                for candidate in candidates
                if "校园卡" in normalize_query_text(candidate.item.retrieval_text)
            ]
            if card_candidates:
                candidates = card_candidates
            if should_expand_campus_card_loss_query(query):
                generic_loss_candidates = [
                    candidate
                    for candidate in candidates
                    if "校园卡"
                    in normalize_query_text(candidate.item.canonical_question)
                    and "挂失"
                    in normalize_query_text(candidate.item.canonical_question)
                    and "操作方式"
                    in normalize_query_text(candidate.item.canonical_question)
                ]
                if generic_loss_candidates:
                    candidates = generic_loss_candidates
            if is_campus_card_specific_context_query(query):
                specific_candidates = [
                    candidate
                    for candidate in candidates
                    if is_campus_card_specific_context_query(
                        candidate.item.retrieval_text
                    )
                ]
                if specific_candidates:
                    candidates = specific_candidates
            if is_campus_card_transfer_query(query):
                transfer_candidates = [
                    candidate
                    for candidate in candidates
                    if is_campus_card_transfer_query(candidate.item.retrieval_text)
                ]
                if transfer_candidates:
                    candidates = transfer_candidates

        return [
            RetrievalCandidate(
                item=candidate.item,
                score=candidate.score,
                rank=rank,
                retriever=candidate.retriever,
            )
            for rank, candidate in enumerate(candidates[:top_k], start=1)
        ]

    @staticmethod
    def _confidence(candidate: RetrievalCandidate | None) -> float:
        if candidate is None:
            return 0.0
        return round(min(0.99, max(0.0, candidate.score)), 4)

    @staticmethod
    def _source_payload(item: KnowledgeItem) -> dict[str, Any]:
        return {
            "knowledge_id": item.knowledge_id,
            "source": item.source,
            "risk_level": item.risk_level,
            "is_virtual": item.is_virtual,
        }

    @staticmethod
    def _related_reference_payloads(
        candidates: list[RetrievalCandidate],
    ) -> list[dict[str, Any]]:
        return [
            {
                "knowledge_id": candidate.item.knowledge_id,
                "canonical_question": candidate.item.canonical_question,
                "category": candidate.item.category,
                "source": candidate.item.source,
                "score": round(candidate.score, 4),
            }
            for candidate in candidates
        ]

    @staticmethod
    def _no_answer_text(related_references: list[dict[str, Any]]) -> str:
        if not related_references:
            return "没有找到可靠的校园知识库信息，建议转人工或查看官方渠道。"

        lines = [
            "没有找到可以直接回答该问题的校园知识库信息，因此不直接给出结论。",
            "但系统找到了下述相似信息，可供参考：",
        ]
        for index, reference in enumerate(related_references, start=1):
            lines.append(
                f"{index}. {reference['canonical_question']}"
                f"（{reference['knowledge_id']}，{reference['category']}）"
            )
        lines.append("如仍不确定，建议转人工或查看官方渠道。")
        return "\n".join(lines)

    @staticmethod
    def _blocked_answer(item: KnowledgeItem, reason: str) -> str:
        if item.risk_level == "high":
            return f"{item.answer} 为了安全起见，该问题需要转人工或联系官方应急渠道。"
        if item.auto_answer_policy == "no":
            return f"{item.answer} 该问题涉及人工确认或审批，建议转人工或通过官方系统办理。"
        return f"该问题暂不适合自动回答，原因：{reason}。建议转人工处理。"


_SERVICE_CACHE: dict[Path, CampusQAService] = {}


def get_service(
    knowledge_path: str | Path | None = None,
    retrieval_mode: str = "bge_only",
) -> CampusQAService:
    if retrieval_mode != "bge_only":
        raise ValueError("Campus QA only supports retrieval_mode='bge_only'.")
    selected_path = Path(knowledge_path) if knowledge_path else default_knowledge_path()
    selected_path = selected_path.resolve()
    if selected_path not in _SERVICE_CACHE:
        _SERVICE_CACHE[selected_path] = CampusQAService(selected_path)
    return _SERVICE_CACHE[selected_path]


def answer_campus_qa(
    query: str,
    environment: str = "test",
    top_k: int = 5,
    user_id: str | None = None,
    conversation_id: str | None = None,
    knowledge_path: str | Path | None = None,
    retrieval_mode: str = "bge_only",
) -> dict[str, Any]:
    service = get_service(knowledge_path, retrieval_mode)
    return service.answer_campus_qa(
        query=query,
        environment=environment,
        top_k=top_k,
        user_id=user_id,
        conversation_id=conversation_id,
    )


def assert_response_contract(response: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    missing = sorted(REQUIRED_RESPONSE_KEYS - response.keys())
    if missing:
        failures.append(f"missing top-level keys: {missing}")
    if response.get("intent") != "campus_qa":
        failures.append("intent must be campus_qa")
    if not isinstance(response.get("data"), dict):
        failures.append("data must be an object")
    if not isinstance(response.get("sources"), list):
        failures.append("sources must be a list")
    if not isinstance(response.get("actions"), list):
        failures.append("actions must be a list")
    return failures

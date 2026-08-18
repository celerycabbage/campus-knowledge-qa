"""LangChain retriever adapter for the existing campus hybrid index."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from .schemas import KnowledgeItem, RetrievalCandidate
from .text_normalizer import (
    expand_retrieval_query,
    is_campus_card_query,
    is_library_self_study_query,
    is_library_weekend_opening_query,
    retrieval_focus_terms,
)


class CampusKnowledgeRetriever(BaseRetriever):
    """Expose the tuned BM25/BGE implementation through LangChain's interface."""

    retrieval_mode: str = "hybrid"
    environment: str = "test"
    top_k: int = 5

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        from .response_policy import (
            _focus_retrieval_candidates,
            _get_policy_retriever,
        )

        retrieval_query = expand_retrieval_query(query)
        needs_candidate_pool = bool(
            retrieval_focus_terms(retrieval_query)
            or is_campus_card_query(query)
            or is_library_self_study_query(query)
            or is_library_weekend_opening_query(query)
        )
        pool_size = max(self.top_k, 50) if needs_candidate_pool else self.top_k
        retriever = _get_policy_retriever(self.retrieval_mode, self.environment)
        candidates = retriever.retrieve(retrieval_query, top_k=pool_size)
        candidates = _focus_retrieval_candidates(
            query,
            candidates,
            top_k=self.top_k,
        )
        return candidates_to_documents(candidates)


def candidates_to_documents(
    candidates: list[RetrievalCandidate],
) -> list[Document]:
    """Convert internal candidates to traceable LangChain documents."""
    return [
        Document(
            id=candidate.item.knowledge_id,
            page_content=candidate.item.answer,
            metadata={
                "knowledge_item": asdict(candidate.item),
                "score": candidate.score,
                "rank": candidate.rank,
                "retriever": candidate.retriever,
            },
        )
        for candidate in candidates
    ]


def documents_to_candidates(documents: list[Document]) -> list[RetrievalCandidate]:
    """Rebuild policy candidates from LangChain documents."""
    candidates: list[RetrievalCandidate] = []
    for index, document in enumerate(documents, start=1):
        item_payload = dict(document.metadata.get("knowledge_item") or {})
        if not item_payload:
            raise ValueError("LangChain document is missing knowledge_item metadata")
        item_payload["policy_reason_codes"] = tuple(
            item_payload.get("policy_reason_codes") or ()
        )
        candidates.append(
            RetrievalCandidate(
                item=KnowledgeItem(**item_payload),
                score=_float_metadata(document.metadata, "score"),
                rank=int(document.metadata.get("rank") or index),
                retriever=str(document.metadata.get("retriever") or "langchain"),
            )
        )
    return candidates


def _float_metadata(metadata: dict[str, Any], key: str) -> float:
    try:
        return float(metadata.get(key) or 0.0)
    except (TypeError, ValueError):
        return 0.0

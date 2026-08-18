"""Risk and no-answer gates for campus QA."""

from __future__ import annotations

from .embedding_retriever import BGE_MIN_TRUSTED_SCORE
from .schemas import RetrievalCandidate, RiskDecision
from .text_normalizer import missing_query_signal_terms


class RiskFilter:
    def trusted_top_candidate(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        min_score: float = BGE_MIN_TRUSTED_SCORE,
    ) -> RetrievalCandidate | None:
        if not candidates:
            return None
        top_candidate = candidates[0]
        if top_candidate.score < min_score:
            return None
        missing_terms = missing_query_signal_terms(
            query,
            top_candidate.item.retrieval_text,
        )
        if missing_terms:
            return None
        return top_candidate

    def decide(
        self,
        candidate: RetrievalCandidate | None,
        environment: str = "test",
    ) -> RiskDecision:
        if candidate is None:
            return RiskDecision(
                allowed_to_answer=False,
                need_human_transfer=True,
                need_user_confirmation=False,
                risk_level="medium",
                reason="no reliable knowledge candidate matched",
            )

        item = candidate.item
        if not item.source:
            return RiskDecision(
                allowed_to_answer=False,
                need_human_transfer=True,
                need_user_confirmation=False,
                risk_level=item.risk_level,
                reason="matched knowledge has no source",
            )

        if item.risk_level == "high":
            return RiskDecision(
                allowed_to_answer=False,
                need_human_transfer=True,
                need_user_confirmation=False,
                risk_level="high",
                reason="high risk knowledge requires human transfer",
            )

        if item.auto_answer_policy == "no":
            return RiskDecision(
                allowed_to_answer=False,
                need_human_transfer=True,
                need_user_confirmation=False,
                risk_level=item.risk_level,
                reason="auto answer policy does not allow direct answer",
            )

        if environment == "production" and not item.production_usable:
            return RiskDecision(
                allowed_to_answer=False,
                need_human_transfer=True,
                need_user_confirmation=False,
                risk_level=item.risk_level,
                reason="knowledge is not production usable",
            )

        return RiskDecision(
            allowed_to_answer=True,
            need_human_transfer=False,
            need_user_confirmation=False,
            risk_level=item.risk_level,
            reason="matched auto-answerable knowledge",
        )

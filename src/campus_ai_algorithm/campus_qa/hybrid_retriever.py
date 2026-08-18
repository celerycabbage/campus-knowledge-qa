"""BM25 and BGE hybrid retrieval with reciprocal-rank fusion."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .embedding_retriever import BgeSmallZhRetriever
from .schemas import KnowledgeItem, RetrievalCandidate

_ASCII_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_CJK_RE = re.compile(r"[\u3400-\u9fff]+")
_COLLOQUIAL_RE = re.compile(
    r"(咋办|咋弄|怎么弄|想问下|请问下|能不能|可以不|有没有办法|麻烦问下|帮我看看)"
)
_EXACT_RE = re.compile(
    r"([a-zA-Z]{2,}|\d|第[一二三四五六七八九十\d]+|编号|代码|账号|系统|时间|地点|费用)"
)


def tokenize_zh(text: str) -> list[str]:
    """Tokenize Chinese without an external dictionary.

    Character unigrams preserve short entity matches while bigrams improve
    precision for domain phrases such as 校园卡 and 图书馆.
    """
    normalized = str(text or "").lower()
    tokens = _ASCII_TOKEN_RE.findall(normalized)
    for segment in _CJK_RE.findall(normalized):
        tokens.extend(segment)
        tokens.extend(segment[index : index + 2] for index in range(len(segment) - 1))
    return tokens


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.5
    b: float = 0.75


@dataclass(frozen=True)
class QueryProfile:
    """Explainable per-query fusion weights."""

    mode: str
    dense_weight: float
    sparse_weight: float
    signals: tuple[str, ...]


def profile_query(
    query: str,
    *,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.35,
) -> QueryProfile:
    """Select fusion weights from bounded, auditable query features."""
    normalized = re.sub(r"\s+", "", str(query or ""))
    signals: list[str] = []
    if _COLLOQUIAL_RE.search(normalized):
        signals.append("colloquial")
    if _EXACT_RE.search(normalized):
        signals.append("exact_entity")
    if len(normalized) >= 30:
        signals.append("long_query")

    if "colloquial" in signals or "long_query" in signals:
        return QueryProfile(
            mode="semantic_leaning",
            dense_weight=max(dense_weight, 1.30),
            sparse_weight=min(sparse_weight, 0.85),
            signals=tuple(signals),
        )
    if "exact_entity" in signals:
        return QueryProfile(
            mode="sparse_leaning",
            dense_weight=min(dense_weight, 0.90),
            sparse_weight=max(sparse_weight, 1.55),
            signals=tuple(signals),
        )
    return QueryProfile(
        mode="balanced",
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        signals=tuple(signals),
    )


class BM25Retriever:
    """Small in-memory Okapi BM25 index for exact terms and entity names."""

    backend_name = "bm25:char_bigram"

    def __init__(self, items: list[KnowledgeItem], config: BM25Config | None = None):
        if not items:
            raise ValueError("BM25Retriever requires knowledge items.")
        self.items = items
        self.config = config or BM25Config()
        self.doc_tokens = [tokenize_zh(item.retrieval_text) for item in items]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_doc_length = sum(self.doc_lengths) / max(1, len(self.doc_lengths))
        self.term_frequencies = [Counter(tokens) for tokens in self.doc_tokens]
        document_frequency: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            document_frequency.update(set(tokens))
        total = len(items)
        self.idf = {
            token: math.log(1.0 + (total - count + 0.5) / (count + 0.5))
            for token, count in document_frequency.items()
        }

    def retrieve(self, query: str, top_k: int = 20) -> list[RetrievalCandidate]:
        query_tokens = tokenize_zh(query)
        if not query_tokens:
            return []
        scores: list[tuple[float, int]] = []
        for index, frequencies in enumerate(self.term_frequencies):
            document_length = self.doc_lengths[index]
            score = 0.0
            for token in query_tokens:
                frequency = frequencies.get(token, 0)
                if not frequency:
                    continue
                denominator = frequency + self.config.k1 * (
                    1 - self.config.b
                    + self.config.b * document_length / max(1.0, self.avg_doc_length)
                )
                score += self.idf.get(token, 0.0) * (
                    frequency * (self.config.k1 + 1) / denominator
                )
            if score > 0:
                scores.append((score, index))
        scores.sort(key=lambda pair: (-pair[0], pair[1]))
        max_score = scores[0][0] if scores else 1.0
        return [
            RetrievalCandidate(
                item=self.items[item_index],
                score=float(score / max_score),
                rank=rank,
                retriever=self.backend_name,
            )
            for rank, (score, item_index) in enumerate(scores[:top_k], start=1)
        ]


class HybridRetriever:
    """Fuse BM25 and dense rankings while preserving dense score semantics."""

    backend_name = "hybrid:adaptive_rrf(bge,bm25)"

    def __init__(
        self,
        items: list[KnowledgeItem],
        *,
        dense_retriever: BgeSmallZhRetriever | None = None,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.35,
        adaptive: bool = False,
    ) -> None:
        self.items = items
        self.dense = dense_retriever or BgeSmallZhRetriever(items)
        self.sparse = BM25Retriever(items)
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.adaptive = adaptive
        self.backend_name = (
            "hybrid:adaptive_rrf(bge,bm25)"
            if adaptive
            else "hybrid:rrf(bge,bm25)"
        )
        self.min_trusted_score = self.dense.min_trusted_score

    def retrieve(self, query: str, top_k: int = 20) -> list[RetrievalCandidate]:
        if not query.strip():
            return []
        pool_size = min(len(self.items), max(40, top_k * 4))
        dense = self.dense.retrieve(query, top_k=pool_size)
        sparse = self.sparse.retrieve(query, top_k=pool_size)
        profile = (
            profile_query(
                query,
                dense_weight=self.dense_weight,
                sparse_weight=self.sparse_weight,
            )
            if self.adaptive
            else QueryProfile(
                "fixed",
                self.dense_weight,
                self.sparse_weight,
                (),
            )
        )
        fused: defaultdict[str, float] = defaultdict(float)
        by_id: dict[str, KnowledgeItem] = {}
        dense_scores: dict[str, float] = {}
        sparse_scores: dict[str, float] = {}
        for candidate in dense:
            knowledge_id = candidate.item.knowledge_id
            by_id[knowledge_id] = candidate.item
            dense_scores[knowledge_id] = candidate.score
            fused[knowledge_id] += profile.dense_weight / (
                self.rrf_k + candidate.rank
            )
        for candidate in sparse:
            knowledge_id = candidate.item.knowledge_id
            by_id[knowledge_id] = candidate.item
            sparse_scores[knowledge_id] = candidate.score
            fused[knowledge_id] += profile.sparse_weight / (
                self.rrf_k + candidate.rank
            )
        ordered = sorted(fused, key=lambda key: (-fused[key], key))[:top_k]
        return [
            RetrievalCandidate(
                item=by_id[knowledge_id],
                # Coverage thresholds are calibrated on cosine similarity.
                # Every item has a dense score; sparse is used for ordering only.
                score=float(dense_scores.get(knowledge_id, 0.0)),
                rank=rank,
                retriever=(
                    f"{self.backend_name};profile={profile.mode};"
                    f"dw={profile.dense_weight:.2f};sw={profile.sparse_weight:.2f};"
                    f"bm25={sparse_scores.get(knowledge_id, 0.0):.4f}"
                ),
            )
            for rank, knowledge_id in enumerate(ordered, start=1)
        ]

from __future__ import annotations

from campus_ai_algorithm.campus_qa import hybrid_retriever as module
from campus_ai_algorithm.campus_qa.hybrid_retriever import (
    BM25Retriever,
    HybridRetriever,
    profile_query,
)
from campus_ai_algorithm.campus_qa.schemas import KnowledgeItem, RetrievalCandidate


def item(identifier: str, question: str, text: str) -> KnowledgeItem:
    return KnowledgeItem(
        knowledge_id=identifier,
        raw_question=question,
        canonical_question=question,
        category="test",
        answer="answer",
        source="fixture",
        is_virtual=False,
        production_usable=True,
        risk_level="low",
        auto_answer_policy="yes",
        retrieval_text=text,
        answer_policy="allow",
        officially_verified=True,
    )


def test_bm25_prefers_exact_entity_terms():
    items = [
        item("KB1", "校园卡如何挂失", "校园卡 丢失 挂失 补办"),
        item("KB2", "图书馆如何续借", "图书馆 图书 借阅 续借"),
    ]
    results = BM25Retriever(items).retrieve("校园卡挂失", top_k=2)
    assert results[0].item.knowledge_id == "KB1"
    assert results[0].retriever == "bm25:char_bigram"


def test_hybrid_rrf_uses_sparse_rank_and_keeps_dense_score(monkeypatch):
    items = [
        item("KB1", "校园卡如何挂失", "校园卡 丢失 挂失 补办"),
        item("KB2", "图书馆如何续借", "图书馆 图书 借阅 续借"),
    ]

    class FakeDense:
        min_trusted_score = 0.5

        def __init__(self, values):
            self.items = values

        def retrieve(self, query, top_k=20):
            return [
                RetrievalCandidate(self.items[1], 0.71, 1, "dense"),
                RetrievalCandidate(self.items[0], 0.69, 2, "dense"),
            ]

    monkeypatch.setattr(module, "BgeSmallZhRetriever", FakeDense)
    retriever = HybridRetriever(items, sparse_weight=2.0, adaptive=False)
    results = retriever.retrieve("校园卡挂失", top_k=2)
    assert results[0].item.knowledge_id == "KB1"
    assert results[0].score == 0.69
    assert results[0].retriever.startswith("hybrid:rrf")


def test_query_profiles_are_explainable():
    assert profile_query("请问下校园卡丢了咋办").mode == "semantic_leaning"
    exact = profile_query("选课系统第2轮开放时间")
    assert exact.mode == "sparse_leaning"
    assert exact.sparse_weight > exact.dense_weight


def test_measured_fixed_weights_are_the_default(monkeypatch):
    items = [
        item("KB1", "校园卡如何挂失", "校园卡 丢失 挂失 补办"),
        item("KB2", "图书馆如何续借", "图书馆 图书 借阅 续借"),
    ]

    class FakeDense:
        min_trusted_score = 0.5

        def __init__(self, values):
            self.items = values

        def retrieve(self, query, top_k=20):
            return [RetrievalCandidate(self.items[0], 0.8, 1, "dense")]

    monkeypatch.setattr(module, "BgeSmallZhRetriever", FakeDense)
    fixed = HybridRetriever(items)
    adaptive = HybridRetriever(items, adaptive=True)
    assert fixed.adaptive is False
    assert fixed.sparse_weight == 1.35
    assert fixed.backend_name == "hybrid:rrf(bge,bm25)"
    assert adaptive.backend_name == "hybrid:adaptive_rrf(bge,bm25)"

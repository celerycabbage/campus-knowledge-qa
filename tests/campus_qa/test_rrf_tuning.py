from campus_ai_algorithm.campus_qa.schemas import KnowledgeItem, RetrievalCandidate
from eval.tune_rrf import fuse_ids, score_weight


def _candidate(identifier: str, rank: int) -> RetrievalCandidate:
    item = KnowledgeItem(
        knowledge_id=identifier,
        raw_question=identifier,
        canonical_question=identifier,
        category="test",
        answer="answer",
        source="test",
        is_virtual=False,
        production_usable=True,
        risk_level="low",
        auto_answer_policy="yes",
        retrieval_text=identifier,
    )
    return RetrievalCandidate(item=item, score=0.5, rank=rank, retriever="test")


def test_weight_search_fusion_and_metrics():
    dense = [_candidate("A", 1), _candidate("B", 2)]
    sparse = [_candidate("B", 1), _candidate("A", 2)]
    assert fuse_ids(dense, sparse, sparse_weight=2.0)[0] == "B"
    result = score_weight([("B", dense, sparse)], sparse_weight=2.0)
    assert result["recall_at_1"] == 1.0
    assert result["mrr"] == 1.0

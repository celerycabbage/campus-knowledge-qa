"""Unit tests for the BGE-only compatibility service."""

from __future__ import annotations

import json
from os import environ
from pathlib import Path
from unittest.mock import patch

import pytest

from campus_ai_algorithm.campus_qa import qa_service
from campus_ai_algorithm.campus_qa.embedding_retriever import BGE_MIN_TRUSTED_SCORE
from campus_ai_algorithm.campus_qa.schemas import RetrievalCandidate

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "mock_knowledge.jsonl"


class FakeBgeRetriever:
    backend_name = "sentence_transformers:BAAI/bge-small-zh-v1.5"
    min_trusted_score = BGE_MIN_TRUSTED_SCORE

    def __init__(self, items):
        self.items = items

    def retrieve(self, query: str, top_k: int = 5):
        if "图书馆" in query:
            item, score = self.items[0], 0.91
        elif "火灾" in query:
            item, score = self.items[4], 0.93
        else:
            item, score = self.items[0], 0.20
        return [
            RetrievalCandidate(
                item=item,
                score=score,
                rank=1,
                retriever=self.backend_name,
            )
        ][:top_k]


class FakeSelfStudyBgeRetriever:
    backend_name = "sentence_transformers:BAAI/bge-small-zh-v1.5"
    min_trusted_score = BGE_MIN_TRUSTED_SCORE

    def __init__(self, items):
        self.items = items

    def retrieve(self, query: str, top_k: int = 5):
        return [
            RetrievalCandidate(
                item=self.items[0],
                score=0.96,
                rank=1,
                retriever=self.backend_name,
            ),
            RetrievalCandidate(
                item=self.items[1],
                score=0.91,
                rank=2,
                retriever=self.backend_name,
            ),
        ][:top_k]


class OrderedFakeBgeRetriever:
    backend_name = "sentence_transformers:BAAI/bge-small-zh-v1.5"
    min_trusted_score = BGE_MIN_TRUSTED_SCORE

    def __init__(self, items):
        self.items = items

    def retrieve(self, query: str, top_k: int = 5):
        return [
            RetrievalCandidate(
                item=item,
                score=0.95 - index * 0.03,
                rank=index + 1,
                retriever=self.backend_name,
            )
            for index, item in enumerate(self.items[:top_k])
        ]


def test_service_reports_fixed_bge_backend(monkeypatch) -> None:
    monkeypatch.setattr(qa_service, "BgeSmallZhRetriever", FakeBgeRetriever)
    service = qa_service.CampusQAService(KNOWLEDGE_PATH)
    response = service.answer_campus_qa("图书馆周末开门不？")

    assert qa_service.assert_response_contract(response) == []
    assert response["data"]["matched_knowledge_id"] == "MOCK_001"
    assert response["data"]["retrieval_mode"] == "bge_only"
    assert response["data"]["retriever_backend"] == FakeBgeRetriever.backend_name
    assert response["data"]["retrieval_candidates"][0]["retriever"] == (
        FakeBgeRetriever.backend_name
    )


@pytest.mark.parametrize("mode", ["bm25", "hybrid", "tfidf"])
def test_removed_retrieval_modes_are_rejected(mode: str) -> None:
    with pytest.raises(ValueError, match="only supports"):
        qa_service.CampusQAService(KNOWLEDGE_PATH, retrieval_mode=mode)


def test_default_knowledge_requires_internal_path() -> None:
    with patch.dict(environ, {}, clear=True):
        with pytest.raises(FileNotFoundError, match="distributed internally"):
            qa_service.default_knowledge_path()


def test_default_knowledge_accepts_explicit_internal_path() -> None:
    with patch.dict(environ, {"QA_KB_PATH": str(KNOWLEDGE_PATH)}, clear=True):
        assert qa_service.default_knowledge_path() == KNOWLEDGE_PATH.resolve()


def test_bge_topic_gate_filters_unrelated_library_answer(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """BGE 首候选错误时，“可以自习吗”仍按标准问题主题过滤。"""

    knowledge_path = tmp_path / "library_knowledge.jsonl"
    items = [
        {
            "knowledge_id": "LIBRARY_BOOK_REPLACEMENT",
            "canonical_question": "赔书流程",
            "category": "图书馆自习",
            "answer": "可以，需购买同一 ISBN 的正版新书。",
            "source": "library-test",
            "production_usable": True,
            "risk_level": "low",
            "auto_answer_policy": "yes",
            "retrieval_text": (
                "分类：图书馆自习\n标准问题：赔书流程\n"
                "标准答案：可以购买同一 ISBN 的正版新书。"
            ),
        },
        {
            "knowledge_id": "LIBRARY_SELF_STUDY",
            "canonical_question": "自习室开放时间和位置",
            "category": "图书馆自习",
            "answer": "图书馆自习区可以用于自习，通常开放至 22:00。",
            "source": "library-test",
            "production_usable": True,
            "risk_level": "low",
            "auto_answer_policy": "yes",
            "retrieval_text": (
                "分类：图书馆自习\n标准问题：自习室开放时间和位置\n"
                "标准答案：图书馆自习区可以用于自习。"
            ),
        },
    ]
    knowledge_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in items),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        qa_service,
        "BgeSmallZhRetriever",
        FakeSelfStudyBgeRetriever,
    )
    service = qa_service.CampusQAService(knowledge_path)

    response = service.answer_campus_qa("图书馆可以自习吗")

    assert response["data"]["retrieval_mode"] == "bge_only"
    assert response["data"]["matched_knowledge_id"] == "LIBRARY_SELF_STUDY"
    assert "ISBN" not in response["answer_text"]


def test_uncovered_card_intent_returns_no_answer(monkeypatch) -> None:
    """知识库未覆盖的校园卡初次办理问题不挪用其他答案。"""

    monkeypatch.setattr(qa_service, "BgeSmallZhRetriever", FakeBgeRetriever)
    service = qa_service.CampusQAService(KNOWLEDGE_PATH)

    response = service.answer_campus_qa("校园卡在哪里办理")

    assert response["data"]["matched_knowledge_id"] is None
    assert "没有找到可靠" in response["answer_text"]


def test_bge_topic_gate_prefers_campus_library_weekend_hours(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """校内图书馆开放问题不能命中校外公共图书馆。"""

    knowledge_path = tmp_path / "library_hours.jsonl"
    items = [
        {
            "knowledge_id": "PUBLIC_LIBRARY",
            "canonical_question": "学校周边公共图书馆位置和开放时间？",
            "category": "校园生活",
            "answer": "学校东门外有市图书馆。",
            "source": "library-test",
            "production_usable": True,
            "risk_level": "low",
            "auto_answer_policy": "yes",
            "retrieval_text": "标准问题：学校周边公共图书馆位置和开放时间？",
        },
        {
            "knowledge_id": "CAMPUS_LIBRARY_WEEKEND",
            "canonical_question": "图书馆周末开放时间",
            "category": "图书馆自习",
            "answer": "周末正常开放，时间 8:00-22:00。",
            "source": "library-test",
            "production_usable": True,
            "risk_level": "low",
            "auto_answer_policy": "yes",
            "retrieval_text": (
                "分类：图书馆自习\n标准问题：图书馆周末开放时间\n"
                "标准答案：周末正常开放，时间 8:00-22:00。"
            ),
        },
    ]
    knowledge_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in items),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        qa_service,
        "BgeSmallZhRetriever",
        OrderedFakeBgeRetriever,
    )
    service = qa_service.CampusQAService(knowledge_path)

    response = service.answer_campus_qa("图书馆周末开门吗")

    assert response["data"]["matched_knowledge_id"] == (
        "CAMPUS_LIBRARY_WEEKEND"
    )


def test_bge_topic_gate_prefers_generic_card_loss_procedure(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """校园卡丢失求助优先挂失操作，不回答找回后的解挂。"""

    knowledge_path = tmp_path / "campus_card_loss.jsonl"
    items = [
        {
            "knowledge_id": "CARD_FOUND_AFTER_LOSS",
            "canonical_question": "挂失后找回校园卡如何恢复？",
            "category": "办事流程",
            "answer": "携卡到服务中心人工解挂。",
            "source": "card-test",
            "production_usable": True,
            "risk_level": "low",
            "auto_answer_policy": "yes",
            "retrieval_text": "标准问题：挂失后找回校园卡如何恢复？",
        },
        {
            "knowledge_id": "CARD_LOSS_PROCEDURE",
            "canonical_question": "校园卡挂失和解挂操作方式？",
            "category": "校园生活",
            "answer": "先在 APP 自助挂失，挂失后余额冻结。",
            "source": "card-test",
            "production_usable": True,
            "risk_level": "low",
            "auto_answer_policy": "yes",
            "retrieval_text": (
                "分类：校园生活\n标准问题：校园卡挂失和解挂操作方式？\n"
                "标准答案：先在 APP 自助挂失，挂失后余额冻结。"
            ),
        },
    ]
    knowledge_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in items),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        qa_service,
        "BgeSmallZhRetriever",
        OrderedFakeBgeRetriever,
    )
    service = qa_service.CampusQAService(knowledge_path)

    response = service.answer_campus_qa("校园卡丢了怎么办")

    assert response["data"]["matched_knowledge_id"] == "CARD_LOSS_PROCEDURE"
    assert "余额冻结" in response["answer_text"]

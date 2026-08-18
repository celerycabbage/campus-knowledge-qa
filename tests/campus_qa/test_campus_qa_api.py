"""Tests for the fixed-BGE campus QA API boundary."""

from __future__ import annotations

from unittest.mock import patch

from campus_ai_algorithm.campus_qa.api_adapter import (
    assert_response_contract,
    handle_campus_qa_request,
)


def _response() -> dict:
    return {
        "intent": "campus_qa",
        "answer_text": "测试",
        "confidence": 0.8,
        "data": {"action": "direct_answer"},
        "sources": [],
        "actions": [],
        "need_user_confirmation": False,
        "need_human_transfer": False,
        "risk_level": "low",
        "debug_trace_id": "trace_test",
    }


def test_empty_query_returns_fallback_json() -> None:
    response = handle_campus_qa_request({"query": ""})
    assert assert_response_contract(response) == []
    assert response["data"]["error_type"] == "bad_request"
    assert response["need_human_transfer"] is True


def test_top_k_is_normalized_and_backend_is_fixed() -> None:
    seen: dict = {}

    def fake_policy(**kwargs):
        seen.update(kwargs)
        return _response()

    with patch(
        "campus_ai_algorithm.campus_qa.api_adapter.run_campus_qa_graph",
        side_effect=fake_policy,
    ):
        response = handle_campus_qa_request(
            {"query": "宿舍电费怎么交？", "top_k": -99}
        )

    assert assert_response_contract(response) == []
    assert seen["top_k"] == 1
    assert seen["retrieval_mode"] == "hybrid"


def test_client_retrieval_mode_is_rejected() -> None:
    response = handle_campus_qa_request(
        {"query": "图书馆周末开门不？", "retrieval_mode": "bge_only"}
    )
    assert assert_response_contract(response) == []
    assert response["data"]["error_type"] == "bad_request"
    assert response["need_human_transfer"] is True

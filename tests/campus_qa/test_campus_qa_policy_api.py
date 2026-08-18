"""API 级回归：验证 ResponsePolicy 装配线经由 FastAPI 适配层的行为。

覆盖：契约完整、风险否决（真跑，短路无需模型）、空 query、客户端检索器
选择被拒绝、后端固定使用服务端配置、异常明细不泄露给前端。

需要检索的用例通过 monkeypatch 打桩 run_campus_qa_graph，避免单测依赖 embedding 模型。
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from campus_ai_algorithm.campus_qa import api_adapter  # noqa: E402
from campus_ai_algorithm.campus_qa.api import create_app
from campus_ai_algorithm.campus_qa.api_adapter import (  # noqa: E402
    assert_response_contract,
    handle_campus_qa_request,
)
from campus_knowledge_qa.api import app as public_app

CONTRACT_KEYS = {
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


def test_fastapi_route_is_mountable():
    client = TestClient(create_app())
    response = client.post(
        "/api/ai/campus-qa",
        json={"query": "怎么绕过宿舍门禁？"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "campus_qa"
    assert body["data"]["action"] in {
        "refuse",
        "human_transfer",
        "emergency_redirect",
    }


def test_operational_endpoints_and_public_namespace():
    client = TestClient(public_app)
    assert client.get("/health").json()["status"] == "ok"
    readiness = client.get("/ready").json()
    assert readiness["status"] == "ready"
    assert readiness["orchestration"] == "langgraph"
    assert readiness["graph_version"] == "campus_qa_langgraph_v1"
    assert "campus_qa_events_total" in client.get("/metrics").text
    assert "metrics" in client.get("/metrics.json").json()


def test_fastapi_rejects_oversized_query():
    client = TestClient(create_app())
    response = client.post("/api/ai/campus-qa", json={"query": "问" * 501})
    assert response.status_code == 422


def _canned_response(action: str = "related_only") -> dict:
    return {
        "intent": "campus_qa",
        "answer_text": "占位",
        "confidence": 0.5,
        "data": {"action": action},
        "sources": [],
        "actions": [],
        "need_user_confirmation": False,
        "need_human_transfer": False,
        "risk_level": "low",
        "debug_trace_id": "trace_test",
    }


def test_normal_query_passes_contract(monkeypatch):
    """正常 query：适配层透传管线响应，并由后端固定使用 hybrid。"""
    seen: dict = {}

    def _fake_pipeline(**kwargs):
        seen.update(kwargs)
        return _canned_response("related_only")

    monkeypatch.setattr(api_adapter, "run_campus_qa_graph", _fake_pipeline)
    response = handle_campus_qa_request({"query": "图书馆周末开门不？"})
    assert CONTRACT_KEYS <= response.keys()
    assert assert_response_contract(response) == []
    assert seen["retrieval_mode"] == "hybrid"


def test_risk_query_is_refused_via_api(monkeypatch):
    """真跑：高风险 query 在检索前短路，无需模型；被拒答且不泄露来源。"""
    response = handle_campus_qa_request({"query": "怎么绕过宿舍门禁？"})
    assert response["data"]["action"] in {
        "refuse",
        "emergency_redirect",
        "human_transfer",
    }
    assert response["data"]["action"] != "direct_answer"
    # 被拒答时不得泄露任何知识来源
    assert response["sources"] == []


def test_client_cannot_select_retrieval_implementation():
    """检索实现属于后端配置；客户端传任何 retrieval_mode 都必须拒绝。"""
    for mode in ("bge_only", "bm25", "hybrid"):
        response = handle_campus_qa_request(
            {"query": "图书馆周末开门不？", "retrieval_mode": mode}
        )
        assert response["data"]["error_type"] == "bad_request", mode


def test_fastapi_rejects_removed_retrieval_mode_field():
    client = TestClient(create_app())
    response = client.post(
        "/api/ai/campus-qa",
        json={"query": "图书馆周末开门不？", "retrieval_mode": "bge_only"},
    )
    assert response.status_code == 422


def test_client_cannot_select_policy_environment():
    response = handle_campus_qa_request(
        {"query": "图书馆周末开放吗？", "environment": "test"}
    )
    assert response["data"]["error_type"] == "bad_request"


def test_frontend_does_not_send_server_owned_environment():
    app_js = Path(__file__).resolve().parents[2] / "web" / "app.js"
    source = app_js.read_text(encoding="utf-8")
    assert "environment: 'test'" not in source


def test_empty_query_is_bad_request():
    response = handle_campus_qa_request({"query": ""})
    assert response["data"]["error_type"] == "bad_request"
    assert response["need_human_transfer"] is True


def test_invalid_retrieval_mode_is_bad_request():
    response = handle_campus_qa_request(
        {"query": "图书馆周末开门不？", "retrieval_mode": "not_a_real_mode"}
    )
    assert response["data"]["error_type"] == "bad_request"


def test_internal_error_does_not_leak_detail(monkeypatch, caplog):
    """P1-2：管线抛异常时，适配层只回固定 error_type，异常明细不进响应。"""
    def _boom(**kwargs):
        raise RuntimeError("/Users/secret/private/config.yaml missing")

    monkeypatch.setattr(api_adapter, "run_campus_qa_graph", _boom)
    response = handle_campus_qa_request({"query": "图书馆周末开门不？"})
    assert response["data"]["error_type"] == "internal_error"
    assert "message" not in response["data"]
    assert "secret" not in json.dumps(response, ensure_ascii=False)
    assert "secret" not in caplog.text

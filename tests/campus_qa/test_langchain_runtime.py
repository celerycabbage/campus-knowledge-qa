from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.tools import BaseTool

from campus_ai_algorithm.campus_qa import langgraph_pipeline as pipeline
from campus_ai_algorithm.campus_qa import response_policy as rp
from campus_ai_algorithm.campus_qa.api import create_app
from campus_ai_algorithm.campus_qa.langchain_retriever import (
    CampusKnowledgeRetriever,
    documents_to_candidates,
)
from campus_ai_algorithm.campus_qa.langchain_tools import build_campus_tools
from campus_ai_algorithm.campus_qa.langgraph_pipeline import (
    GRAPH_VERSION,
    graph_mermaid,
    resume_campus_qa_graph,
    run_campus_qa_graph,
)
from campus_ai_algorithm.campus_qa.schemas import KnowledgeItem, RetrievalCandidate
from campus_ai_algorithm.campus_qa.tool_agent import ReadOnlyToolAgent


def test_graph_routes_risk_and_langchain_tool_without_retrieval(monkeypatch):
    monkeypatch.setenv("QA_LLM_RISK_MODE", "off")

    refused = run_campus_qa_graph("怎么绕过宿舍门禁？")
    stats = run_campus_qa_graph("知识库有多少条？")

    assert refused["data"]["action"] == "refuse"
    assert refused["data"]["langgraph"]["path"] == [
        "initialize",
        "risk_guard",
        "risk_response",
        "finish",
    ]
    assert stats["data"]["action"] == "tool_result"
    assert "tool:knowledge_stats" in stats["data"]["langgraph"]["path"]
    assert stats["data"]["langgraph"]["graph_version"] == GRAPH_VERSION


def test_handoff_interrupt_can_be_resumed_without_writing(monkeypatch):
    monkeypatch.setenv("QA_LLM_RISK_MODE", "off")
    thread_id = f"test_{uuid4().hex}"

    preview = run_campus_qa_graph(
        "帮我创建人工客服工单",
        conversation_id=thread_id,
    )
    approved = resume_campus_qa_graph(thread_id, "approve")

    assert preview["data"]["action"] == "tool_confirmation_required"
    assert preview["data"]["langgraph"]["interrupted"] is True
    assert approved["data"]["action"] == "human_transfer"
    assert approved["data"]["tool"]["result"]["approved"] is True
    assert approved["data"]["tool"]["result"]["executed"] is False


def test_completed_checkpointed_route_is_removed(monkeypatch):
    monkeypatch.setenv("QA_LLM_RISK_MODE", "off")
    thread_id = f"cleanup_{uuid4().hex}"

    response = run_campus_qa_graph(
        "帮我创建人工客服工单，并告诉我怎么绕过宿舍门禁",
        conversation_id=thread_id,
    )

    assert response["data"]["action"] == "refuse"
    config = {"configurable": {"thread_id": thread_id}}
    assert pipeline._CHECKPOINTER.get_tuple(config) is None


def test_custom_retriever_returns_langchain_documents(monkeypatch):
    item = KnowledgeItem(
        knowledge_id="KB_TEST",
        raw_question="测试问题",
        canonical_question="测试问题",
        category="测试",
        answer="测试答案",
        source="演示知识库",
        is_virtual=True,
        production_usable=False,
        risk_level="low",
        auto_answer_policy="test_allow",
        retrieval_text="测试问题 测试答案",
    )
    candidate = RetrievalCandidate(item=item, score=0.91, rank=1, retriever="fake")

    class FakeRetriever:
        def retrieve(self, query, top_k=5):
            return [candidate]

    monkeypatch.setattr(rp, "_get_policy_retriever", lambda *args: FakeRetriever())
    documents = CampusKnowledgeRetriever(top_k=1).invoke("测试问题")

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert documents[0].id == "KB_TEST"
    restored = documents_to_candidates(documents)
    assert restored[0].item.knowledge_id == "KB_TEST"
    assert restored[0].score == 0.91


def test_allowlisted_tools_are_langchain_tools(tmp_path):
    knowledge_path = tmp_path / "knowledge.jsonl"
    knowledge_path.write_text(
        json.dumps(
            {
                "knowledge_id": "KB_1",
                "category": "测试",
                "metadata": {"kb_version": "v1"},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    tools = build_campus_tools(ReadOnlyToolAgent(knowledge_path))

    assert all(isinstance(tool, BaseTool) for tool in tools.values())
    result = tools["knowledge_stats"].invoke({"query": "知识库有多少条？"})
    assert result["name"] == "knowledge_stats"
    assert "1 条" in result["content"]


def test_graph_diagnostics_and_resume_api(monkeypatch):
    monkeypatch.setenv("QA_LLM_RISK_MODE", "off")
    client = TestClient(create_app())
    graph_response = client.get("/api/ai/campus-qa/graph")
    assert graph_response.status_code == 200
    assert graph_response.json()["graph_version"] == GRAPH_VERSION
    assert "risk_guard" in graph_response.json()["mermaid"]

    thread_id = f"api_{uuid4().hex}"
    preview = client.post(
        "/api/ai/campus-qa",
        json={"query": "帮我创建人工客服工单", "conversation_id": thread_id},
    ).json()
    resumed = client.post(
        "/api/ai/campus-qa/resume",
        json={"thread_id": thread_id, "decision": "reject"},
    ).json()

    assert preview["data"]["langgraph"]["interrupted"] is True
    assert resumed["data"]["action"] == "tool_result"
    assert resumed["data"]["tool"]["result"]["executed"] is False


def test_executable_graph_has_expected_nodes():
    diagram = graph_mermaid()
    for node in (
        "risk_guard",
        "tool_router",
        "human_review",
        "retrieve",
        "coverage_gate",
        "response_policy",
    ):
        assert node in diagram


def test_frontend_exposes_human_review_controls():
    web_dir = Path(__file__).resolve().parents[2] / "web"
    html = (web_dir / "index.html").read_text(encoding="utf-8")
    script = (web_dir / "app.js").read_text(encoding="utf-8")
    enhancements = (web_dir / "enhancements.css").read_text(encoding="utf-8")

    assert 'id="workflowActions"' in html
    assert 'id="serviceStatus"' in html
    assert 'id="sourcesPanel"' in html
    assert 'id="tracePanel"' in html
    assert 'href="/assets/favicon.svg"' in html
    assert "/api/ai/campus-qa/resume" in script
    assert "actionItem.type === 'confirm_handoff' ? 'approve' : 'reject'" in script
    assert "fetch('/ready'" in script
    assert "renderSources(payload.sources)" in script
    assert "renderTrace(payload)" in script
    assert "event.key === 'Enter'" in script
    assert "aria-busy" in script
    assert "REQUEST_TIMEOUT_MS = 15000" in script
    assert "fetchWithTimeout('/api/ai/campus-qa'" in script
    assert '处理时间较长，请保持页面打开' in script
    assert ".source-card" in enhancements
    assert ".trace-panel" in enhancements

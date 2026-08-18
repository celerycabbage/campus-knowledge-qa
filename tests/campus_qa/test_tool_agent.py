from __future__ import annotations

import json

from campus_ai_algorithm.campus_qa.response_policy import run_campus_qa_policy
from campus_ai_algorithm.campus_qa.tool_agent import ReadOnlyToolAgent, tool_response


def test_tool_agent_reports_stats(tmp_path):
    path = tmp_path / "kb.jsonl"
    rows = [
        {"category": "教务", "metadata": {"kb_version": "v1"}},
        {"category": "图书馆", "metadata": {"kb_version": "v1"}},
    ]
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    result = ReadOnlyToolAgent(path).run("知识库有多少条？")
    assert result is not None
    assert result.name == "knowledge_stats"
    assert "2 条" in result.content
    response = tool_response(result, user_id=None, conversation_id=None)
    assert response["data"]["action"] == "tool_result"
    assert response["data"]["tool"]["read_only"] is True


def test_tool_agent_does_not_match_general_questions(tmp_path):
    path = tmp_path / "kb.jsonl"
    path.write_text("", encoding="utf-8")
    assert ReadOnlyToolAgent(path).run("校园卡丢了怎么办") is None


def test_tool_agent_short_circuits_the_public_policy_pipeline():
    response = run_campus_qa_policy("知识库有多少条？", retrieval_mode="hybrid")
    assert response["data"]["action"] == "tool_result"
    assert response["data"]["tool"]["read_only"] is True
    assert "1200" in response["answer_text"]


def test_agent_builds_a_traced_category_summary(tmp_path):
    path = tmp_path / "kb.jsonl"
    rows = [
        {
            "knowledge_id": "K1",
            "category": "教务学习",
            "canonical_question": "选课时间是什么时候？",
            "metadata": {"kb_version": "v1"},
        },
        {
            "knowledge_id": "K2",
            "category": "教务学习",
            "canonical_question": "如何退课？",
            "metadata": {"kb_version": "v1"},
        },
    ]
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
        encoding="utf-8",
    )
    result = ReadOnlyToolAgent(path).run("教务学习分类有多少条，给我示例")
    assert result is not None
    assert result.name == "category_summary"
    assert result.data["count"] == 2
    assert "summary_generated" in result.steps


def test_agent_previews_but_does_not_execute_write_workflow(tmp_path):
    path = tmp_path / "kb.jsonl"
    path.write_text("", encoding="utf-8")
    result = ReadOnlyToolAgent(path).run("帮我创建人工客服工单")
    assert result is not None
    assert result.requires_confirmation is True
    assert result.data["executed"] is False
    response = tool_response(result, user_id="u1", conversation_id="c1")
    assert response["data"]["action"] == "tool_confirmation_required"
    assert response["need_user_confirmation"] is True


def test_agent_row_cache_invalidates_when_file_changes(tmp_path):
    path = tmp_path / "kb.jsonl"
    first = {"knowledge_id": "K1", "category": "教务", "metadata": {"kb_version": "v1"}}
    second = {"knowledge_id": "K2", "category": "图书馆", "metadata": {"kb_version": "v1"}}
    path.write_text(json.dumps(first, ensure_ascii=False), encoding="utf-8")
    agent = ReadOnlyToolAgent(path)
    assert "1 条" in agent.run("知识库有多少条？").content
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in (first, second)),
        encoding="utf-8",
    )
    assert "2 条" in agent.run("知识库有多少条？").content

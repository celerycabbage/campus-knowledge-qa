"""Allowlisted campus tools exposed as LangChain StructuredTool objects."""

from __future__ import annotations

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from .tool_agent import ReadOnlyToolAgent, ToolResult


class CampusToolInput(BaseModel):
    query: str = Field(description="需要执行只读校园工具的原始用户问题")


_TOOL_DESCRIPTIONS = {
    "knowledge_stats": "统计知识库条目总数和一级分类数量。",
    "knowledge_version": "读取当前知识库版本。",
    "knowledge_categories": "列出知识库一级分类及数量。",
    "category_summary": "汇总指定知识分类并返回示例。",
    "maintenance_report": "生成知识库完整性和版本一致性报告。",
    "handoff_preview": "生成转人工工单预览；必须经过人工确认，不能直接写入。",
}


def build_campus_tools(agent: ReadOnlyToolAgent) -> dict[str, BaseTool]:
    """Build one LangChain tool per deterministic allowlist entry."""
    tools: dict[str, BaseTool] = {}
    for spec in agent.tools:
        tools[spec.name] = StructuredTool.from_function(
            func=_named_tool_handler(agent, spec.name),
            name=spec.name,
            description=_TOOL_DESCRIPTIONS[spec.name],
            args_schema=CampusToolInput,
        )
    return tools


def tool_result_from_payload(payload: dict) -> ToolResult:
    """Restore a ToolResult after it has crossed a LangGraph state boundary."""
    return ToolResult(
        name=str(payload["name"]),
        content=str(payload["content"]),
        latency_ms=float(payload.get("latency_ms") or 0.0),
        steps=tuple(payload.get("steps") or ()),
        data=dict(payload.get("data") or {}),
        requires_confirmation=bool(payload.get("requires_confirmation")),
    )


def _named_tool_handler(agent: ReadOnlyToolAgent, expected_name: str):
    def invoke(query: str) -> dict:
        result = agent.run(query)
        if result is None or result.name != expected_name:
            raise ValueError("Query no longer matches the selected allowlisted tool")
        return {
            "name": result.name,
            "content": result.content,
            "latency_ms": result.latency_ms,
            "steps": list(result.steps),
            "data": dict(result.data),
            "requires_confirmation": result.requires_confirmation,
        }

    return invoke

"""Deterministic, read-only tools exposed through a bounded agent router."""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .paths import PROJECT_ROOT


@dataclass(frozen=True)
class ToolResult:
    name: str
    content: str
    latency_ms: float
    steps: tuple[str, ...] = ()
    data: dict = field(default_factory=dict)
    requires_confirmation: bool = False


@dataclass(frozen=True)
class ToolSpec:
    name: str
    patterns: tuple[str, ...]
    handler: Callable[[], str]


class ReadOnlyToolAgent:
    """Route an allowlisted query through a bounded read-only workflow."""

    def __init__(self, knowledge_path: Path | None = None) -> None:
        self.knowledge_path = knowledge_path or PROJECT_ROOT / "data" / "standard_knowledge.jsonl"
        self._cache_lock = threading.Lock()
        self._cache_mtime_ns: int | None = None
        self._cached_rows: list[dict] = []
        self.tools = (
            ToolSpec(
                "knowledge_stats",
                (r"知识库.*(多少|几条|数量|规模)", r"(多少|几条).*知识"),
                self._knowledge_stats,
            ),
            ToolSpec(
                "knowledge_version",
                (r"知识库.*版本", r"当前.*知识版本"),
                self._knowledge_version,
            ),
            ToolSpec(
                "knowledge_categories",
                (r"知识库.*(分类|类别|主题)", r"有哪些.*(分类|主题)"),
                self._knowledge_categories,
            ),
            ToolSpec(
                "category_summary",
                (r"(分类|类别).*(多少条|示例|概览)", r"(多少条|示例|概览).*(分类|类别)"),
                self._category_summary,
            ),
            ToolSpec(
                "maintenance_report",
                (r"知识库.*(维护|质量|校验)报告", r"生成.*知识库.*报告"),
                self._maintenance_report,
            ),
            ToolSpec(
                "handoff_preview",
                (r"(创建|生成|提交).*(人工|客服).*(工单|转接)", r"转人工.*工单"),
                self._handoff_preview,
            ),
        )

    def match(self, query: str) -> ToolSpec | None:
        normalized = re.sub(r"\s+", "", str(query or ""))
        for tool in self.tools:
            if any(re.search(pattern, normalized) for pattern in tool.patterns):
                return tool
        return None

    def run(self, query: str) -> ToolResult | None:
        tool = self.match(query)
        if tool is None:
            return None
        started = time.perf_counter()
        steps = ("intent_matched", "tool_allowlist_checked", "read_only_execution")
        data: dict = {}
        requires_confirmation = False
        if tool.name == "category_summary":
            content, data = self._category_summary_for_query(query)
            steps += ("category_resolved", "summary_generated")
        elif tool.name == "maintenance_report":
            content, data = self._maintenance_report_payload()
            steps += ("records_validated", "report_generated")
        elif tool.name == "handoff_preview":
            content = "已生成转人工工单预览；当前 Agent 不会直接执行写操作，请确认后由业务系统提交。"
            data = {"operation": "handoff_ticket", "executed": False}
            requires_confirmation = True
            steps += ("write_boundary_detected", "confirmation_requested")
        else:
            content = tool.handler()
        return ToolResult(
            name=tool.name,
            content=content,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            steps=steps,
            data=data,
            requires_confirmation=requires_confirmation,
        )

    def _rows(self) -> list[dict]:
        modified_ns = self.knowledge_path.stat().st_mtime_ns
        if self._cache_mtime_ns == modified_ns:
            return self._cached_rows
        with self._cache_lock:
            modified_ns = self.knowledge_path.stat().st_mtime_ns
            if self._cache_mtime_ns != modified_ns:
                self._cached_rows = [
                    json.loads(line)
                    for line in self.knowledge_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self._cache_mtime_ns = modified_ns
        return self._cached_rows

    def _knowledge_stats(self) -> str:
        rows = self._rows()
        categories = {str(row.get("category") or "未分类") for row in rows}
        return f"当前演示知识库包含 {len(rows)} 条知识，覆盖 {len(categories)} 个一级分类。"

    def _knowledge_version(self) -> str:
        rows = self._rows()
        version = "unknown"
        if rows:
            version = str((rows[0].get("metadata") or {}).get("kb_version") or "unknown")
        return f"当前知识库版本为 {version}。"

    def _knowledge_categories(self) -> str:
        counts = Counter(str(row.get("category") or "未分类") for row in self._rows())
        summary = "、".join(f"{name}（{count}）" for name, count in sorted(counts.items()))
        return f"当前知识库一级分类包括：{summary}。"

    def _category_summary(self) -> str:
        return "请在问题中给出需要查看的知识分类名称。"

    def _category_summary_for_query(self, query: str) -> tuple[str, dict]:
        rows = self._rows()
        counts = Counter(str(row.get("category") or "未分类") for row in rows)
        category = next((name for name in sorted(counts) if name in query), None)
        if category is None:
            return self._category_summary(), {"category": None, "count": 0, "samples": []}
        matching = [row for row in rows if str(row.get("category")) == category]
        samples = [str(row.get("canonical_question") or "") for row in matching[:3]]
        return (
            f"{category}分类共有 {len(matching)} 条演示知识。示例："
            + "；".join(samples),
            {"category": category, "count": len(matching), "samples": samples},
        )

    def _maintenance_report(self) -> str:
        return self._maintenance_report_payload()[0]

    def _maintenance_report_payload(self) -> tuple[str, dict]:
        rows = self._rows()
        ids = [str(row.get("knowledge_id") or "") for row in rows]
        missing_ids = sum(not value for value in ids)
        duplicate_ids = len(ids) - len(set(ids))
        versions = sorted(
            {
                str((row.get("metadata") or {}).get("kb_version") or "unknown")
                for row in rows
            }
        )
        payload = {
            "rows": len(rows),
            "missing_ids": missing_ids,
            "duplicate_ids": duplicate_ids,
            "versions": versions,
            "healthy": missing_ids == 0 and duplicate_ids == 0 and len(versions) == 1,
        }
        status = "通过" if payload["healthy"] else "需要检查"
        return (
            f"知识库维护检查{status}：共 {len(rows)} 条，缺失 ID {missing_ids} 条，"
            f"重复 ID {duplicate_ids} 条，版本数 {len(versions)}。",
            payload,
        )

    def _handoff_preview(self) -> str:
        return "生成转人工工单预览，需要用户确认。"


def tool_response(result: ToolResult, *, user_id: str | None, conversation_id: str | None) -> dict:
    """Map a tool result to the public API response contract."""
    return {
        "intent": "campus_qa",
        "answer_text": result.content,
        "confidence": 1.0,
        "data": {
            "action": (
                "tool_confirmation_required"
                if result.requires_confirmation
                else "tool_result"
            ),
            "tool": {
                "name": result.name,
                "read_only": True,
                "latency_ms": result.latency_ms,
                "steps": list(result.steps),
                "result": dict(result.data),
            },
            "user_id": user_id,
            "conversation_id": conversation_id,
        },
        "sources": [],
        "actions": (
            [
                {"type": "confirm_handoff", "label": "确认转人工"},
                {"type": "cancel", "label": "取消"},
            ]
            if result.requires_confirmation
            else [{"type": "feedback", "label": "反馈"}]
        ),
        "need_user_confirmation": result.requires_confirmation,
        "need_human_transfer": False,
        "risk_level": "low",
        "debug_trace_id": f"trace_{uuid.uuid4().hex[:12]}",
    }

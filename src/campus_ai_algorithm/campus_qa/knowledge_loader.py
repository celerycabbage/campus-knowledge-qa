"""Load and normalize standard campus QA knowledge JSONL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schemas import KnowledgeItem


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return records


def normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "yes", "y", "1", "是"}:
        return True
    if text in {"false", "no", "n", "0", "否"}:
        return False
    return False


def normalize_risk(value: Any) -> str:
    text = str(value).strip().lower()
    mapping = {
        "低": "low",
        "中": "medium",
        "高": "high",
        "low": "low",
        "medium": "medium",
        "mid": "medium",
        "high": "high",
    }
    return mapping.get(text, "medium")


def normalize_auto_policy(value: Any) -> str:
    text = str(value).strip().lower()
    if text in {"yes", "true", "1", "是"}:
        return "yes"
    if "仅限测试" in text or text == "test_only":
        return "test_only"
    if text.startswith("否") or text in {"no", "false", "0"}:
        return "no"
    return text or "no"


def normalize_source(raw: dict[str, Any]) -> str:
    """Build a traceable source string from legacy or delivery metadata."""

    explicit = raw.get("source") or raw.get("模拟来源")
    if explicit:
        return str(explicit).strip()

    metadata = raw.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    source_file = metadata.get("source_file") or raw.get("source_file")
    source_sheet = metadata.get("source_sheet") or raw.get("来源sheet")
    source_row = metadata.get("source_row_number") or raw.get("来源行号")

    source = str(source_file or "").strip()
    if source_sheet:
        source += f"#{str(source_sheet).strip()}"
    if source_row is not None and str(source_row).strip():
        source += f":{str(source_row).strip()}"
    return source


def normalize_item(raw: dict[str, Any]) -> KnowledgeItem:
    category = raw.get("category") or raw.get("一级分类") or raw.get("分类") or ""
    raw_question = raw.get("raw_question") or raw.get("原始问题") or ""
    canonical_question = raw.get("canonical_question") or raw.get("标准问题") or ""
    answer = raw.get("answer") or raw.get("标准答案") or ""
    source = normalize_source(raw)
    raw_auto_policy = raw.get("auto_answer_policy") or raw.get("是否可自动回答")
    if not raw_auto_policy and source and isinstance(raw.get("metadata"), dict):
        # Metadata-only evaluation deliveries are allowed for local/test answers,
        # while production remains blocked by ``production_usable=False``.
        raw_auto_policy = "test_only"
    retrieval_text = raw.get("retrieval_text") or (
        f"分类：{category}\n"
        f"原始问题：{raw_question}\n"
        f"标准问题：{canonical_question}\n"
        f"答案摘要：{answer}"
    )
    return KnowledgeItem(
        knowledge_id=str(raw.get("knowledge_id") or raw.get("id") or ""),
        raw_question=str(raw_question),
        canonical_question=str(canonical_question),
        category=str(category),
        answer=str(answer),
        source=str(source),
        is_virtual=normalize_bool(raw.get("is_virtual") or raw.get("是否虚拟数据")),
        production_usable=normalize_bool(
            raw.get("production_usable") or raw.get("是否可生产使用")
        ),
        risk_level=normalize_risk(raw.get("risk_level") or raw.get("风险等级")),
        auto_answer_policy=normalize_auto_policy(raw_auto_policy),
        retrieval_text=str(retrieval_text),
    )


def load_knowledge(path: Path) -> list[KnowledgeItem]:
    items = [normalize_item(record) for record in load_jsonl(path)]
    clean_items: list[KnowledgeItem] = []
    for item in items:
        if not item.knowledge_id or not item.canonical_question or not item.answer:
            continue
        clean_items.append(item)
    return clean_items

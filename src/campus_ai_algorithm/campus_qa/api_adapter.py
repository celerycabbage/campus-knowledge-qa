"""API boundary adapter for the LangGraph campus QA runtime."""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any

from campus_ai_algorithm.campus_qa.langgraph_pipeline import (
    resume_campus_qa_graph,
    run_campus_qa_graph,
)

_LOGGER = logging.getLogger("campus_qa.api")


REQUIRED_RESPONSE_KEYS = {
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

def handle_campus_qa_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a request payload and call the campus QA service.

    Args:
        payload: Raw request body from the API layer.

    Returns:
        Unified campus QA response JSON.
    """
    try:
        query = _required_query(payload)
        _reject_removed_retrieval_mode(payload.get("retrieval_mode"))
        _reject_client_environment(payload.get("environment"))
        return run_campus_qa_graph(
            query=query,
            environment=_runtime_environment(),
            top_k=_normalize_top_k(payload.get("top_k", 5)),
            retrieval_mode=_runtime_retrieval_mode(),
            user_id=_optional_str(payload.get("user_id")),
            conversation_id=_optional_str(payload.get("conversation_id")),
        )
    except ValueError as error:
        _LOGGER.info(
            "campus_qa bad_request error_type=%s",
            type(error).__name__,
        )
        return _fallback_response("bad_request")
    except Exception as error:
        _LOGGER.warning(
            "campus_qa internal_error error_type=%s",
            type(error).__name__,
        )
        return _fallback_response("internal_error")


def resume_campus_qa_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and resume a LangGraph human-review interrupt."""
    try:
        thread_id = _required_thread_id(payload.get("thread_id"))
        decision = _required_resume_decision(payload.get("decision"))
        return resume_campus_qa_graph(thread_id, decision)
    except ValueError as error:
        _LOGGER.info("campus_qa resume bad_request error_type=%s", type(error).__name__)
        return _fallback_response("bad_request")
    except Exception as error:
        _LOGGER.warning(
            "campus_qa resume internal_error error_type=%s",
            type(error).__name__,
        )
        return _fallback_response("internal_error")


def assert_response_contract(response: dict[str, Any]) -> list[str]:
    """Return contract failures for a campus QA API response.

    Args:
        response: Response JSON returned by the adapter or service.

    Returns:
        A list of human-readable contract failures. Empty means valid.
    """
    failures: list[str] = []
    missing = sorted(REQUIRED_RESPONSE_KEYS - response.keys())
    if missing:
        failures.append(f"missing top-level keys: {missing}")
    if response.get("intent") != "campus_qa":
        failures.append("intent must be campus_qa")
    if not isinstance(response.get("data"), dict):
        failures.append("data must be an object")
    if not isinstance(response.get("sources"), list):
        failures.append("sources must be a list")
    if not isinstance(response.get("actions"), list):
        failures.append("actions must be a list")
    return failures


def _required_query(payload: dict[str, Any]) -> str:
    query = str(payload.get("query", "")).strip()
    if not query:
        raise ValueError("query is required")
    return query


def _normalize_top_k(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 5
    return max(1, min(parsed, 20))


def _reject_removed_retrieval_mode(value: Any) -> None:
    """Reject client-side retrieval selection; runtime owns the backend."""
    if value is not None:
        raise ValueError(
            "retrieval_mode is a server-side setting"
        )


def _runtime_retrieval_mode() -> str:
    mode = os.getenv("QA_RETRIEVAL_MODE", "hybrid").strip().lower()
    return mode if mode in {"bge_only", "hybrid"} else "hybrid"


def _reject_client_environment(value: Any) -> None:
    """Keep policy environment under deployment control."""
    if value is not None:
        raise ValueError("environment is a server-side setting")


def _runtime_environment() -> str:
    environment = os.getenv("QA_ENVIRONMENT", "test").strip().lower()
    return environment if environment in {"test", "production"} else "test"


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _required_thread_id(value: Any) -> str:
    thread_id = str(value or "").strip()
    if not thread_id or len(thread_id) > 128:
        raise ValueError("valid thread_id is required")
    return thread_id


def _required_resume_decision(value: Any) -> str:
    decision = str(value or "").strip().lower()
    if decision not in {"approve", "reject"}:
        raise ValueError("decision must be approve or reject")
    return decision


def _fallback_response(error_type: str) -> dict[str, Any]:
    """Return a stable boundary error without exposing exception details."""
    return {
        "intent": "campus_qa",
        "answer_text": "服务暂时不可用，请稍后重试或转人工。",
        "confidence": 0.0,
        "data": {
            "error_type": error_type,
        },
        "sources": [],
        "actions": [
            {"type": "human_transfer", "label": "转人工"},
        ],
        "need_user_confirmation": False,
        "need_human_transfer": True,
        "risk_level": "medium",
        "debug_trace_id": f"trace_{uuid.uuid4().hex[:12]}",
    }

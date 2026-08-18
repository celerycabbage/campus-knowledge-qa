"""Thread-safe application metrics with Prometheus exposition."""

from __future__ import annotations

import json
import threading
from typing import Any

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

_COUNTS: dict[str, int] = {}
_LOCK = threading.Lock()

EVENTS = Counter(
    "campus_qa_events_total",
    "Bounded Campus QA policy and tool events.",
    ("event", "labels"),
)
LATENCY = Histogram(
    "campus_qa_request_latency_seconds",
    "End-to-end Campus QA policy latency.",
    ("action", "fallback_used"),
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16),
)


def increment_metric(metric: str, **labels: str) -> None:
    """Increment both the compatibility snapshot and Prometheus counter."""
    label_text = ",".join(f"{key}={value}" for key, value in sorted(labels.items()))
    compatibility_key = metric + "".join(
        f"|{key}={value}" for key, value in sorted(labels.items())
    )
    with _LOCK:
        _COUNTS[compatibility_key] = _COUNTS.get(compatibility_key, 0) + 1
    EVENTS.labels(event=metric, labels=label_text).inc()


def metrics_snapshot() -> dict[str, int]:
    """Return the stable JSON snapshot used by tests and local diagnostics."""
    with _LOCK:
        return dict(_COUNTS)


def observe_response(response: dict[str, Any], *, fallback_used: bool) -> None:
    data = response.get("data") or {}
    try:
        latency_seconds = max(0.0, float(data.get("latency_ms") or 0.0) / 1000)
    except (TypeError, ValueError):
        latency_seconds = 0.0
    LATENCY.labels(
        action=str(data.get("action") or "unknown"),
        fallback_used=str(bool(fallback_used)).lower(),
    ).observe(latency_seconds)


def prometheus_payload() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST


def safe_log_payload(response: dict[str, Any], *, fallback_used: bool) -> str:
    """Serialize a decision without query text, answer text or local paths."""
    data = response.get("data") or {}
    return json.dumps(
        {
            "trace_id": response.get("debug_trace_id"),
            "final_action": data.get("action"),
            "risk_action": (data.get("risk_decision") or {}).get("risk_action"),
            "coverage_action": (data.get("coverage_decision") or {}).get(
                "coverage_action"
            ),
            "reason_codes": (data.get("response_policy") or {}).get("reason_codes"),
            "response_policy_version": (data.get("response_policy") or {}).get(
                "policy_version"
            ),
            "latency_ms": data.get("latency_ms"),
            "fallback_used": fallback_used,
        },
        ensure_ascii=False,
    )

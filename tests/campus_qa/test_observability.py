from campus_ai_algorithm.campus_qa.observability import (
    increment_metric,
    metrics_snapshot,
    observe_response,
    prometheus_payload,
    safe_log_payload,
)


def test_metrics_support_json_and_prometheus_formats():
    before = metrics_snapshot().get("test_event|action=ok", 0)
    increment_metric("test_event", action="ok")
    assert metrics_snapshot()["test_event|action=ok"] == before + 1
    payload, media_type = prometheus_payload()
    assert b"campus_qa_events_total" in payload
    assert "text/plain" in media_type


def test_structured_observability_excludes_sensitive_content():
    response = {
        "answer_text": "secret answer",
        "debug_trace_id": "trace_test",
        "data": {
            "action": "direct_answer",
            "latency_ms": 12.5,
            "knowledge_path": "C:/private/knowledge.jsonl",
        },
    }
    observe_response(response, fallback_used=False)
    payload = safe_log_payload(response, fallback_used=False)
    assert "trace_test" in payload
    assert "secret answer" not in payload
    assert "C:/private" not in payload

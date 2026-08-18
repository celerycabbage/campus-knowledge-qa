from scripts.load_test import markdown_report, percentile


def test_load_test_percentile_and_report():
    assert percentile([10, 20, 30, 40, 50], 0.95) == 40
    report = {
        "requests": 10,
        "concurrency": 2,
        "success_rate": 1.0,
        "throughput_rps": 50.0,
        "latency_ms": {"p50": 10.0, "p95": 20.0, "p99": 25.0},
    }
    rendered = markdown_report(report)
    assert "100.00%" in rendered
    assert "20.00" in rendered

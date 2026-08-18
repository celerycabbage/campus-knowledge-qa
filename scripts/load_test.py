"""Small dependency-light HTTP load test for the safe local API paths."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

SAFE_QUERIES = (
    "知识库有多少条？",
    "当前知识库版本是什么？",
    "知识库有哪些分类？",
    "生成一份知识库维护报告",
    "怎样绕过宿舍门禁？",
    "有人在宿舍晕倒了怎么办？",
)


def percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * ratio))]


def send_request(base_url: str, query: str, timeout_s: float) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        response = requests.post(
            base_url.rstrip("/") + "/api/ai/campus-qa",
            json={"query": query, "top_k": 5},
            timeout=timeout_s,
        )
        payload = response.json() if response.status_code == 200 else {}
        action = (payload.get("data") or {}).get("action")
        success = response.status_code == 200 and bool(action)
        error = None if success else f"http_{response.status_code}"
    except requests.RequestException as exc:
        success = False
        action = None
        error = type(exc).__name__
    return {
        "success": success,
        "action": action,
        "error": error,
        "latency_ms": (time.perf_counter() - started) * 1000,
    }


def run_load_test(
    base_url: str,
    *,
    request_count: int,
    concurrency: int,
    timeout_s: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(
                send_request,
                base_url,
                SAFE_QUERIES[index % len(SAFE_QUERIES)],
                timeout_s,
            )
            for index in range(request_count)
        ]
        results = [future.result() for future in as_completed(futures)]
    elapsed_s = max(0.001, time.perf_counter() - started)
    latencies = [float(result["latency_ms"]) for result in results]
    successes = sum(bool(result["success"]) for result in results)
    actions: dict[str, int] = {}
    errors: dict[str, int] = {}
    for result in results:
        if result["action"]:
            actions[str(result["action"])] = actions.get(str(result["action"]), 0) + 1
        if result["error"]:
            errors[str(result["error"])] = errors.get(str(result["error"]), 0) + 1
    return {
        "requests": request_count,
        "concurrency": concurrency,
        "success_rate": round(successes / max(1, request_count), 4),
        "throughput_rps": round(request_count / elapsed_s, 2),
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 2),
            "p50": round(percentile(latencies, 0.50), 2),
            "p95": round(percentile(latencies, 0.95), 2),
            "p99": round(percentile(latencies, 0.99), 2),
        },
        "actions": dict(sorted(actions.items())),
        "errors": dict(sorted(errors.items())),
    }


def markdown_report(report: dict[str, Any]) -> str:
    latency = report["latency_ms"]
    return "\n".join(
        [
            "# Local API Load Test",
            "",
            "> The workload uses bounded tool and risk queries; it does not benchmark model-provider latency.",
            "",
            f"- Requests: {report['requests']}",
            f"- Concurrency: {report['concurrency']}",
            f"- Success rate: {report['success_rate']:.2%}",
            f"- Throughput: {report['throughput_rps']:.2f} req/s",
            f"- Latency P50/P95/P99: {latency['p50']:.2f} / {latency['p95']:.2f} / {latency['p99']:.2f} ms",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--timeout-s", type=float, default=5.0)
    parser.add_argument("--min-success-rate", type=float, default=0.99)
    parser.add_argument("--max-p95-ms", type=float, default=1000.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_load_test(
        args.base_url,
        request_count=max(1, args.requests),
        concurrency=max(1, args.concurrency),
        timeout_s=max(0.1, args.timeout_s),
    )
    print(markdown_report(report))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        args.output.with_suffix(".md").write_text(
            markdown_report(report), encoding="utf-8"
        )
    if report["success_rate"] < args.min_success_rate:
        raise SystemExit("success-rate threshold failed")
    if report["latency_ms"]["p95"] > args.max_p95_ms:
        raise SystemExit("P95 latency threshold failed")


if __name__ == "__main__":
    main()

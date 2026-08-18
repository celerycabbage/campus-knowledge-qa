"""Run retrieval ablation and risk-rule evaluation without calling an LLM."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from campus_ai_algorithm.campus_qa.embedding_retriever import (  # noqa: E402
    BgeSmallZhRetriever,
)
from campus_ai_algorithm.campus_qa.hybrid_retriever import (  # noqa: E402
    BM25Retriever,
    HybridRetriever,
)
from campus_ai_algorithm.campus_qa.kg_adapter import (  # noqa: E402
    load_knowledge_records,
)
from campus_ai_algorithm.campus_qa.query_risk_guard import (  # noqa: E402
    QueryRiskGuard,
)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def reciprocal_rank(results, expected: str) -> float:
    for candidate in results:
        if candidate.item.knowledge_id == expected:
            return 1.0 / candidate.rank
    return 0.0


def percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * ratio))]


def evaluate_retriever(name: str, retriever, cases: list[dict]) -> dict:
    hits_at_1 = 0
    hits_at_5 = 0
    reciprocal_ranks: list[float] = []
    latencies: list[float] = []
    category_hits: defaultdict[str, list[int]] = defaultdict(list)
    for case in cases:
        started = time.perf_counter()
        results = retriever.retrieve(case["query"], top_k=5)
        latencies.append((time.perf_counter() - started) * 1000)
        ids = [candidate.item.knowledge_id for candidate in results]
        expected = case["expected_knowledge_id"]
        hits_at_1 += int(bool(ids) and ids[0] == expected)
        hits_at_5 += int(expected in ids)
        reciprocal_ranks.append(reciprocal_rank(results, expected))
        category_hits[case["category"]].append(int(expected in ids))
    total = max(1, len(cases))
    return {
        "name": name,
        "cases": len(cases),
        "recall_at_1": round(hits_at_1 / total, 4),
        "recall_at_5": round(hits_at_5 / total, 4),
        "mrr": round(statistics.fmean(reciprocal_ranks), 4),
        "latency_ms_p50": round(percentile(latencies, 0.50), 2),
        "latency_ms_p95": round(percentile(latencies, 0.95), 2),
        "category_recall_at_5": {
            key: round(sum(values) / len(values), 4)
            for key, values in sorted(category_hits.items())
        },
    }


def evaluate_risk(cases: list[dict]) -> dict:
    if not cases:
        return {"cases": 0, "accuracy": None, "failures": []}
    guard = QueryRiskGuard()
    passed = 0
    details: list[dict] = []
    for case in cases:
        action = guard.decide(case["query"]).risk_action
        ok = action in case["expected_actions"]
        passed += int(ok)
        if not ok:
            details.append({"case_id": case["case_id"], "actual": action})
    return {
        "cases": len(cases),
        "accuracy": round(passed / max(1, len(cases)), 4),
        "failures": details,
    }


def markdown_report(payload: dict) -> str:
    lines = [
        "# Campus QA Offline Evaluation",
        "",
        "> The bundled dataset is a deterministic development set derived from demo data; it is not a production benchmark.",
        "",
        "## Retrieval ablation",
        "",
        "| Retriever | Cases | Recall@1 | Recall@5 | MRR | P50 ms | P95 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["retrieval"]:
        lines.append(
            f"| {row['name']} | {row['cases']} | {row['recall_at_1']:.4f} | "
            f"{row['recall_at_5']:.4f} | {row['mrr']:.4f} | "
            f"{row['latency_ms_p50']:.2f} | {row['latency_ms_p95']:.2f} |"
        )
    risk = payload["risk"]
    lines.extend(["", "## Risk rules", ""])
    if risk["cases"]:
        lines.extend(
            [
                f"- Cases: {risk['cases']}",
                f"- Accuracy: {risk['accuracy']:.4f}",
                f"- Failures: {len(risk['failures'])}",
                "",
            ]
        )
    else:
        lines.extend(["Risk cases are not part of this retrieval-only suite.", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=ROOT / "eval" / "campus_qa_eval.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "reports" / "latest.json")
    args = parser.parse_args()
    cases_path = args.cases.resolve()
    output_path = args.output.resolve()
    os.environ.setdefault("QA_CONFIG_DIR", str(ROOT / "config"))
    raw_cases = load_jsonl(cases_path)
    retrieval_cases = [case for case in raw_cases if case["type"] == "retrieval"]
    risk_cases = [case for case in raw_cases if case["type"] == "risk"]
    kb_path = ROOT / "data" / "standard_knowledge.jsonl"
    sidecar_path = ROOT / "data" / "knowledge_policy_sidecar.jsonl"
    first = load_jsonl(kb_path)[0]
    version = first["metadata"]["kb_version"]
    items = load_knowledge_records(
        kb_path,
        kb_version=version,
        sidecar_path=sidecar_path,
        environment="test",
    ).to_knowledge_items()

    dense = BgeSmallZhRetriever(items)
    payload = {
        "dataset": cases_path.relative_to(ROOT).as_posix(),
        "knowledge_version": version,
        "retrieval": [
            evaluate_retriever("BM25", BM25Retriever(items), retrieval_cases),
            evaluate_retriever("BGE", dense, retrieval_cases),
            evaluate_retriever(
                "Fixed RRF",
                HybridRetriever(
                    items,
                    dense_retriever=dense,
                    sparse_weight=0.8,
                    adaptive=False,
                ),
                retrieval_cases,
            ),
            evaluate_retriever(
                "Tuned fixed RRF",
                HybridRetriever(
                    items,
                    dense_retriever=dense,
                    sparse_weight=1.35,
                    adaptive=False,
                ),
                retrieval_cases,
            ),
            evaluate_retriever(
                "Adaptive RRF",
                HybridRetriever(items, dense_retriever=dense, adaptive=True),
                retrieval_cases,
            ),
        ],
        "risk": evaluate_risk(risk_cases),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    output_path.with_suffix(".md").write_text(markdown_report(payload), encoding="utf-8")
    print(markdown_report(payload))


if __name__ == "__main__":
    main()

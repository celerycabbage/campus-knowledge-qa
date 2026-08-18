"""Grid-search fixed RRF sparse weights using cached dense/sparse rankings."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from campus_ai_algorithm.campus_qa.embedding_retriever import BgeSmallZhRetriever
from campus_ai_algorithm.campus_qa.hybrid_retriever import BM25Retriever
from campus_ai_algorithm.campus_qa.kg_adapter import load_knowledge_records

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = (0.6, 0.8, 1.0, 1.2, 1.35, 1.55, 1.8, 2.0)


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def fuse_ids(dense, sparse, *, sparse_weight: float, rrf_k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for candidate in dense:
        identifier = candidate.item.knowledge_id
        scores[identifier] = scores.get(identifier, 0.0) + 1.0 / (
            rrf_k + candidate.rank
        )
    for candidate in sparse:
        identifier = candidate.item.knowledge_id
        scores[identifier] = scores.get(identifier, 0.0) + sparse_weight / (
            rrf_k + candidate.rank
        )
    return sorted(scores, key=lambda identifier: (-scores[identifier], identifier))


def score_weight(cached: list[tuple[str, list, list]], sparse_weight: float) -> dict:
    ranks: list[float] = []
    hits_one = 0
    hits_five = 0
    for expected, dense, sparse in cached:
        ids = fuse_ids(dense, sparse, sparse_weight=sparse_weight)
        rank = ids.index(expected) + 1 if expected in ids else 0
        hits_one += int(rank == 1)
        hits_five += int(0 < rank <= 5)
        ranks.append(1.0 / rank if rank else 0.0)
    total = max(1, len(cached))
    return {
        "dense_weight": 1.0,
        "sparse_weight": sparse_weight,
        "recall_at_1": round(hits_one / total, 4),
        "recall_at_5": round(hits_five / total, 4),
        "mrr": round(statistics.fmean(ranks), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=ROOT / "eval" / "campus_qa_eval.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "reports" / "rrf_tuning.json")
    args = parser.parse_args()
    cases = [case for case in load_jsonl(args.cases.resolve()) if case["type"] == "retrieval"]
    kb_path = ROOT / "data" / "standard_knowledge.jsonl"
    first = load_jsonl(kb_path)[0]
    version = first["metadata"]["kb_version"]
    items = load_knowledge_records(
        kb_path,
        kb_version=version,
        sidecar_path=ROOT / "data" / "knowledge_policy_sidecar.jsonl",
        environment="test",
    ).to_knowledge_items()
    dense = BgeSmallZhRetriever(items)
    sparse = BM25Retriever(items)
    cached = [
        (
            case["expected_knowledge_id"],
            dense.retrieve(case["query"], top_k=40),
            sparse.retrieve(case["query"], top_k=40),
        )
        for case in cases
    ]
    results = [score_weight(cached, weight) for weight in WEIGHTS]
    best = max(results, key=lambda row: (row["recall_at_1"], row["recall_at_5"], row["mrr"]))
    payload = {
        "dataset": args.cases.resolve().relative_to(ROOT).as_posix(),
        "selection_metric": ["recall_at_1", "recall_at_5", "mrr"],
        "best": best,
        "results": results,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Fixed RRF Weight Search",
        "",
        "| Dense weight | Sparse weight | Recall@1 | Recall@5 | MRR |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {row['dense_weight']:.2f} | {row['sparse_weight']:.2f} | "
        f"{row['recall_at_1']:.4f} | {row['recall_at_5']:.4f} | {row['mrr']:.4f} |"
        for row in results
    )
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(best, ensure_ascii=False))


if __name__ == "__main__":
    main()

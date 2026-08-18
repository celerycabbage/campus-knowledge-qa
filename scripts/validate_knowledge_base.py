"""Validate JSONL syntax and the knowledge-to-policy one-to-one contract."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB_PATH = ROOT / "data" / "standard_knowledge.jsonl"
SIDECAR_PATH = ROOT / "data" / "knowledge_policy_sidecar.jsonl"
REQUIRED_KB_FIELDS = {
    "knowledge_id",
    "category",
    "secondary_category",
    "canonical_question",
    "answer",
    "retrieval_text",
    "metadata",
}
REQUIRED_POLICY_FIELDS = {
    "kb_version",
    "knowledge_id",
    "source_status",
    "officially_verified",
    "answer_environment",
    "answer_policy",
    "knowledge_risk_level",
}


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path.name}:{line_number}: invalid JSON: {error}") from error
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}:{line_number}: expected a JSON object")
        rows.append(row)
    return rows


def require_fields(rows: list[dict], fields: set[str], source: str) -> None:
    for index, row in enumerate(rows, start=1):
        missing = sorted(field for field in fields if field not in row)
        if missing:
            raise ValueError(f"{source}:{index}: missing fields {missing}")


def unique(values: list[str], label: str) -> None:
    duplicates = sorted(value for value, count in Counter(values).items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate {label}: {duplicates[:5]}")


def main() -> None:
    knowledge = load_jsonl(KB_PATH)
    policies = load_jsonl(SIDECAR_PATH)
    require_fields(knowledge, REQUIRED_KB_FIELDS, KB_PATH.name)
    require_fields(policies, REQUIRED_POLICY_FIELDS, SIDECAR_PATH.name)
    knowledge_ids = [str(row["knowledge_id"]) for row in knowledge]
    policy_ids = [str(row["knowledge_id"]) for row in policies]
    unique(knowledge_ids, "knowledge_id in knowledge base")
    unique(policy_ids, "knowledge_id in sidecar")
    if set(knowledge_ids) != set(policy_ids):
        missing_policy = sorted(set(knowledge_ids) - set(policy_ids))[:5]
        missing_knowledge = sorted(set(policy_ids) - set(knowledge_ids))[:5]
        raise ValueError(
            f"knowledge-policy ID mismatch: missing_policy={missing_policy}, "
            f"missing_knowledge={missing_knowledge}"
        )
    knowledge_versions = {
        str((row.get("metadata") or {}).get("kb_version") or "") for row in knowledge
    }
    policy_versions = {str(row["kb_version"]) for row in policies}
    if "" in knowledge_versions or knowledge_versions != policy_versions or len(knowledge_versions) != 1:
        raise ValueError(
            f"version mismatch: knowledge={sorted(knowledge_versions)}, "
            f"policy={sorted(policy_versions)}"
        )
    print(
        f"Knowledge validation passed: rows={len(knowledge)}, "
        f"version={next(iter(knowledge_versions))}"
    )


if __name__ == "__main__":
    main()

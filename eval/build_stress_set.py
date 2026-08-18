"""Build a deterministic synthetic stress set without claiming human labels."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB_PATH = ROOT / "data" / "standard_knowledge.jsonl"
OUTPUT_PATH = ROOT / "eval" / "campus_qa_stress.jsonl"
PER_CATEGORY = 50

REPLACEMENTS = (
    ("如何", "咋"),
    ("怎么", "咋"),
    ("是否", "能不能"),
    ("可以", "能不能"),
    ("什么", "啥"),
    ("申请", "办理"),
    ("查询", "查一下"),
    ("开放时间", "啥时候开"),
)

TYPO_REPLACEMENTS = (
    ("校园", "校圆"),
    ("宿舍", "宿社"),
    ("账号", "帐号"),
    ("证明", "证名"),
    ("预约", "预悦"),
    ("图书馆", "图书管"),
)


def load_rows() -> list[dict]:
    return [
        json.loads(line)
        for line in KB_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def colloquial(question: str) -> str:
    value = question.rstrip("？?。 ")
    for source, target in REPLACEMENTS:
        if source in value:
            value = value.replace(source, target, 1)
            break
    return f"想问下，{value}呀？"


def typo(question: str) -> str:
    value = question
    for source, target in TYPO_REPLACEMENTS:
        if source in value:
            return value.replace(source, target, 1)
    characters = list(value)
    for index, character in enumerate(characters):
        if "\u4e00" <= character <= "\u9fff" and index > 1:
            del characters[index]
            break
    return "".join(characters)


def noisy(question: str) -> str:
    value = re.sub(r"[？?。]", "", question)
    midpoint = max(1, len(value) // 2)
    return f"麻烦问下 {value[:midpoint]}... {value[midpoint:]} 这个咋处理"


def main() -> None:
    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in load_rows():
        by_category[str(row["category"])].append(row)

    transforms = (("colloquial", colloquial), ("typo", typo), ("noise", noisy))
    cases: list[dict] = []
    for category in sorted(by_category):
        rows = sorted(by_category[category], key=lambda row: str(row["knowledge_id"]))
        for index, row in enumerate(rows[:PER_CATEGORY]):
            challenge_type, transform = transforms[index % len(transforms)]
            cases.append(
                {
                    "case_id": f"stress_{len(cases) + 1:04d}",
                    "type": "retrieval",
                    "query": transform(str(row["canonical_question"])),
                    "expected_knowledge_id": row["knowledge_id"],
                    "category": category,
                    "challenge_type": challenge_type,
                    "label_source": "synthetic_perturbation",
                }
            )

    OUTPUT_PATH.write_text(
        "\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(cases)} synthetic stress cases to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

"""Coverage decisions for campus QA retrieval candidates.

The gate answers a question that retrieval alone cannot answer: whether the
best available candidate is reliable enough for a direct response, useful only
as a related reference, or too weak to show at all.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .paths import campus_qa_config_path
from .schemas import RetrievalCandidate
from .text_normalizer import missing_query_signal_terms, query_signal_terms

DIRECT_ANSWER = "direct_answer"
RELATED_ONLY = "related_only"
NO_COVERAGE = "no_coverage"
VALID_COVERAGE_ACTIONS = {DIRECT_ANSWER, RELATED_ONLY, NO_COVERAGE}


@dataclass(frozen=True)
class CoverageConfig:
    """Versioned thresholds used by :class:`CoverageGate`."""

    version: str
    direct_min_top1_score: float
    direct_min_margin: float
    related_min_top1_score: float
    direct_min_signal_coverage: float = 0.0
    direct_min_same_category_ratio: float = 0.0
    direct_min_candidates: int = 2
    canonical_override_min_margin: float | None = None
    canonical_override_min_bigram_recall: float | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> CoverageConfig:
        direct = raw.get("direct") or {}
        related = raw.get("related") or {}
        config = cls(
            version=str(raw.get("version") or "").strip(),
            direct_min_top1_score=float(direct["min_top1_score"]),
            direct_min_margin=float(direct["min_top1_top2_margin"]),
            related_min_top1_score=float(related["min_top1_score"]),
            direct_min_signal_coverage=float(
                direct.get("min_query_signal_coverage", 0.0)
            ),
            direct_min_same_category_ratio=float(
                direct.get("min_same_category_ratio", 0.0)
            ),
            direct_min_candidates=int(direct.get("min_candidates", 2)),
            canonical_override_min_margin=_optional_float(
                direct.get("canonical_override_min_margin")
            ),
            canonical_override_min_bigram_recall=_optional_float(
                direct.get("canonical_override_min_bigram_recall")
            ),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if not self.version:
            raise ValueError("Coverage config requires a non-empty version.")
        bounded = {
            "direct.min_top1_score": self.direct_min_top1_score,
            "direct.min_top1_top2_margin": self.direct_min_margin,
            "related.min_top1_score": self.related_min_top1_score,
            "direct.min_query_signal_coverage": self.direct_min_signal_coverage,
            "direct.min_same_category_ratio": self.direct_min_same_category_ratio,
        }
        optional_bounded = {
            "direct.canonical_override_min_margin": (
                self.canonical_override_min_margin
            ),
            "direct.canonical_override_min_bigram_recall": (
                self.canonical_override_min_bigram_recall
            ),
        }
        bounded.update(
            {
                name: value
                for name, value in optional_bounded.items()
                if value is not None
            }
        )
        for name, value in bounded.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}.")
        if self.related_min_top1_score > self.direct_min_top1_score:
            raise ValueError(
                "related.min_top1_score cannot exceed direct.min_top1_score."
            )
        if self.direct_min_candidates < 1:
            raise ValueError("direct.min_candidates must be at least 1.")


@dataclass(frozen=True)
class CoverageFeatures:
    """Inspectable features extracted from a ranked candidate list."""

    candidate_count: int
    top1_score: float
    top2_score: float
    top1_top2_margin: float
    top3_score_mean: float
    top3_score_std: float
    query_signal_count: int
    missing_query_signal_count: int
    query_signal_coverage: float
    same_category_ratio: float
    canonical_bigram_recall: float = 0.0

    def to_dict(self) -> dict[str, int | float]:
        return {
            "candidate_count": self.candidate_count,
            "top1_score": round(self.top1_score, 6),
            "top2_score": round(self.top2_score, 6),
            "top1_top2_margin": round(self.top1_top2_margin, 6),
            "top3_score_mean": round(self.top3_score_mean, 6),
            "top3_score_std": round(self.top3_score_std, 6),
            "query_signal_count": self.query_signal_count,
            "missing_query_signal_count": self.missing_query_signal_count,
            "query_signal_coverage": round(self.query_signal_coverage, 6),
            "same_category_ratio": round(self.same_category_ratio, 6),
            "canonical_bigram_recall": round(self.canonical_bigram_recall, 6),
        }


@dataclass(frozen=True)
class CoverageDecision:
    """Three-way coverage decision consumed by a later response policy."""

    coverage_action: str
    confidence: float
    threshold_version: str
    features: CoverageFeatures
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.coverage_action not in VALID_COVERAGE_ACTIONS:
            raise ValueError(f"Unsupported coverage action: {self.coverage_action}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "coverage_action": self.coverage_action,
            "confidence": round(self.confidence, 4),
            "threshold_version": self.threshold_version,
            "features": self.features.to_dict(),
            "reason_codes": list(self.reason_codes),
        }


class CoverageGate:
    """Apply a versioned three-way policy to retrieval candidates."""

    def __init__(self, config: CoverageConfig):
        config.validate()
        self.config = config

    @classmethod
    def from_config_path(cls, path: str | Path) -> CoverageGate:
        return cls(load_coverage_config(path))

    @classmethod
    def from_default_config(cls) -> CoverageGate:
        return cls.from_config_path(default_coverage_config_path())

    def decide(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
    ) -> CoverageDecision:
        features = extract_coverage_features(query, candidates)
        if not query.strip():
            return self._decision(
                NO_COVERAGE,
                1.0,
                features,
                ("empty_query",),
            )
        if not candidates:
            return self._decision(
                NO_COVERAGE,
                1.0,
                features,
                ("no_retrieval_candidates",),
            )

        direct_failures = self._direct_failures(features)
        if not direct_failures:
            return self._decision(
                DIRECT_ANSWER,
                features.top1_score,
                features,
                ("direct_thresholds_passed",),
            )
        if self._canonical_override_applies(features, direct_failures):
            return self._decision(
                DIRECT_ANSWER,
                features.top1_score,
                features,
                ("direct_canonical_match_override",),
            )

        if features.top1_score >= self.config.related_min_top1_score:
            return self._decision(
                RELATED_ONLY,
                features.top1_score,
                features,
                tuple(direct_failures) + ("related_score_passed",),
            )

        return self._decision(
            NO_COVERAGE,
            max(0.0, min(1.0, 1.0 - features.top1_score)),
            features,
            tuple(direct_failures) + ("related_score_not_met",),
        )

    def _direct_failures(self, features: CoverageFeatures) -> list[str]:
        failures: list[str] = []
        if features.candidate_count < self.config.direct_min_candidates:
            failures.append("not_enough_candidates_for_direct")
        if features.top1_score < self.config.direct_min_top1_score:
            failures.append("direct_score_not_met")
        if features.top1_top2_margin < self.config.direct_min_margin:
            failures.append("direct_margin_not_met")
        if features.query_signal_coverage < self.config.direct_min_signal_coverage:
            failures.append("query_signal_coverage_not_met")
        if features.same_category_ratio < self.config.direct_min_same_category_ratio:
            failures.append("same_category_ratio_not_met")
        return failures

    def _canonical_override_applies(
        self,
        features: CoverageFeatures,
        failures: list[str],
    ) -> bool:
        min_margin = self.config.canonical_override_min_margin
        min_recall = self.config.canonical_override_min_bigram_recall
        return (
            min_margin is not None
            and min_recall is not None
            # A single, high-confidence canonical match has no meaningful
            # Top1-Top2 comparison.  Do not withhold its answer merely
            # because the candidate-count guard expects a second result.
            and failures
            in (["direct_margin_not_met"], ["not_enough_candidates_for_direct"])
            and features.top1_top2_margin >= min_margin
            and features.canonical_bigram_recall >= min_recall
        )

    def _decision(
        self,
        action: str,
        confidence: float,
        features: CoverageFeatures,
        reasons: tuple[str, ...],
    ) -> CoverageDecision:
        return CoverageDecision(
            coverage_action=action,
            confidence=max(0.0, min(1.0, confidence)),
            threshold_version=self.config.version,
            features=features,
            reason_codes=reasons,
        )


def extract_coverage_features(
    query: str,
    candidates: list[RetrievalCandidate],
) -> CoverageFeatures:
    top = candidates[:3]
    scores = [float(candidate.score) for candidate in top]
    top1_score = scores[0] if scores else 0.0
    top2_score = scores[1] if len(scores) > 1 else 0.0
    margin = top1_score - top2_score if len(scores) > 1 else top1_score
    score_mean = statistics.fmean(scores) if scores else 0.0
    score_std = statistics.pstdev(scores) if len(scores) > 1 else 0.0

    signals = query_signal_terms(query)
    candidate_text = candidates[0].item.retrieval_text if candidates else ""
    missing_signals = (
        missing_query_signal_terms(query, candidate_text) if candidates else signals
    )
    signal_coverage = 1.0 - len(missing_signals) / len(signals) if signals else 1.0

    categories = [
        candidate.item.category for candidate in top if candidate.item.category
    ]
    same_category_ratio = (
        max(Counter(categories).values()) / len(categories) if categories else 0.0
    )
    canonical_bigram_recall = (
        core_question_bigram_recall(query, candidates[0].item.canonical_question)
        if candidates
        else 0.0
    )

    return CoverageFeatures(
        candidate_count=len(candidates),
        top1_score=top1_score,
        top2_score=top2_score,
        top1_top2_margin=margin,
        top3_score_mean=score_mean,
        top3_score_std=score_std,
        query_signal_count=len(signals),
        missing_query_signal_count=len(missing_signals),
        query_signal_coverage=signal_coverage,
        same_category_ratio=same_category_ratio,
        canonical_bigram_recall=canonical_bigram_recall,
    )


_QUESTION_FILLERS = (
    "我想知道",
    "在哪里",
    "在哪儿",
    "有没有",
    "是什么",
    "怎么",
    "如何",
    "请问",
    "方式",
    "方法",
    "流程",
    "是否",
    "可以",
    "我们",
    "我",
    "吗",
    "呢",
    "的",
)


def core_question_bigram_recall(query: str, canonical_question: str) -> float:
    """Measure whether the query's core phrasing is covered by the Top1 title."""
    query_grams = _core_bigrams(query)
    if not query_grams:
        return 0.0
    canonical_grams = _core_bigrams(canonical_question)
    return len(query_grams & canonical_grams) / len(query_grams)


def _core_bigrams(text: str) -> set[str]:
    normalized = text.lower().replace("查看", "查询")
    normalized = normalized.replace("查成绩", "查询成绩")
    normalized = normalized.replace("看成绩", "查询成绩")
    for filler in _QUESTION_FILLERS:
        normalized = normalized.replace(filler, "")
    core = "".join(re.findall(r"[a-z0-9\u4e00-\u9fff]+", normalized))
    if len(core) < 2:
        return {core} if core else set()
    return {core[index : index + 2] for index in range(len(core) - 1)}


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def load_coverage_config(path: str | Path) -> CoverageConfig:
    """Load the JSON-compatible YAML config without adding a YAML dependency."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Coverage config must contain a JSON/YAML object.")
    return CoverageConfig.from_mapping(raw)


def default_coverage_config_path() -> Path:
    return campus_qa_config_path("coverage_v0_1.yaml")

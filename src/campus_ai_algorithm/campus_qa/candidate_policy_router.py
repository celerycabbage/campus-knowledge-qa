"""Route retrieval candidates by knowledge policy before coverage decisions."""

from __future__ import annotations

from dataclasses import dataclass

from .schemas import RetrievalCandidate

ALLOW_POLICIES = {"allow"}
REFERENCE_POLICIES = {"reference_only", "related_only"}
BLOCK_POLICIES = {"block", "no_answer", "human_transfer", "fail_closed"}


@dataclass(frozen=True)
class CandidatePolicyRouting:
    """Policy buckets that preserve the original retrieval order."""

    visible_candidates: list[RetrievalCandidate]
    allow_candidates: list[RetrievalCandidate]
    reference_candidates: list[RetrievalCandidate]
    blocked_candidates: list[RetrievalCandidate]

    def to_counts(self) -> dict[str, int]:
        return {
            "visible": len(self.visible_candidates),
            "allow": len(self.allow_candidates),
            "reference_only": len(self.reference_candidates),
            "blocked": len(self.blocked_candidates),
        }


def candidate_policy_bucket(
    candidate: RetrievalCandidate,
    *,
    environment: str,
) -> str:
    item = candidate.item
    if environment == "production" and not item.production_usable:
        return "blocked"

    policy = str(getattr(item, "answer_policy", "") or "").strip().lower()
    if policy == "test_allow":
        return "allow" if environment == "test" else "blocked"
    if policy in ALLOW_POLICIES:
        return "allow"
    if policy in BLOCK_POLICIES:
        return "blocked"
    if policy in REFERENCE_POLICIES:
        return "reference_only"

    # Legacy or unknown policy values can be referenced but never directly answered.
    return "reference_only"


def route_candidates(
    candidates: list[RetrievalCandidate],
    *,
    environment: str,
) -> CandidatePolicyRouting:
    allow: list[RetrievalCandidate] = []
    references: list[RetrievalCandidate] = []
    blocked: list[RetrievalCandidate] = []
    visible: list[RetrievalCandidate] = []

    for candidate in candidates:
        bucket = candidate_policy_bucket(candidate, environment=environment)
        if bucket == "allow":
            allow.append(candidate)
            visible.append(candidate)
        elif bucket == "blocked":
            blocked.append(candidate)
        else:
            references.append(candidate)
            visible.append(candidate)
    return CandidatePolicyRouting(
        visible_candidates=visible,
        allow_candidates=allow,
        reference_candidates=references,
        blocked_candidates=blocked,
    )

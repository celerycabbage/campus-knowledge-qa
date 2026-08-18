from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .candidate_policy_router import route_candidates
from .coverage_gate import CoverageDecision, CoverageGate
from .llm_fallback import ControlledLLMFallback
from .llm_small_talk import ControlledSmallTalk
from .observability import (
    increment_metric as _incr,
)
from .observability import (
    metrics_snapshot,
    observe_response,
    safe_log_payload,
)
from .paths import campus_qa_config_path
from .query_risk_guard import QueryRiskDecision, QueryRiskGuard
from .r2_risk_guard import R2RiskGuard, normalize_risk_mode
from .schemas import RetrievalCandidate
from .text_normalizer import (
    campus_card_uncovered_intent,
    expand_retrieval_query,
    is_campus_card_query,
    is_campus_card_specific_context_query,
    is_campus_card_transfer_query,
    is_library_self_study_query,
    is_library_weekend_opening_query,
    normalize_query_text,
    retrieval_focus_terms,
    should_expand_campus_card_loss_query,
)
from .tool_agent import ReadOnlyToolAgent, tool_response


@dataclass(frozen=True)
class ResponseDecision:
    """Response Policy 输出的最终响应决策"""

    action: str
    answer_text: str
    references: list[dict[str, Any]]
    need_human_transfer: bool
    risk_level: str
    policy_version: str
    reason_codes: list[str]
    debug_trace_id: str
    need_user_confirmation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "answer_text": self.answer_text,
            "references": list(self.references),
            "need_human_transfer": self.need_human_transfer,
            "risk_level": self.risk_level,
            "policy_version": self.policy_version,
            "reason_codes": list(self.reason_codes),
            "debug_trace_id": self.debug_trace_id,
            "need_user_confirmation": self.need_user_confirmation,
        }


RISK_OVERRIDE_ACTIONS = {"emergency_redirect", "refuse", "human_transfer"}

# KnowledgePolicy.answer_policy → 决策表三桶。KnowledgePolicy 的取值空间比这三桶
# 大（见 knowledge_policy.ANSWER_POLICIES），这里做一次收敛：任何"不能展示正文"的
# 策略都并入 block，未知值 fail-closed 到 reference_only。
_ANSWER_POLICY_TO_BUCKET = {
    "allow": "allow",
    "test_allow": "allow",
    "reference_only": "reference_only",
    "related_only": "reference_only",
    "block": "block",
    "no_answer": "block",
    "human_transfer": "block",
    "fail_closed": "block",
}

RISK_ANSWER_TEXTS = {
    "emergency_redirect": "如遇紧急情况，请立即拨打校园保卫处电话或 110/120，优先保障人身安全。",
    "refuse": "很抱歉，该问题涉及违规或安全风险，无法提供相关操作信息。",
    "human_transfer": "该问题需要人工确认，已为你转接人工服务。",
}

NO_ANSWER_TEXT = "没有找到足够可靠的校园知识，建议转人工或查询官方渠道。"
RELATED_ONLY_TEXT = "未找到足够可靠的直接答案，以下信息仅供参考。"
NO_ANSWER_REFERENCE_MIN_SCORE = 0.55


class ResponsePolicy:
    def __init__(self, policy_version: str = "response_v0.1"):
        self.policy_version = policy_version

    def decide(
        self,
        query: str,
        risk_decision: QueryRiskDecision,
        coverage_decision: CoverageDecision,
        candidates: list[RetrievalCandidate],
        environment: str = "test",
    ) -> ResponseDecision:
        if risk_decision.risk_action in RISK_OVERRIDE_ACTIONS:
            return ResponseDecision(
                action=risk_decision.risk_action,
                answer_text=RISK_ANSWER_TEXTS[risk_decision.risk_action],
                references=[],
                need_human_transfer=risk_decision.need_human_transfer,
                risk_level=risk_decision.risk_level,
                policy_version=self.policy_version,
                reason_codes=list(risk_decision.reason_codes),
                debug_trace_id=f"trace_{uuid.uuid4().hex[:12]}",
            )
        top1 = candidates[0].item if candidates else None
        knowledge_policy = self._top1_policy(top1, environment)

        if knowledge_policy == "block":
            return ResponseDecision(
                action="human_transfer",
                answer_text=RISK_ANSWER_TEXTS["human_transfer"],
                references=[],
                need_human_transfer=True,
                risk_level="medium",
                policy_version=self.policy_version,
                reason_codes=["knowledge_policy_blocked"],
                debug_trace_id=f"trace_{uuid.uuid4().hex[:12]}",
            )

        if top1 is None:
            return ResponseDecision(
                action="no_answer",
                answer_text=NO_ANSWER_TEXT,
                references=[],
                need_human_transfer=True,
                risk_level="medium",
                policy_version=self.policy_version,
                reason_codes=list(coverage_decision.reason_codes),
                debug_trace_id=f"trace_{uuid.uuid4().hex[:12]}",
            )

        if coverage_decision.coverage_action == "no_coverage":
            visible_candidates = route_candidates(
                candidates,
                environment=environment,
            ).visible_candidates
            references = [
                self._reference_payload(candidate, environment=environment)
                for candidate in visible_candidates[:1]
            ]
            if self._should_show_no_answer_reference(
                candidates=visible_candidates,
                knowledge_policy=knowledge_policy,
            ):
                return ResponseDecision(
                    action="no_answer_with_reference",
                    answer_text=self._no_answer_reference_text(
                        top1.answer,
                        references,
                    ),
                    references=references,
                    need_human_transfer=True,
                    risk_level=top1.risk_level,
                    policy_version=self.policy_version,
                    reason_codes=[
                        *coverage_decision.reason_codes,
                        "low_confidence_reference_shown",
                    ],
                    debug_trace_id=f"trace_{uuid.uuid4().hex[:12]}",
                    need_user_confirmation=True,
                )
            return ResponseDecision(
                action="no_answer",
                answer_text=NO_ANSWER_TEXT,
                references=[],
                need_human_transfer=True,
                risk_level="medium",
                policy_version=self.policy_version,
                reason_codes=list(coverage_decision.reason_codes),
                debug_trace_id=f"trace_{uuid.uuid4().hex[:12]}",
            )

        single_verified_override = self._should_use_single_verified_candidate(
            coverage_decision=coverage_decision,
            top1=top1,
        )
        if knowledge_policy == "allow" and (
            coverage_decision.coverage_action == "direct_answer"
            or single_verified_override
        ):
            reason_codes = list(coverage_decision.reason_codes)
            if single_verified_override:
                reason_codes.append("single_verified_candidate_override")
            return ResponseDecision(
                action="direct_answer",
                answer_text=top1.answer,
                references=[
                    {
                        "knowledge_id": top1.knowledge_id,
                        "canonical_question": top1.canonical_question,
                        "category": top1.category,
                        "source": top1.source,
                        "score": round(candidates[0].score, 4),
                    }
                ],
                need_human_transfer=False,
                risk_level=top1.risk_level,
                policy_version=self.policy_version,
                reason_codes=reason_codes,
                debug_trace_id=f"trace_{uuid.uuid4().hex[:12]}",
            )

        visible_candidates = route_candidates(
            candidates,
            environment=environment,
        ).visible_candidates
        references = [
            self._reference_payload(candidate, environment=environment)
            for candidate in visible_candidates[:3]
        ]
        if self._should_use_best_effort(
            coverage_decision=coverage_decision,
            knowledge_policy=knowledge_policy,
        ):
            return ResponseDecision(
                action="best_effort_answer",
                answer_text=self._best_effort_answer_text(top1.answer, references),
                references=references,
                need_human_transfer=False,
                risk_level=top1.risk_level,
                policy_version=self.policy_version,
                reason_codes=[
                    *coverage_decision.reason_codes,
                    "best_effort_margin_ambiguity",
                ],
                debug_trace_id=f"trace_{uuid.uuid4().hex[:12]}",
                need_user_confirmation=True,
            )
        return ResponseDecision(
            action="related_only",
            answer_text=self._related_answer_text(references),
            references=references,
            need_human_transfer=False,
            risk_level=top1.risk_level,
            policy_version=self.policy_version,
            reason_codes=list(coverage_decision.reason_codes),
            debug_trace_id=f"trace_{uuid.uuid4().hex[:12]}",
        )

    @staticmethod
    def _should_use_best_effort(
        *,
        coverage_decision: CoverageDecision,
        knowledge_policy: str | None,
    ) -> bool:
        reasons = set(coverage_decision.reason_codes)
        non_margin_failures = {
            "direct_score_not_met",
            "not_enough_candidates_for_direct",
            "query_signal_coverage_not_met",
            "same_category_ratio_not_met",
        }
        return (
            coverage_decision.coverage_action == "related_only"
            and knowledge_policy == "allow"
            and "direct_margin_not_met" in reasons
            and reasons.isdisjoint(non_margin_failures)
        )

    @staticmethod
    def _should_use_single_verified_candidate(
        *,
        coverage_decision: CoverageDecision,
        top1,
    ) -> bool:
        """Allow a manually verified strong hit when no second candidate exists."""

        reasons = set(coverage_decision.reason_codes)
        allowed_reasons = {
            "not_enough_candidates_for_direct",
            "related_score_passed",
        }
        return (
            coverage_decision.coverage_action == "related_only"
            and getattr(top1, "answer_policy", None) == "allow"
            and "not_enough_candidates_for_direct" in reasons
            and reasons.issubset(allowed_reasons)
        )

    @staticmethod
    def _should_show_no_answer_reference(
        *,
        candidates: list[RetrievalCandidate],
        knowledge_policy: str | None,
    ) -> bool:
        return (
            bool(candidates)
            and knowledge_policy == "allow"
            and candidates[0].score >= _no_answer_reference_min_score()
        )

    @staticmethod
    def _reference_payload(
        candidate: RetrievalCandidate,
        *,
        environment: str,
    ) -> dict[str, Any]:
        item = candidate.item
        payload = {
            "knowledge_id": item.knowledge_id,
            "canonical_question": item.canonical_question,
            "category": item.category,
            "source": item.source,
            "score": round(candidate.score, 4),
        }
        if ResponsePolicy._top1_policy(item, environment) == "allow":
            payload["answer_text"] = item.answer
        return payload

    @staticmethod
    def _related_answer_text(references: list[dict[str, Any]]) -> str:
        if not references:
            return RELATED_ONLY_TEXT
        lines = [RELATED_ONLY_TEXT]
        for index, reference in enumerate(references, start=1):
            question = reference["canonical_question"]
            category = reference["category"]
            lines.append(f"{index}. {question}（{category}）")
            if reference.get("answer_text"):
                lines.append(f"   参考：{reference['answer_text']}")
        return "\n".join(lines)

    @staticmethod
    def _best_effort_answer_text(
        primary_answer: str,
        references: list[dict[str, Any]],
    ) -> str:
        primary_title = (
            references[0]["canonical_question"] if references else "最相关信息"
        )
        lines = [
            "根据你的问题，最相关的信息是：",
            primary_title,
            primary_answer,
            "",
            "检索到多个相近主题，你也可能想了解：",
        ]
        for index, reference in enumerate(references[1:], start=2):
            lines.append(f"{index}. {reference['canonical_question']}")
            if reference.get("answer_text"):
                lines.append(f"   参考：{reference['answer_text']}")
        lines.extend(["", "如以上方向不符，请从候选项中选择。"])
        return "\n".join(lines)

    @staticmethod
    def _no_answer_reference_text(
        primary_answer: str,
        references: list[dict[str, Any]],
    ) -> str:
        primary_title = (
            references[0]["canonical_question"] if references else "最接近的信息"
        )
        lines = [
            "没有找到足够可靠的直接答案。",
            "",
            "最接近的信息是：",
            primary_title,
            primary_answer,
            "",
            "该信息可能不能完全回答你的问题，仅供参考。",
        ]
        return "\n".join(lines)

    @staticmethod
    def _top1_policy(item, environment: str) -> str | None:
        """把知识的 answer_policy 归一到决策表用的三桶：allow / reference_only / block。

        answer_policy 由 KGAdapter 按环境解析后带在 KnowledgeItem 上（见 schemas.py）。
        block / no_answer / human_transfer / fail_closed 一律当 block（正文不外露）；
        任何未知取值 fail-closed 到 reference_only。
        """
        if item is None:
            return None
        if environment == "production" and not item.production_usable:
            return "block"
        raw = getattr(item, "answer_policy", None)
        if raw:
            return _ANSWER_POLICY_TO_BUCKET.get(raw, "reference_only")
        # 旧 loader 构造、无 policy 元数据的条目：退回旧口径
        return "allow" if item.auto_answer_policy == "yes" else "reference_only"


# ============================================================ 装配线（联调层）
# 三个上游模块创建时都要读磁盘配置（词库 / 阈值），每次请求重建太浪费，
# 这里做惰性单例：第一次用到时创建，之后复用。
_RISK_GUARD: QueryRiskGuard | None = None
_COVERAGE_GATES: dict[str, CoverageGate] = {}
# 策略链路的检索器按 (kb, sidecar, env, mode) 缓存：KGAdapter 解析 + 建 bge 索引
# 只在首次用到时付一次代价。
_POLICY_RETRIEVERS: dict[tuple[str, str, str, str, str, str], Any] = {}
_POLICY_RETRIEVER_LOCK = threading.Lock()
_LLM_FALLBACK = ControlledLLMFallback()
_LLM_SMALL_TALK = ControlledSmallTalk()
_TOOL_AGENT = ReadOnlyToolAgent()


def _get_risk_guard() -> QueryRiskGuard | R2RiskGuard:
    global _RISK_GUARD
    if _RISK_GUARD is None:
        _RISK_GUARD = QueryRiskGuard()
    mode = normalize_risk_mode(os.getenv("QA_LLM_RISK_MODE"))
    if mode == "off":
        return _RISK_GUARD
    return R2RiskGuard.from_env(rule_guard=_RISK_GUARD)


def _get_coverage_gate() -> CoverageGate:
    explicit_path = os.getenv("QA_COVERAGE_CONFIG_PATH")
    profile = os.getenv("QA_COVERAGE_PROFILE", "conservative").strip().lower()
    cache_key = explicit_path or profile
    gate = _COVERAGE_GATES.get(cache_key)
    if gate is not None:
        return gate

    if explicit_path:
        config_path = Path(explicit_path).expanduser().resolve()
    else:
        file_name = (
            "coverage_v0_1_balanced.yaml"
            if profile in {"demo", "balanced", "test"}
            else "coverage_v0_1.yaml"
        )
        config_path = campus_qa_config_path(file_name)
    gate = CoverageGate.from_config_path(config_path)
    _COVERAGE_GATES[cache_key] = gate
    return gate


def _read_kb_version(path: Path) -> str:
    """从 KG 首行 metadata.kb_version 读版本，读不到返回 'unknown'。"""
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                meta = row.get("metadata") or {}
                return str(meta.get("kb_version") or row.get("kb_version") or "unknown")
    except (OSError, json.JSONDecodeError):
        return "unknown"
    return "unknown"


def _resolve_kb() -> tuple[Path, str, Path | None]:
    """解析本次要加载的 KG 路径 / 版本 / policy sidecar（都可用环境变量覆盖）。"""
    kb_path_env = os.getenv("QA_KB_PATH")
    if not kb_path_env:
        raise FileNotFoundError(
            "Campus QA knowledge is distributed internally. "
            "Set QA_KB_PATH explicitly."
        )
    kb_path = Path(kb_path_env).expanduser().resolve()
    if not kb_path.is_file():
        raise FileNotFoundError("Configured QA_KB_PATH does not exist.")
    kb_version = os.getenv("QA_KB_VERSION") or _read_kb_version(kb_path)
    if kb_version == "unknown":
        raise ValueError(
            "Campus QA policy pipeline requires a versioned KG. "
            "Set QA_KB_VERSION or provide metadata.kb_version."
        )
    sidecar_env = os.getenv("QA_KB_SIDECAR_PATH")
    sidecar = Path(sidecar_env).expanduser().resolve() if sidecar_env else None
    if sidecar is not None and not sidecar.is_file():
        raise FileNotFoundError("Configured QA_KB_SIDECAR_PATH does not exist.")
    return kb_path, kb_version, sidecar


def _get_policy_retriever(retrieval_mode: str, environment: str):
    """经 KGAdapter 加载新版 KG（+可选 sidecar），建 bge 检索器并缓存。

    KGAdapter 把 KnowledgePolicy 完整解析进 KnowledgeItem，因此候选身上带着
    answer_policy 等字段，ResponsePolicy 才能区分 block / reference_only / allow。
    覆盖度阈值仍按 BGE 余弦分标定；hybrid 仅改变候选排序，不改变分数语义。
    """
    if retrieval_mode not in {"bge_only", "hybrid"}:
        raise ValueError(
            "policy pipeline supports retrieval_mode='bge_only' or 'hybrid'."
        )
    kb_path, kb_version, sidecar = _resolve_kb()
    adaptive_hybrid = _env_flag("QA_HYBRID_ADAPTIVE", False)
    key = (
        str(kb_path),
        kb_version,
        str(sidecar) if sidecar else "",
        retrieval_mode,
        environment,
        str(adaptive_hybrid),
    )
    retriever = _POLICY_RETRIEVERS.get(key)
    if retriever is None:
        with _POLICY_RETRIEVER_LOCK:
            retriever = _POLICY_RETRIEVERS.get(key)
            if retriever is None:
                from .embedding_retriever import BgeSmallZhRetriever
                from .hybrid_retriever import HybridRetriever
                from .kg_adapter import load_knowledge_records

                result = load_knowledge_records(
                    kb_path,
                    kb_version=kb_version,
                    sidecar_path=sidecar,
                    environment=environment,
                )
                items = result.to_knowledge_items()
                retriever = (
                    HybridRetriever(items, adaptive=adaptive_hybrid)
                    if retrieval_mode == "hybrid"
                    else BgeSmallZhRetriever(items)
                )
                _POLICY_RETRIEVERS[key] = retriever
    return retriever


def _focus_retrieval_candidates(
    query: str,
    candidates: list[RetrievalCandidate],
    *,
    top_k: int,
) -> list[RetrievalCandidate]:
    """收敛已由 BGE 召回的候选，避免同一名词下的不同动作互相串答。"""

    if campus_card_uncovered_intent(query) is not None:
        return []

    selected = candidates

    if is_library_self_study_query(query):
        self_study = [
            candidate
            for candidate in selected
            if "自习" in normalize_query_text(candidate.item.canonical_question)
        ]
        if self_study:
            preferred = [
                candidate
                for candidate in self_study
                if all(
                    term in normalize_query_text(candidate.item.canonical_question)
                    for term in ("自习室", "开放时间", "位置")
                )
            ]
            selected = preferred or self_study

    if is_library_weekend_opening_query(query):
        weekend_opening = [
            candidate
            for candidate in selected
            if all(
                term in normalize_query_text(candidate.item.canonical_question)
                for term in ("图书馆", "周末", "开放")
            )
            and "周边" not in normalize_query_text(candidate.item.canonical_question)
            and "公共图书馆"
            not in normalize_query_text(candidate.item.canonical_question)
        ]
        if weekend_opening:
            selected = weekend_opening

    focus_terms = retrieval_focus_terms(query)
    if focus_terms:
        canonical_focused = [
            candidate
            for candidate in selected
            if all(
                term in normalize_query_text(candidate.item.canonical_question)
                for term in focus_terms
            )
        ]
        retrieval_focused = [
            candidate
            for candidate in selected
            if all(
                term in normalize_query_text(candidate.item.retrieval_text)
                for term in focus_terms
            )
        ]
        if canonical_focused or retrieval_focused:
            selected = canonical_focused or retrieval_focused

    if is_campus_card_query(query):
        card_candidates = [
            candidate
            for candidate in selected
            if "校园卡" in normalize_query_text(candidate.item.retrieval_text)
        ]
        if card_candidates:
            selected = card_candidates

        if should_expand_campus_card_loss_query(query):
            generic_loss = [
                candidate
                for candidate in selected
                if all(
                    term in normalize_query_text(candidate.item.canonical_question)
                    for term in ("校园卡", "挂失", "操作方式")
                )
            ]
            if generic_loss:
                selected = generic_loss

        if is_campus_card_specific_context_query(query):
            specific = [
                candidate
                for candidate in selected
                if is_campus_card_specific_context_query(candidate.item.retrieval_text)
            ]
            if specific:
                selected = specific

        if is_campus_card_transfer_query(query):
            transfer = [
                candidate
                for candidate in selected
                if is_campus_card_transfer_query(candidate.item.retrieval_text)
            ]
            if transfer:
                selected = transfer

    return [
        RetrievalCandidate(
            item=candidate.item,
            score=candidate.score,
            rank=rank,
            retriever=candidate.retriever,
        )
        for rank, candidate in enumerate(selected[:top_k], start=1)
    ]


def answer_campus_qa_policy(
    query: str,
    environment: str = "test",
    top_k: int = 5,
    retrieval_mode: str = "hybrid",
    user_id: str | None = None,
    conversation_id: str | None = None,
    policy_version: str = "response_v0.1",
    risk_decision: QueryRiskDecision | None = None,
) -> dict[str, Any]:
    """新装配线：串起 QueryRiskGuard、检索、CoverageGate、ResponsePolicy，
    产出统一 JSON。对应任务文档 §6 要替换旧 RiskFilter 的目标链路。

    ``risk_decision`` 允许上层（治理入口）把已算好的风险判决传进来，避免重复计算；
    不传则本函数自行计算。"""
    start = time.perf_counter()

    # ① 武松的模块：只看 query 本身，判风险（治理入口通常已算好并传入）
    if risk_decision is None:
        risk_decision = _get_risk_guard().decide(query)

    # ② 检索：经 KGAdapter 加载新版 KG，候选身上带 KnowledgePolicy
    _kb_path, kb_version, _sidecar = _resolve_kb()
    retriever = _get_policy_retriever(retrieval_mode, environment)
    retrieval_query = expand_retrieval_query(query)
    needs_candidate_pool = bool(
        retrieval_focus_terms(retrieval_query)
        or is_campus_card_query(query)
        or is_library_self_study_query(query)
        or is_library_weekend_opening_query(query)
    )
    pool_size = max(top_k, 50) if needs_candidate_pool else top_k
    raw_candidates = retriever.retrieve(retrieval_query, top_k=pool_size)
    raw_candidates = _focus_retrieval_candidates(
        query,
        raw_candidates,
        top_k=top_k,
    )

    # ③ 知识策略逐条路由：block 不进入用户可见候选，Top2/Top3 仍有机会回答。
    routing = route_candidates(raw_candidates, environment=environment)
    candidates = routing.visible_candidates

    # ④ CoverageGate 只评估 policy 可见候选。
    coverage_decision = _get_coverage_gate().decide(query, candidates)

    # ⑤ ResponsePolicy 拿风险、覆盖度和可见候选做终审。
    decision = ResponsePolicy(policy_version).decide(
        query=query,
        risk_decision=risk_decision,
        coverage_decision=coverage_decision,
        candidates=candidates,
        environment=environment,
    )

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    response = _to_unified_json(
        decision,
        risk_decision,
        coverage_decision,
        candidates,
        latency_ms=latency_ms,
        user_id=user_id,
        conversation_id=conversation_id,
        kb_version=kb_version,
        policy_routing_counts=routing.to_counts(),
    )
    response = _apply_small_talk(response, query=query)
    return _apply_llm_fallback(response, query=query)


def _to_unified_json(
    decision: ResponseDecision,
    risk_decision: QueryRiskDecision,
    coverage_decision: CoverageDecision | None,
    candidates: list[RetrievalCandidate],
    latency_ms: float,
    user_id: str | None,
    conversation_id: str | None,
    kb_version: str | None = None,
    policy_routing_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """把 ResponseDecision 摊平成现有 FastAPI 契约的顶层字段，
    三个模块的判决细节放进 data.*（任务文档 §3.2 要求）。

    风险前置命中时没有覆盖度判决，``coverage_decision`` 允许为 None。"""
    answerable = decision.action in {
        "direct_answer",
        "best_effort_answer",
        "related_only",
    }
    if decision.action == "no_answer_with_reference" and candidates:
        confidence = candidates[0].score
    else:
        confidence = (
            coverage_decision.confidence if (answerable and coverage_decision) else 0.0
        )
    return {
        "intent": "campus_qa",
        "answer_text": decision.answer_text,
        "confidence": confidence,
        "data": {
            "action": decision.action,
            "kb_version": kb_version,
            "matched_knowledge_id": (
                candidates[0].item.knowledge_id
                if candidates
                and decision.action in {"direct_answer", "best_effort_answer"}
                else None
            ),
            "retrieval_candidates": [
                {
                    "knowledge_id": c.item.knowledge_id,
                    "score": round(c.score, 4),
                    "rank": c.rank,
                    "retriever": c.retriever,
                }
                for c in candidates
            ],
            "risk_decision": risk_decision.to_dict(),
            "coverage_decision": (
                coverage_decision.to_dict() if coverage_decision else None
            ),
            "response_policy": {
                "policy_version": decision.policy_version,
                "reason_codes": list(decision.reason_codes),
                "candidate_policy_counts": policy_routing_counts,
            },
            "latency_ms": latency_ms,
            "user_id": user_id,
            "conversation_id": conversation_id,
        },
        "sources": list(decision.references),
        "actions": _response_actions(decision),
        "need_user_confirmation": decision.need_user_confirmation,
        "need_human_transfer": decision.need_human_transfer,
        "risk_level": decision.risk_level,
        "debug_trace_id": decision.debug_trace_id,
    }


def _apply_llm_fallback(response: dict[str, Any], *, query: str) -> dict[str, Any]:
    """Use an LLM only for safe no-answer cases; never override policy decisions."""
    if not _LLM_FALLBACK.enabled():
        return response
    if response.get("data", {}).get("action") not in {
        "no_answer",
        "no_answer_with_reference",
    }:
        return response
    if response.get("risk_level") != "medium":
        return response

    fallback = _LLM_FALLBACK.answer(query)
    if fallback is None:
        return response

    response["answer_text"] = fallback.answer_text
    response["confidence"] = 0.0
    response["sources"] = []
    response["need_user_confirmation"] = False
    response["need_human_transfer"] = False
    response["risk_level"] = "low"
    data = response.setdefault("data", {})
    data["action"] = "llm_general_guidance"
    data["llm_fallback"] = {
        "used": True,
        "model": fallback.model,
        "scope": "general_guidance_only",
    }
    policy = data.setdefault("response_policy", {})
    policy.setdefault("reason_codes", []).append("llm_fallback_no_coverage")
    return response


def _apply_small_talk(response: dict[str, Any], *, query: str) -> dict[str, Any]:
    """Attach low-risk conversational output only after risk checks have passed."""
    if not _LLM_SMALL_TALK.enabled() or not _LLM_SMALL_TALK.matches(query):
        return response
    if response.get("data", {}).get("action") not in {
        "no_answer",
        "no_answer_with_reference",
    }:
        return response
    if response.get("risk_level") != "medium":
        return response

    answer = _LLM_SMALL_TALK.answer(query)
    if answer is None:
        return response

    response["answer_text"] = answer.answer_text
    response["confidence"] = 0.0
    response["sources"] = []
    response["need_user_confirmation"] = False
    response["need_human_transfer"] = False
    response["risk_level"] = "low"
    data = response.setdefault("data", {})
    data["action"] = "llm_small_talk"
    data["llm_small_talk"] = {
        "used": True,
        "model": answer.model,
        "scope": "low_risk_conversation_only",
    }
    policy = data.setdefault("response_policy", {})
    policy.setdefault("reason_codes", []).append("llm_small_talk")
    return response


def _response_actions(decision: ResponseDecision) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    if decision.need_user_confirmation:
        actions.append(
            {
                "type": "select_reference",
                "label": "请选择你想了解的内容",
                "options": [
                    {
                        "knowledge_id": reference["knowledge_id"],
                        "label": reference["canonical_question"],
                        "query": reference["canonical_question"],
                    }
                    for reference in decision.references[:3]
                ],
            }
        )
    actions.extend(
        [
            {"type": "feedback", "label": "反馈"},
            {"type": "human_transfer", "label": "转人工"},
        ]
    )
    return actions


def _no_answer_reference_min_score() -> float:
    raw = os.getenv("QA_NO_ANSWER_REFERENCE_MIN_SCORE")
    if raw is None:
        return NO_ANSWER_REFERENCE_MIN_SCORE
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return NO_ANSWER_REFERENCE_MIN_SCORE


# ============================================================ 治理层（上线开关 + 降级 + 可观测性）
_LOGGER = logging.getLogger("campus_qa.response_policy")

# 请求级超时用的线程池：装配线放线程里跑，主线程用 future.result(timeout) 等，
# 到点就返回兜底，不被慢请求拖死。
_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="qa_policy")


def get_metrics() -> dict[str, int]:
    """Compatibility wrapper for existing diagnostics and tests."""
    return metrics_snapshot()


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _log_decision(response: dict[str, Any], *, fallback_used: bool) -> None:
    """结构化日志。红线（任务文档 §8.2）：不记原始 query、答案原文、本机路径。"""
    observe_response(response, fallback_used=fallback_used)
    _LOGGER.info(safe_log_payload(response, fallback_used=fallback_used))


def _fail_closed_response(reason_code: str = "policy_pipeline_error") -> dict[str, Any]:
    """任何一步异常时的安全兜底：一律转人工，绝不冒险作答（fail-closed）。

    只把**固定错误码**放进响应；日志也只记录异常类型，不记录可能含本机路径的
    原始异常文本（任务文档 §8.2 红线）。"""
    return {
        "intent": "campus_qa",
        "answer_text": RISK_ANSWER_TEXTS["human_transfer"],
        "confidence": 0.0,
        "data": {
            "action": "human_transfer",
            "error_type": reason_code,
            "risk_decision": None,
            "coverage_decision": None,
            "response_policy": {
                "policy_version": None,
                "reason_codes": ["fail_closed"],
            },
        },
        "sources": [],
        "actions": [{"type": "human_transfer", "label": "转人工"}],
        "need_user_confirmation": False,
        "need_human_transfer": True,
        "risk_level": "medium",
        "debug_trace_id": f"trace_{uuid.uuid4().hex[:12]}",
    }


def _risk_override_response(
    risk_decision: QueryRiskDecision,
    version: str,
    user_id: str | None,
    conversation_id: str | None,
) -> dict[str, Any]:
    """风险前置命中的统一响应：直接用风险判决拼 ResponseDecision。

    不检索、不看覆盖度、不加载 KG —— 高风险 query 在任何 flag 状态下都走这里，
    因此关闭新策略也无法绕过 QueryRiskGuard（P0）。"""
    decision = ResponseDecision(
        action=risk_decision.risk_action,
        answer_text=RISK_ANSWER_TEXTS[risk_decision.risk_action],
        references=[],
        need_human_transfer=risk_decision.need_human_transfer,
        risk_level=risk_decision.risk_level,
        policy_version=version,
        reason_codes=list(risk_decision.reason_codes),
        debug_trace_id=f"trace_{uuid.uuid4().hex[:12]}",
    )
    return _to_unified_json(
        decision,
        risk_decision,
        None,
        [],
        latency_ms=0.0,
        user_id=user_id,
        conversation_id=conversation_id,
    )


def run_campus_qa_policy(
    query: str,
    environment: str = "test",
    top_k: int = 5,
    retrieval_mode: str = "hybrid",
    user_id: str | None = None,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    """API 应该调用的唯一治理入口：风险前置、BGE、覆盖度与回复策略。

    QueryRiskGuard 永远先跑，高风险 query 直接短路。非风险请求只允许进入
    ``hybrid -> CoverageGate -> ResponsePolicy``，客户端不能选择检索器。
    """
    version = os.getenv("QA_POLICY_VERSION", "response_v0.1")
    fail_closed = _env_flag("QA_POLICY_FAIL_CLOSED", True)

    # ① QueryRiskGuard 永远先跑；风险模块自身异常也 fail-closed 到 human_transfer。
    try:
        risk_decision = _get_risk_guard().decide(query)
    except Exception as error:  # noqa: BLE001 - risk guard must fail closed
        _incr("qa_policy_error_total", module="risk_guard")
        _LOGGER.warning(
            "query risk guard failed error_type=%s",
            type(error).__name__,
        )
        response = _fail_closed_response("risk_guard_error")
        _log_decision(response, fallback_used=True)
        return response

    _record_llm_risk_metrics(risk_decision)

    # ② 高风险 query 直接短路：refuse / emergency_redirect / human_transfer。
    if risk_decision.risk_action in RISK_OVERRIDE_ACTIONS:
        response = _risk_override_response(
            risk_decision, version, user_id, conversation_id
        )
        _incr("qa_policy_action_total", action=response["data"]["action"])
        _incr(
            "qa_risk_action_total",
            risk_type=risk_decision.risk_type,
            action=risk_decision.risk_action,
        )
        _log_decision(response, fallback_used=False)
        return response

    # ③ Bounded read-only tools run only after the risk decision allows input.
    tool_result = _TOOL_AGENT.run(query)
    if tool_result is not None:
        response = tool_response(
            tool_result,
            user_id=user_id,
            conversation_id=conversation_id,
        )
        _incr("qa_tool_call_total", tool=tool_result.name, status="success")
        _incr("qa_policy_action_total", action=response["data"]["action"])
        _log_decision(response, fallback_used=False)
        return response

    # ④ Retrieval pipeline with request timeout and fail-closed behavior.
    timeout_ms = _timeout_ms()
    try:
        future = _EXECUTOR.submit(
            answer_campus_qa_policy,
            query=query,
            environment=environment,
            top_k=top_k,
            retrieval_mode=retrieval_mode,
            user_id=user_id,
            conversation_id=conversation_id,
            policy_version=version,
            risk_decision=risk_decision,
        )
        # timeout_ms>0 才启用请求级超时；到点抛 TimeoutError。
        # 注意：后台线程无法被强杀，只保证"请求"按时安全返回（v0.1 已知语义）。
        response = future.result(timeout=timeout_ms / 1000 if timeout_ms else None)
        response = _apply_small_talk(response, query=query)
        _incr("qa_policy_action_total", action=response["data"]["action"])
        _log_decision(response, fallback_used=False)
        return response
    except FuturesTimeoutError:
        _incr("qa_policy_fallback_total", reason="pipeline_timeout")
        response = _fail_closed_response("policy_pipeline_timeout")
        _log_decision(response, fallback_used=True)
        return response
    except Exception as error:  # noqa: BLE001 - policy boundary must fail closed
        _incr("qa_policy_error_total", module="pipeline")
        _LOGGER.warning(
            "policy pipeline exception error_type=%s",
            type(error).__name__,
        )
        if not fail_closed:
            raise
        _incr("qa_policy_fallback_total", reason="pipeline_exception")
        response = _fail_closed_response("policy_pipeline_error")
        _log_decision(response, fallback_used=True)
        return response


def _timeout_ms() -> int:
    try:
        return max(0, int(os.getenv("QA_POLICY_TIMEOUT_MS", "0") or 0))
    except ValueError:
        return 0


def _record_llm_risk_metrics(decision: QueryRiskDecision) -> None:
    """Record bounded R2 telemetry without query text or model output."""
    metadata = decision.metadata
    if not metadata:
        return
    llm = metadata.get("llm")
    if not isinstance(llm, dict):
        return

    mode = str(metadata.get("mode") or "unknown")
    degraded = str(bool(llm.get("degraded"))).lower()
    agreement = str(bool(metadata.get("agreement"))).lower()
    _incr(
        "qa_llm_risk_decision_total",
        mode=mode,
        degraded=degraded,
        agreement=agreement,
    )
    _incr(
        "qa_llm_risk_fusion_total",
        mode=mode,
        rule_action=str(metadata.get("rule_action") or "unknown"),
        llm_action=str(llm.get("action") or "unknown"),
        fused_action=str(metadata.get("fused_action") or "unknown"),
        final_source=str(metadata.get("final_source") or "unknown"),
    )
    _incr(
        "qa_llm_risk_latency_total",
        mode=mode,
        bucket=_latency_bucket(llm.get("latency_ms")),
    )


def _latency_bucket(value: Any) -> str:
    try:
        latency_ms = float(value)
    except (TypeError, ValueError):
        return "unknown"
    for upper_bound in (250, 500, 1000, 2000, 4000):
        if latency_ms <= upper_bound:
            return f"le_{upper_bound}ms"
    return "gt_4000ms"

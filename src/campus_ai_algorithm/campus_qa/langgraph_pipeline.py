"""LangGraph runtime for the governed campus knowledge QA workflow."""

from __future__ import annotations

import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any, Literal, TypedDict

from langchain_core.documents import Document
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import response_policy as rp
from .candidate_policy_router import route_candidates
from .coverage_gate import CoverageDecision, CoverageFeatures
from .langchain_retriever import (
    CampusKnowledgeRetriever,
    candidates_to_documents,
    documents_to_candidates,
)
from .langchain_tools import build_campus_tools, tool_result_from_payload
from .query_risk_guard import QueryRiskDecision
from .tool_agent import tool_response

GRAPH_VERSION = "campus_qa_langgraph_v1"
_LOGGER = logging.getLogger("campus_qa.langgraph")
_CHECKPOINTER = InMemorySaver()
_TOOLS = build_campus_tools(rp._TOOL_AGENT)
_INVOKE_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="campus-qa-graph")


class CampusQAState(TypedDict, total=False):
    query: str
    environment: str
    top_k: int
    retrieval_mode: str
    user_id: str | None
    conversation_id: str | None
    policy_version: str
    started_at: float
    graph_path: list[str]
    risk_decision: dict[str, Any]
    selected_tool: str | None
    tool_payload: dict[str, Any] | None
    documents: list[Document]
    kb_version: str | None
    routing_counts: dict[str, int] | None
    coverage_decision: dict[str, Any]
    response: dict[str, Any] | None


def build_campus_qa_graph(*, checkpointer: Any = None):
    """Build the explicit deterministic/agentic campus workflow."""
    builder = StateGraph(CampusQAState)
    builder.add_node("initialize", _initialize_node)
    builder.add_node("risk_guard", _risk_guard_node)
    builder.add_node("risk_response", _risk_response_node)
    builder.add_node("tool_router", _tool_router_node)
    builder.add_node("tool_execute", _tool_execute_node)
    builder.add_node("human_review", _human_review_node)
    builder.add_node("retrieve", _retrieve_node)
    builder.add_node("coverage_gate", _coverage_node)
    builder.add_node("response_policy", _response_node)
    builder.add_node("finish", _finish_node)

    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "risk_guard")
    builder.add_conditional_edges(
        "risk_guard",
        _route_after_risk,
        {
            "finish": "finish",
            "risk_response": "risk_response",
            "tool_router": "tool_router",
        },
    )
    builder.add_edge("risk_response", "finish")
    builder.add_conditional_edges(
        "tool_router",
        _route_after_tool_router,
        {"tool_execute": "tool_execute", "retrieve": "retrieve"},
    )
    builder.add_conditional_edges(
        "tool_execute",
        _route_after_tool_execute,
        {"human_review": "human_review", "finish": "finish"},
    )
    builder.add_edge("human_review", "finish")
    builder.add_edge("retrieve", "coverage_gate")
    builder.add_edge("coverage_gate", "response_policy")
    builder.add_edge("response_policy", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer, name=GRAPH_VERSION)


def run_campus_qa_graph(
    query: str,
    environment: str = "test",
    top_k: int = 5,
    retrieval_mode: str = "hybrid",
    user_id: str | None = None,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    """Invoke the compiled graph and return the stable public response."""
    thread_id = conversation_id or f"thread_{uuid.uuid4().hex[:16]}"
    inputs: CampusQAState = {
        "query": query,
        "environment": environment,
        "top_k": top_k,
        "retrieval_mode": retrieval_mode,
        "user_id": user_id,
        "conversation_id": conversation_id,
    }
    selected = rp._TOOL_AGENT.match(query)
    uses_checkpointer = bool(selected and selected.name == "handoff_preview")
    graph = _INTERRUPT_GRAPH if uses_checkpointer else _GRAPH
    result = _invoke_with_boundary(inputs, thread_id=thread_id, graph=graph)
    if result.get("__interrupt__"):
        payload = dict(result.get("tool_payload") or {})
        if not payload:
            return _graph_failure("langgraph_interrupt_state_error")
        response = tool_response(
            tool_result_from_payload(payload),
            user_id=user_id,
            conversation_id=conversation_id,
        )
        return _attach_graph_metadata(
            response,
            thread_id=thread_id,
            path=list(result.get("graph_path") or []),
            interrupted=True,
        )
    response = result.get("response")
    if not isinstance(response, dict):
        if uses_checkpointer:
            _CHECKPOINTER.delete_thread(thread_id)
        return _graph_failure("langgraph_empty_response")
    if uses_checkpointer:
        _CHECKPOINTER.delete_thread(thread_id)
    return _attach_graph_metadata(
        response,
        thread_id=thread_id,
        path=list(result.get("graph_path") or []),
        interrupted=False,
    )


def resume_campus_qa_graph(thread_id: str, decision: Literal["approve", "reject"]):
    """Resume a human-review interrupt for one graph thread."""
    result = _invoke_with_boundary(
        Command(resume=decision),
        thread_id=thread_id,
        graph=_INTERRUPT_GRAPH,
    )
    response = result.get("response")
    if not isinstance(response, dict):
        return _graph_failure("langgraph_resume_error")
    response = _attach_graph_metadata(
        response,
        thread_id=thread_id,
        path=list(result.get("graph_path") or []),
        interrupted=False,
    )
    _CHECKPOINTER.delete_thread(thread_id)
    return response


def graph_mermaid() -> str:
    """Return the executable graph structure for docs and diagnostics."""
    return _GRAPH.get_graph().draw_mermaid()


def _invoke_with_boundary(inputs: Any, *, thread_id: str, graph: Any) -> dict[str, Any]:
    config = {
        "configurable": {"thread_id": thread_id},
        "tags": ["campus-qa", GRAPH_VERSION],
        "metadata": {"graph_version": GRAPH_VERSION},
    }
    timeout_ms = rp._timeout_ms()
    try:
        future = _INVOKE_EXECUTOR.submit(graph.invoke, inputs, config)
        return future.result(timeout=timeout_ms / 1000 if timeout_ms else None)
    except FuturesTimeoutError:
        rp._incr("qa_policy_fallback_total", reason="langgraph_timeout")
        response = rp._fail_closed_response("langgraph_timeout")
        return {
            "response": _attach_graph_metadata(
                response,
                thread_id=thread_id,
                path=["graph_timeout"],
                interrupted=False,
            )
        }
    except Exception as error:  # noqa: BLE001 - graph boundary must fail closed
        rp._incr("qa_policy_error_total", module="langgraph")
        _LOGGER.warning("langgraph invocation failed error_type=%s", type(error).__name__)
        if not rp._env_flag("QA_POLICY_FAIL_CLOSED", True):
            raise
        response = rp._fail_closed_response("langgraph_pipeline_error")
        return {
            "response": _attach_graph_metadata(
                response,
                thread_id=thread_id,
                path=["graph_error"],
                interrupted=False,
            )
        }


def _initialize_node(state: CampusQAState) -> CampusQAState:
    return {
        "policy_version": os.getenv("QA_POLICY_VERSION", "response_v0.1"),
        "started_at": time.perf_counter(),
        "graph_path": ["initialize"],
        "selected_tool": None,
        "tool_payload": None,
        "documents": [],
        "kb_version": None,
        "routing_counts": None,
        "response": None,
    }


def _risk_guard_node(state: CampusQAState) -> CampusQAState:
    path = _next_path(state, "risk_guard")
    try:
        decision = rp._get_risk_guard().decide(state["query"])
    except Exception as error:  # noqa: BLE001 - risk guard must fail closed
        rp._incr("qa_policy_error_total", module="langgraph_risk_guard")
        _LOGGER.warning("langgraph risk guard failed error_type=%s", type(error).__name__)
        return {
            "graph_path": path,
            "response": rp._fail_closed_response("risk_guard_error"),
        }
    rp._record_llm_risk_metrics(decision)
    return {"graph_path": path, "risk_decision": decision.to_dict()}


def _risk_response_node(state: CampusQAState) -> CampusQAState:
    decision = _risk_from_dict(state["risk_decision"])
    response = rp._risk_override_response(
        decision,
        state["policy_version"],
        state.get("user_id"),
        state.get("conversation_id"),
    )
    rp._incr("qa_policy_action_total", action=response["data"]["action"])
    rp._incr(
        "qa_risk_action_total",
        risk_type=decision.risk_type,
        action=decision.risk_action,
    )
    return {"graph_path": _next_path(state, "risk_response"), "response": response}


def _tool_router_node(state: CampusQAState) -> CampusQAState:
    spec = rp._TOOL_AGENT.match(state["query"])
    return {
        "graph_path": _next_path(state, "tool_router"),
        "selected_tool": spec.name if spec else None,
    }


def _tool_execute_node(state: CampusQAState) -> CampusQAState:
    tool_name = str(state["selected_tool"])
    payload = _TOOLS[tool_name].invoke({"query": state["query"]})
    result = tool_result_from_payload(payload)
    rp._incr("qa_tool_call_total", tool=result.name, status="success")
    update: CampusQAState = {
        "graph_path": _next_path(state, f"tool:{tool_name}"),
        "tool_payload": payload,
    }
    if not result.requires_confirmation:
        response = tool_response(
            result,
            user_id=state.get("user_id"),
            conversation_id=state.get("conversation_id"),
        )
        rp._incr("qa_policy_action_total", action=response["data"]["action"])
        update["response"] = response
    return update


def _human_review_node(state: CampusQAState) -> CampusQAState:
    payload = dict(state["tool_payload"] or {})
    decision = interrupt(
        {
            "type": "handoff_confirmation",
            "tool": payload.get("name"),
            "preview": payload.get("content"),
            "allowed_decisions": ["approve", "reject"],
        }
    )
    approved = decision == "approve"
    result = tool_result_from_payload(payload)
    response = tool_response(
        result,
        user_id=state.get("user_id"),
        conversation_id=state.get("conversation_id"),
    )
    response["answer_text"] = (
        "已确认转人工请求；当前演示环境未连接外部工单系统，请由人工继续处理。"
        if approved
        else "已取消转人工工单预览，未执行任何写操作。"
    )
    response["data"]["action"] = "human_transfer" if approved else "tool_result"
    response["data"]["tool"]["result"]["approved"] = approved
    response["data"]["tool"]["result"]["executed"] = False
    response["need_user_confirmation"] = False
    response["need_human_transfer"] = approved
    response["actions"] = []
    rp._incr("qa_policy_action_total", action=response["data"]["action"])
    return {
        "graph_path": _next_path(state, f"human_review:{decision}"),
        "response": response,
    }


def _retrieve_node(state: CampusQAState) -> CampusQAState:
    retriever = CampusKnowledgeRetriever(
        retrieval_mode=state["retrieval_mode"],
        environment=state["environment"],
        top_k=state["top_k"],
    )
    documents = retriever.invoke(
        state["query"],
        config={"tags": ["campus-qa-retrieval"]},
    )
    routing = route_candidates(
        documents_to_candidates(documents),
        environment=state["environment"],
    )
    _kb_path, kb_version, _sidecar = rp._resolve_kb()
    return {
        "graph_path": _next_path(state, "retrieve"),
        "documents": candidates_to_documents(routing.visible_candidates),
        "kb_version": kb_version,
        "routing_counts": routing.to_counts(),
    }


def _coverage_node(state: CampusQAState) -> CampusQAState:
    candidates = documents_to_candidates(state.get("documents") or [])
    decision = rp._get_coverage_gate().decide(state["query"], candidates)
    return {
        "graph_path": _next_path(state, "coverage_gate"),
        "coverage_decision": decision.to_dict(),
    }


def _response_node(state: CampusQAState) -> CampusQAState:
    risk_decision = _risk_from_dict(state["risk_decision"])
    coverage_decision = _coverage_from_dict(state["coverage_decision"])
    candidates = documents_to_candidates(state.get("documents") or [])
    decision = rp.ResponsePolicy(state["policy_version"]).decide(
        query=state["query"],
        risk_decision=risk_decision,
        coverage_decision=coverage_decision,
        candidates=candidates,
        environment=state["environment"],
    )
    latency_ms = round((time.perf_counter() - state["started_at"]) * 1000, 2)
    response = rp._to_unified_json(
        decision,
        risk_decision,
        coverage_decision,
        candidates,
        latency_ms=latency_ms,
        user_id=state.get("user_id"),
        conversation_id=state.get("conversation_id"),
        kb_version=state.get("kb_version"),
        policy_routing_counts=state.get("routing_counts"),
    )
    response = rp._apply_small_talk(response, query=state["query"])
    response = rp._apply_llm_fallback(response, query=state["query"])
    rp._incr("qa_policy_action_total", action=response["data"]["action"])
    return {
        "graph_path": _next_path(state, "response_policy"),
        "response": response,
    }


def _finish_node(state: CampusQAState) -> CampusQAState:
    path = _next_path(state, "finish")
    response = state.get("response") or rp._fail_closed_response("langgraph_empty_response")
    thread_id = "pending"
    response = _attach_graph_metadata(
        response,
        thread_id=thread_id,
        path=path,
        interrupted=False,
    )
    rp._log_decision(response, fallback_used=False)
    return {"graph_path": path, "response": response}


def _route_after_risk(
    state: CampusQAState,
) -> Literal["finish", "risk_response", "tool_router"]:
    if state.get("response") is not None:
        return "finish"
    if state["risk_decision"]["risk_action"] in rp.RISK_OVERRIDE_ACTIONS:
        return "risk_response"
    return "tool_router"


def _route_after_tool_router(state: CampusQAState) -> Literal["tool_execute", "retrieve"]:
    return "tool_execute" if state.get("selected_tool") else "retrieve"


def _route_after_tool_execute(state: CampusQAState) -> Literal["human_review", "finish"]:
    payload = state.get("tool_payload") or {}
    return "human_review" if payload.get("requires_confirmation") else "finish"


def _risk_from_dict(payload: dict[str, Any]) -> QueryRiskDecision:
    return QueryRiskDecision(
        risk_action=str(payload["risk_action"]),
        risk_type=str(payload["risk_type"]),
        risk_level=str(payload["risk_level"]),
        rule_version=str(payload["rule_version"]),
        matched_rule_ids=list(payload.get("matched_rule_ids") or []),
        reason_codes=list(payload.get("reason_codes") or []),
        need_human_transfer=bool(payload.get("need_human_transfer")),
        metadata=dict(payload.get("metadata") or {}),
    )


def _coverage_from_dict(payload: dict[str, Any]) -> CoverageDecision:
    features = CoverageFeatures(**dict(payload["features"]))
    return CoverageDecision(
        coverage_action=str(payload["coverage_action"]),
        confidence=float(payload["confidence"]),
        threshold_version=str(payload["threshold_version"]),
        features=features,
        reason_codes=tuple(payload.get("reason_codes") or ()),
    )


def _next_path(state: CampusQAState, node: str) -> list[str]:
    return [*state.get("graph_path", []), node]


def _attach_graph_metadata(
    response: dict[str, Any],
    *,
    thread_id: str,
    path: list[str],
    interrupted: bool,
) -> dict[str, Any]:
    response.setdefault("data", {})["langgraph"] = {
        "enabled": True,
        "graph_version": GRAPH_VERSION,
        "thread_id": thread_id,
        "path": path,
        "interrupted": interrupted,
    }
    return response


def _graph_failure(error_type: str) -> dict[str, Any]:
    return _attach_graph_metadata(
        rp._fail_closed_response(error_type),
        thread_id="unknown",
        path=["graph_failure"],
        interrupted=False,
    )


_GRAPH = build_campus_qa_graph()
_INTERRUPT_GRAPH = build_campus_qa_graph(checkpointer=_CHECKPOINTER)

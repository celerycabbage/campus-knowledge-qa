"""Campus QA retrieval, policy, and API integration package.

Public exports are loaded lazily so lightweight consumers such as Community AI
can reuse an isolated policy component without importing the full QA runtime.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .api import router
    from .api_adapter import handle_campus_qa_request
    from .langgraph_pipeline import run_campus_qa_graph
    from .llm_risk_judge import LLMRiskDecision, LLMRiskJudge
    from .qa_service import CampusQAService, answer_campus_qa
    from .r2_risk_guard import R2RiskGuard

_MODULE_BY_EXPORT = {
    "CampusQAService": ".qa_service",
    "LLMRiskDecision": ".llm_risk_judge",
    "LLMRiskJudge": ".llm_risk_judge",
    "R2RiskGuard": ".r2_risk_guard",
    "answer_campus_qa": ".qa_service",
    "handle_campus_qa_request": ".api_adapter",
    "run_campus_qa_graph": ".langgraph_pipeline",
    "router": ".api",
}

__all__ = [
    "CampusQAService",
    "LLMRiskDecision",
    "LLMRiskJudge",
    "R2RiskGuard",
    "answer_campus_qa",
    "handle_campus_qa_request",
    "run_campus_qa_graph",
    "router",
]


def __getattr__(name: str) -> Any:
    """Load one legacy public export only when it is requested."""
    module_name = _MODULE_BY_EXPORT.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Expose lazy exports to interactive discovery tools."""
    return sorted({*globals(), *__all__})

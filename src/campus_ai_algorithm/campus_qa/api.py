"""FastAPI router for the Campus QA API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, FastAPI
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from campus_ai_algorithm.campus_qa.api_adapter import (
    handle_campus_qa_request,
    resume_campus_qa_request,
)
from campus_ai_algorithm.campus_qa.env_loader import load_local_env
from campus_ai_algorithm.campus_qa.langgraph_pipeline import GRAPH_VERSION, graph_mermaid
from campus_ai_algorithm.campus_qa.observability import (
    metrics_snapshot,
    prometheus_payload,
)

router = APIRouter(tags=["campus-qa"])


class CampusQARequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=500, description="用户输入的校园问题")
    top_k: int = Field(5, ge=1, le=20, description="返回召回候选数量")
    user_id: str | None = Field(None, max_length=128, description="可选用户 ID")
    conversation_id: str | None = Field(None, max_length=128, description="可选会话 ID")


class CampusQAResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thread_id: str = Field(..., min_length=1, max_length=128)
    decision: Literal["approve", "reject"]


@router.post("/api/ai/campus-qa")
def campus_qa(payload: CampusQARequest) -> dict[str, Any]:
    """Handle POST /api/ai/campus-qa requests.

    Args:
        payload: Request body sent by the client.

    Returns:
        Unified campus QA response JSON.
    """
    return handle_campus_qa_request(_model_to_dict(payload))


@router.post("/api/ai/campus-qa/resume")
def campus_qa_resume(payload: CampusQAResumeRequest) -> dict[str, Any]:
    """Resume an interrupted LangGraph human-review workflow."""
    return resume_campus_qa_request(_model_to_dict(payload))


@router.get("/api/ai/campus-qa/graph")
def campus_qa_graph() -> dict[str, str]:
    """Expose the executable graph version and Mermaid definition."""
    return {"graph_version": GRAPH_VERSION, "mermaid": graph_mermaid()}


def create_app() -> FastAPI:
    """Create the standalone knowledge QA service and its web interface."""
    project_root = Path(__file__).resolve().parents[3]
    load_local_env(project_root / ".env")
    os.environ.setdefault(
        "QA_KB_PATH", str(project_root / "data" / "standard_knowledge.jsonl")
    )
    os.environ.setdefault(
        "QA_KB_SIDECAR_PATH",
        str(project_root / "data" / "knowledge_policy_sidecar.jsonl"),
    )
    os.environ.setdefault("QA_CONFIG_DIR", str(project_root / "config"))

    application = FastAPI(
        title="校园知识问答 API",
        description="可独立部署的校园知识检索与安全回答服务",
        version="2.0.0",
    )
    application.include_router(router)

    web_dir = project_root / "web"
    application.mount("/assets", StaticFiles(directory=web_dir), name="assets")

    @application.get("/", include_in_schema=False)
    def web_index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "campus-knowledge-qa"}

    @application.get("/ready")
    def ready() -> dict[str, Any]:
        knowledge_path = Path(os.environ["QA_KB_PATH"])
        sidecar_path = Path(os.environ["QA_KB_SIDECAR_PATH"])
        ready_state = knowledge_path.is_file() and sidecar_path.is_file()
        return {
            "status": "ready" if ready_state else "not_ready",
            "knowledge_base": knowledge_path.is_file(),
            "policy_sidecar": sidecar_path.is_file(),
            "retrieval_mode": os.getenv("QA_RETRIEVAL_MODE", "hybrid"),
            "adaptive_hybrid": os.getenv("QA_HYBRID_ADAPTIVE", "false"),
            "environment": os.getenv("QA_ENVIRONMENT", "test"),
            "orchestration": "langgraph",
            "graph_version": GRAPH_VERSION,
        }

    @application.get("/metrics")
    def metrics() -> Response:
        payload, media_type = prometheus_payload()
        return Response(content=payload, media_type=media_type)

    @application.get("/metrics.json")
    def metrics_json() -> dict[str, Any]:
        return {"metrics": metrics_snapshot()}

    return application


app = create_app()


def _model_to_dict(payload: CampusQARequest) -> dict[str, Any]:
    if hasattr(payload, "model_dump"):
        return payload.model_dump(exclude_none=True)
    return payload.dict(exclude_none=True)

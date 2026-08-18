"""Controlled LLM fallback for questions not covered by the local knowledge base."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from .llm_risk_client import LLMRiskClient

FALLBACK_DISCLAIMER = "以下为通用建议，不代表学校官方规定；具体要求请以学校官方通知为准。"


@dataclass(frozen=True)
class FallbackAnswer:
    answer_text: str
    model: str


class ControlledLLMFallback:
    """Return general guidance only after the local policy has declined to answer."""

    def __init__(self, client: LLMRiskClient | None = None) -> None:
        # A configured client is retained for tests. The runtime client is
        # created lazily so .env loading during FastAPI app creation is honored.
        self.client = client

    @staticmethod
    def enabled() -> bool:
        return os.getenv("QA_LLM_FALLBACK_ENABLED", "false").strip().lower() in {
            "1", "true", "yes", "on"
        }

    def answer(self, query: str) -> FallbackAnswer | None:
        client = self.client or LLMRiskClient()
        result = client.call(_messages(query))
        if not result.ok:
            return None
        try:
            payload = json.loads(result.content)
            if not isinstance(payload, dict) or payload.get("can_answer") is not True:
                return None
            answer = str(payload.get("answer_text") or "").strip()
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        if not answer or len(answer) > 800:
            return None
        return FallbackAnswer(
            answer_text=f"{FALLBACK_DISCLAIMER}\n\n{answer}",
            model=result.model or "configured-llm",
        )


def _messages(query: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": """你是校园知识问答系统的受控兜底模块。仅当本地知识库没有直接答案时，给出不依赖具体学校政策的通用建议。

严格规则：
1. 不得编造学校名称、校内电话、地点、开放时间、收费金额、流程、资格条件或政策。
2. 不得提供规避门禁、作弊、违法、危险、自伤或伤害他人的建议。
3. 对紧急、安全、医疗、心理危机、审批、处分、身份或财务敏感问题，必须拒绝作答。
4. 答案最多 4 条简短建议，并建议用户查看学校官方渠道或联系对应管理部门。
5. 仅输出 JSON：{\"can_answer\": boolean, \"answer_text\": string}。""",
        },
        {"role": "user", "content": f"问题：{query}"},
    ]

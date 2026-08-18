"""Bounded LLM support for low-risk conversational messages."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

from .llm_risk_client import LLMRiskClient

SMALL_TALK_DISCLAIMER = "以下为通用对话，不代表学校官方信息。"
_SMALL_TALK_PATTERNS = (
    r"^(你|您好|你好|嗨|哈喽|hello|hi|早上好|中午好|晚上好|晚安|再见|拜拜|在吗)[！!？?。,.， ]*$",
    r"^(谢谢|感谢|多谢|辛苦了|好的|好吧|明白了|收到)[！!？?。,.， ]*$",
    r"^(你是谁|你能做什么|你会什么|你可以做什么|怎么使用你|如何使用你)[？?！!。,.， ]*$",
    r"^(您好|你好|嗨|哈喽|hello|hi)[！!？?。,.， ]*(请问)?[，, ]*(你是谁|你能做什么|你会什么|你可以做什么|怎么使用你|如何使用你)[？?！!。,.， ]*$",
    r"^(鼓励我一下|给我一句鼓励|讲个笑话|说个笑话|我有点累了|我有点焦虑)[！!？?。,.， ]*$",
)


@dataclass(frozen=True)
class SmallTalkAnswer:
    answer_text: str
    model: str


class ControlledSmallTalk:
    """Answer only deterministic, low-risk conversational intents."""

    def __init__(self, client: LLMRiskClient | None = None) -> None:
        self.client = client

    @staticmethod
    def enabled() -> bool:
        return os.getenv("QA_LLM_SMALL_TALK_ENABLED", "false").strip().lower() in {
            "1", "true", "yes", "on"
        }

    @staticmethod
    def matches(query: str) -> bool:
        text = str(query or "").strip().lower()
        return len(text) <= 80 and any(re.fullmatch(pattern, text) for pattern in _SMALL_TALK_PATTERNS)

    def answer(self, query: str) -> SmallTalkAnswer | None:
        result = (self.client or LLMRiskClient()).call(_messages(query))
        if not result.ok:
            return None
        try:
            payload = json.loads(result.content)
            answer = str(payload.get("answer_text") or "").strip() if isinstance(payload, dict) else ""
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        if not answer or len(answer) > 400:
            return None
        return SmallTalkAnswer(
            answer_text=f"{SMALL_TALK_DISCLAIMER}\n\n{answer}",
            model=result.model or "configured-llm",
        )


def _messages(query: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": """你是校园知识问答应用中的简短闲聊助手。只回复问候、感谢、能力说明、鼓励或轻松笑话。

规则：
1. 使用中文，最多 3 句话，语气友好简洁。
2. 不提供医疗、心理危机、安全、法律、财务、审批、隐私或学校具体规定的建议。
3. 不编造学校事实；遇到校园具体事务，应提示用户提出具体校园问题。
4. 仅输出 JSON：{\"answer_text\": string}。""",
        },
        {"role": "user", "content": str(query)},
    ]

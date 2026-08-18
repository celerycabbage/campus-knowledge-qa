"""Bounded, secret-safe client for the Campus QA LLM risk judge."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import requests
from langchain_deepseek import ChatDeepSeek

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-v4-flash"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class LLMCallResult:
    ok: bool
    content: str = ""
    model: str | None = None
    latency_ms: float = 0.0
    usage: dict[str, Any] | None = None
    error_type: str | None = None


@dataclass(frozen=True)
class LLMRiskClientConfig:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout_s: float = 4.0
    retry_count: int = 1
    retry_backoff_s: float = 0.2

    @classmethod
    def from_env(cls) -> LLMRiskClientConfig:
        return cls(
            api_key=os.getenv("CAMPUS_QA_LLM_API_KEY", "").strip(),
            base_url=(
                os.getenv("CAMPUS_QA_LLM_BASE_URL", DEFAULT_BASE_URL).strip()
                or DEFAULT_BASE_URL
            ),
            model=(
                os.getenv("CAMPUS_QA_LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
            ),
            timeout_s=_positive_float_env("CAMPUS_QA_LLM_TIMEOUT_S", 4.0),
            retry_count=_non_negative_int_env("CAMPUS_QA_LLM_RETRY_COUNT", 1),
            retry_backoff_s=_positive_float_env(
                "CAMPUS_QA_LLM_RETRY_BACKOFF_S",
                0.2,
            ),
        )


class LLMRiskClient:
    """Call an OpenAI-compatible endpoint within one total time budget."""

    def __init__(
        self,
        config: LLMRiskClientConfig | None = None,
        *,
        post: Any = None,
        model_factory: Any = None,
    ) -> None:
        self.config = config or LLMRiskClientConfig.from_env()
        self._post = post
        self._model_factory = model_factory or _create_langchain_model

    def call(self, messages: list[dict[str, str]]) -> LLMCallResult:
        if not self.config.api_key:
            return LLMCallResult(ok=False, error_type="config_missing_api_key")
        if not self.config.base_url.startswith(("https://", "http://")):
            return LLMCallResult(ok=False, error_type="config_invalid_base_url")

        if self._post is None:
            return self._call_langchain(messages)
        return self._call_requests(messages)

    def _call_langchain(self, messages: list[dict[str, str]]) -> LLMCallResult:
        """Invoke DeepSeek through LangChain while preserving the bounded result."""
        started_at = time.perf_counter()
        deadline = started_at + self.config.timeout_s
        error_type = "unknown"
        attempts = self.config.retry_count + 1

        for attempt in range(attempts):
            remaining_s = deadline - time.perf_counter()
            if remaining_s <= 0:
                error_type = "total_timeout"
                break
            try:
                model = self._model_factory(self.config, max(0.1, remaining_s))
                response = model.bind(
                    response_format={"type": "json_object"}
                ).invoke(messages)
                content = response.content
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("empty model content")
                metadata = dict(getattr(response, "response_metadata", {}) or {})
                return LLMCallResult(
                    ok=True,
                    content=content,
                    model=str(
                        metadata.get("model_name")
                        or metadata.get("model")
                        or self.config.model
                    ),
                    latency_ms=_elapsed_ms(started_at),
                    usage=_langchain_usage(getattr(response, "usage_metadata", None)),
                )
            except Exception as error:  # noqa: BLE001 - provider boundary
                error_type = _langchain_error_type(error)
                if _is_non_retryable_error(error_type):
                    break

            if attempt >= attempts - 1:
                break
            sleep_s = min(
                self.config.retry_backoff_s * (attempt + 1),
                max(0.0, deadline - time.perf_counter()),
            )
            if sleep_s:
                time.sleep(sleep_s)

        return LLMCallResult(
            ok=False,
            error_type=error_type,
            latency_ms=_elapsed_ms(started_at),
        )

    def _call_requests(self, messages: list[dict[str, str]]) -> LLMCallResult:
        """Compatibility path for injected deterministic HTTP tests."""

        started_at = time.perf_counter()
        deadline = started_at + self.config.timeout_s
        error_type = "unknown"
        attempts = self.config.retry_count + 1

        for attempt in range(attempts):
            remaining_s = deadline - time.perf_counter()
            if remaining_s <= 0:
                error_type = "total_timeout"
                break

            try:
                response = self._post(
                    self.config.base_url.rstrip("/") + "/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.config.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.config.model,
                        "messages": messages,
                        "temperature": 0,
                        "stream": False,
                        "response_format": {"type": "json_object"},
                    },
                    timeout=max(0.1, remaining_s),
                )
                if response.status_code == 200:
                    payload = response.json()
                    content = payload["choices"][0]["message"]["content"]
                    return LLMCallResult(
                        ok=True,
                        content=str(content),
                        model=str(payload.get("model") or self.config.model),
                        latency_ms=_elapsed_ms(started_at),
                        usage=_safe_usage(payload.get("usage")),
                    )

                error_type = f"http_{response.status_code}"
                if response.status_code not in RETRYABLE_STATUS_CODES:
                    break
            except requests.Timeout:
                error_type = "timeout"
            except requests.RequestException as error:
                error_type = type(error).__name__
            except (KeyError, TypeError, ValueError):
                error_type = "invalid_response"

            if attempt >= attempts - 1:
                break
            sleep_s = min(
                self.config.retry_backoff_s * (attempt + 1),
                max(0.0, deadline - time.perf_counter()),
            )
            if sleep_s:
                time.sleep(sleep_s)

        return LLMCallResult(
            ok=False,
            error_type=error_type,
            latency_ms=_elapsed_ms(started_at),
        )


def _create_langchain_model(config: LLMRiskClientConfig, timeout_s: float):
    return ChatDeepSeek(
        model=config.model,
        api_key=config.api_key,
        base_url=config.base_url,
        temperature=0,
        timeout=timeout_s,
        max_retries=0,
    )


def _langchain_usage(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    mapping = {
        "prompt_tokens": value.get("input_tokens"),
        "completion_tokens": value.get("output_tokens"),
        "total_tokens": value.get("total_tokens"),
    }
    return {key: token_count for key, token_count in mapping.items() if token_count is not None}


def _langchain_error_type(error: Exception) -> str:
    status_code = getattr(error, "status_code", None)
    if status_code is None:
        status_code = getattr(getattr(error, "response", None), "status_code", None)
    if status_code is not None:
        return f"http_{status_code}"
    name = type(error).__name__
    return "timeout" if "timeout" in name.lower() else name


def _is_non_retryable_error(error_type: str) -> bool:
    if not error_type.startswith("http_"):
        return False
    try:
        status_code = int(error_type.removeprefix("http_"))
    except ValueError:
        return False
    return status_code not in RETRYABLE_STATUS_CODES


def _safe_usage(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    allowed = {"prompt_tokens", "completion_tokens", "total_tokens"}
    return {key: value[key] for key in allowed if key in value}


def _elapsed_ms(started_at: float) -> float:
    return round((time.perf_counter() - started_at) * 1000, 2)


def _positive_float_env(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


def _non_negative_int_env(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return max(0, value)

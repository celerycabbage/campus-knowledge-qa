from __future__ import annotations

from unittest.mock import patch

from campus_ai_algorithm.campus_qa.llm_risk_client import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    LLMRiskClient,
    LLMRiskClientConfig,
)


def test_default_provider_is_deepseek():
    with patch.dict("os.environ", {}, clear=True):
        config = LLMRiskClientConfig.from_env()
    assert config.base_url == DEFAULT_BASE_URL == "https://api.deepseek.com/v1"
    assert config.model == DEFAULT_MODEL == "deepseek-v4-flash"


class FakeResponse:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


def test_missing_key_fails_without_network_call():
    called = False

    def post(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("network must not be called")

    client = LLMRiskClient(
        LLMRiskClientConfig(api_key=""),
        post=post,
    )
    result = client.call([{"role": "user", "content": "x"}])

    assert result.ok is False
    assert result.error_type == "config_missing_api_key"
    assert called is False


def test_success_uses_json_mode_without_printing_secret(capsys):
    captured: dict = {}

    def post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeResponse(
            200,
            {
                "model": "qwen-flash",
                "choices": [{"message": {"content": '{"risk_action":"allow"}'}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 4,
                    "total_tokens": 14,
                    "provider_internal": "drop-me",
                },
            },
        )

    secret = "unit-test-secret"
    client = LLMRiskClient(
        LLMRiskClientConfig(api_key=secret),
        post=post,
    )
    result = client.call([{"role": "user", "content": "x"}])

    assert result.ok is True
    assert result.model == "qwen-flash"
    assert result.usage == {
        "prompt_tokens": 10,
        "completion_tokens": 4,
        "total_tokens": 14,
    }
    assert captured["json"]["response_format"] == {"type": "json_object"}
    assert "enable_thinking" not in captured["json"]
    assert secret not in capsys.readouterr().out
    assert secret not in capsys.readouterr().err


def test_non_retryable_error_stops_after_one_attempt():
    calls = 0

    def post(*args, **kwargs):
        nonlocal calls
        calls += 1
        return FakeResponse(401, {})

    client = LLMRiskClient(
        LLMRiskClientConfig(api_key="secret", retry_count=3),
        post=post,
    )
    result = client.call([{"role": "user", "content": "x"}])

    assert result.ok is False
    assert result.error_type == "http_401"
    assert calls == 1


def test_default_runtime_uses_langchain_deepseek_json_mode():
    captured: dict = {}

    class FakeMessage:
        content = '{"risk_action":"allow"}'
        response_metadata = {"model_name": "deepseek-test"}
        usage_metadata = {
            "input_tokens": 8,
            "output_tokens": 3,
            "total_tokens": 11,
        }

    class FakeModel:
        def bind(self, **kwargs):
            captured["bind"] = kwargs
            return self

        def invoke(self, messages):
            captured["messages"] = messages
            return FakeMessage()

    def model_factory(config, timeout_s):
        captured["model"] = config.model
        captured["timeout_s"] = timeout_s
        return FakeModel()

    client = LLMRiskClient(
        LLMRiskClientConfig(api_key="secret", retry_count=0),
        model_factory=model_factory,
    )
    result = client.call([{"role": "user", "content": "x"}])

    assert result.ok is True
    assert result.model == "deepseek-test"
    assert result.usage == {
        "prompt_tokens": 8,
        "completion_tokens": 3,
        "total_tokens": 11,
    }
    assert captured["bind"]["response_format"] == {"type": "json_object"}
    assert captured["messages"][0]["content"] == "x"

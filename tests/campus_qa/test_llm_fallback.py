from campus_ai_algorithm.campus_qa.llm_fallback import ControlledLLMFallback
from campus_ai_algorithm.campus_qa.llm_risk_client import LLMCallResult


class FakeClient:
    def __init__(self, result):
        self.result = result

    def call(self, messages):
        return self.result


def test_controlled_fallback_returns_labeled_general_guidance():
    result = LLMCallResult(
        ok=True,
        content='{"can_answer": true, "answer_text": "先拆分目标，再安排复习时间。"}',
        model="test-model",
    )
    answer = ControlledLLMFallback(FakeClient(result)).answer("如何安排复习")
    assert answer is not None
    assert answer.model == "test-model"
    assert answer.answer_text.startswith("以下为通用建议")


def test_controlled_fallback_rejects_invalid_or_refused_output():
    refused = LLMCallResult(ok=True, content='{"can_answer": false, "answer_text": ""}')
    invalid = LLMCallResult(ok=True, content="not-json")
    assert ControlledLLMFallback(FakeClient(refused)).answer("query") is None
    assert ControlledLLMFallback(FakeClient(invalid)).answer("query") is None

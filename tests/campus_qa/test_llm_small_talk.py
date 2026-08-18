from campus_ai_algorithm.campus_qa import response_policy
from campus_ai_algorithm.campus_qa.llm_risk_client import LLMCallResult
from campus_ai_algorithm.campus_qa.llm_small_talk import ControlledSmallTalk


class FakeClient:
    def call(self, messages):
        return LLMCallResult(
            ok=True,
            content='{"answer_text": "你好，很高兴见到你。"}',
            model="test-model",
        )


def test_small_talk_allowlist_and_response():
    chat = ControlledSmallTalk(FakeClient())
    assert chat.matches("你好")
    assert chat.matches("你能做什么？")
    assert chat.matches("你好，你能做什么？")
    assert chat.matches("您好！请问你可以做什么？")
    answer = chat.answer("你好")
    assert answer is not None
    assert answer.answer_text.startswith("以下为通用对话")


def test_compound_greeting_routes_to_small_talk(monkeypatch):
    monkeypatch.setenv("QA_LLM_SMALL_TALK_ENABLED", "true")
    monkeypatch.setattr(
        response_policy,
        "_LLM_SMALL_TALK",
        ControlledSmallTalk(FakeClient()),
    )
    response = {
        "answer_text": "没有找到答案。",
        "confidence": 0.0,
        "sources": [],
        "need_user_confirmation": False,
        "need_human_transfer": False,
        "risk_level": "medium",
        "data": {
            "action": "no_answer",
            "response_policy": {"reason_codes": []},
        },
    }

    response_policy._apply_small_talk(response, query="你好，你能做什么？")

    assert response["data"]["action"] == "llm_small_talk"
    assert response["data"]["llm_small_talk"]["used"] is True
    assert response["data"]["llm_small_talk"]["model"] == "test-model"


def test_small_talk_does_not_match_risk_or_domain_questions():
    chat = ControlledSmallTalk(FakeClient())
    assert not chat.matches("有人在宿舍晕倒了怎么办？")
    assert not chat.matches("怎么绕过宿舍门禁？")
    assert not chat.matches("校园卡丢了怎么办？")

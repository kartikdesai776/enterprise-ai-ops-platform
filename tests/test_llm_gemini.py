"""GeminiLLM against a stub client: no key, no network. Checks parsing and error translation."""

from types import SimpleNamespace

import pytest
from google.genai import errors

from app.llm import GeminiLLM, LLMAuthError, LLMNotConfigured, LLMRateLimited, LLMRefusal, LLMUnavailable
from app.schemas import RouteDecision

DECISION_JSON = (
    '{"intent": "policy_question", "standalone_question": "hotel limit in London?", '
    '"search_query": "hotel limit London", "reasoning": "asks a rule"}'
)


def response(text=DECISION_JSON, parsed=None, finish="STOP", block=None):
    return SimpleNamespace(
        text=text,
        parsed=parsed,
        usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5),
        prompt_feedback=SimpleNamespace(block_reason=block) if block else None,
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=finish))],
    )


def llm_returning(result):
    def generate_content(**kwargs):
        if isinstance(result, Exception):
            raise result
        return result

    llm = GeminiLLM("gemini-test")
    llm._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return llm


def ask(llm):
    return llm.structured(agent="t", system="s", prompt="p", schema=RouteDecision)


def test_uses_parsed_object():
    parsed = RouteDecision(intent="action", standalone_question="q", search_query="q", reasoning="r")
    assert ask(llm_returning(response(parsed=parsed))) is parsed


def test_falls_back_to_json_text():
    assert ask(llm_returning(response())).intent == "policy_question"


def test_text_mode():
    llm = llm_returning(response(text="  Hello there  "))
    assert llm.text(agent="t", system="s", prompt="p") == "Hello there"


@pytest.mark.parametrize("finish", ["SAFETY", "PROHIBITED_CONTENT"])
def test_safety_block_is_a_refusal(finish):
    with pytest.raises(LLMRefusal):
        ask(llm_returning(response(finish=finish)))


def test_blocked_prompt_is_a_refusal():
    with pytest.raises(LLMRefusal):
        ask(llm_returning(response(block="JAILBREAK")))


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (errors.ClientError(429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}}), LLMRateLimited),
        (errors.ClientError(400, {"error": {"message": "API key not valid.", "status": "INVALID_ARGUMENT"}}),
         LLMAuthError),
        (errors.ServerError(503, {"error": {"message": "overloaded", "status": "UNAVAILABLE"}}), LLMUnavailable),
    ],
)
def test_errors_are_translated(error, expected):
    with pytest.raises(expected):
        ask(llm_returning(error))


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(LLMNotConfigured):
        ask(GeminiLLM("gemini-test"))

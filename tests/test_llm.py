import httpx
import pytest
import respx

from caia_llm_client import LLMClient, LLMBudgetExceeded, LLMError


def _cli() -> LLMClient:
    return LLMClient(base_url="http://ll:4000", api_key="k", cap_usd_per_hour=1.0)


@respx.mock
def test_chat_success_records_cost():
    respx.post("http://ll:4000/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hi"}}],
                "usage": {"total_cost": 0.02},
            },
        )
    )
    c = _cli()
    r = c.chat([{"role": "user", "content": "hi"}])
    assert r["choices"][0]["message"]["content"] == "hi"
    assert c.cap.spent() == pytest.approx(0.02)


@respx.mock
def test_chat_error_status_raises():
    respx.post("http://ll:4000/v1/chat/completions").mock(return_value=httpx.Response(500, text="nope"))
    with pytest.raises(LLMError):
        _cli().chat([{"role": "user", "content": "hi"}])


@respx.mock
def test_budget_exceeded_blocks_call():
    c = _cli()
    c.cap.record(1.5)  # already over
    with pytest.raises(LLMBudgetExceeded):
        c.chat([{"role": "user", "content": "hi"}])


@respx.mock
def test_decide_parses_json_content():
    respx.post("http://ll:4000/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"action": "retry"}'}}], "usage": {"total_cost": 0.01}},
        )
    )
    got = _cli().decide("what?", schema={"type": "object"})
    assert got == {"action": "retry"}


@respx.mock
def test_chat_uses_default_model_when_none():
    route = respx.post("http://ll:4000/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": ""}}], "usage": {"total_cost": 0.001}})
    )
    _cli().chat([{"role": "user", "content": "x"}])
    body = route.calls[0].request.content.decode()
    assert "deepseek" in body  # default model contains 'deepseek'


@respx.mock
def test_authorization_header_set():
    route = respx.post("http://ll:4000/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": ""}}]})
    )
    _cli().chat([{"role": "user", "content": "x"}])
    assert route.calls[0].request.headers.get("authorization") == "Bearer k"

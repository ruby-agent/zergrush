import asyncio

import pytest

from zergrush.config import ModelSpec
from zergrush.providers import (
    HttpProvider,
    ProviderError,
    build_anthropic,
    build_openai_chat,
    build_openai_responses,
    parse_anthropic,
    parse_openai_chat,
    parse_openai_responses,
)


def spec(api, **kw):
    return ModelSpec(name="m", family="f", api=api, model="model-id", key_env="ZR_TEST_KEY", **kw)


def test_anthropic_request_and_response(monkeypatch):
    monkeypatch.setenv("ZR_TEST_KEY", "k1")
    req = build_anthropic(spec("anthropic", max_tokens=100), "sys", "hello")
    assert req.url == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == "k1" and "anthropic-version" in req.headers
    assert req.body == {"model": "model-id", "max_tokens": 100, "system": "sys",
                        "messages": [{"role": "user", "content": "hello"}]}
    assert "temperature" not in req.body  # only sent when configured
    c = parse_anthropic({"content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "hi"}],
                         "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 3},
                         "stop_reason": "end_turn"})
    assert (c.text, c.tokens_in, c.tokens_out) == ("hi", 15, 3)
    with pytest.raises(ProviderError):
        parse_anthropic({"content": [], "stop_reason": "refusal"})


def test_openai_responses_request_and_response(monkeypatch):
    monkeypatch.setenv("ZR_TEST_KEY", "k2")
    req = build_openai_responses(spec("openai-responses", temperature=0.5), "sys", "hello")
    assert req.url == "https://api.openai.com/v1/responses"
    assert req.headers["authorization"] == "Bearer k2"
    assert req.body["input"] == "hello" and req.body["instructions"] == "sys"
    assert req.body["temperature"] == 0.5 and req.body["max_output_tokens"] == 2000
    data = {"output": [{"type": "reasoning", "summary": []},
                       {"type": "message", "content": [{"type": "output_text", "text": "a"},
                                                       {"type": "output_text", "text": "b"}]}],
            "usage": {"input_tokens": 7, "output_tokens": 2}, "status": "completed"}
    c = parse_openai_responses(data)
    assert (c.text, c.tokens_in, c.tokens_out) == ("ab", 7, 2)


def test_openai_chat_request_and_response(monkeypatch):
    monkeypatch.setenv("ZR_TEST_KEY", "k3")
    s = spec("openai-chat", base_url="https://openrouter.example/api/v1", extra={"provider": {"sort": "price"}})
    req = build_openai_chat(s, "sys", "hello")
    assert req.url == "https://openrouter.example/api/v1/chat/completions"
    assert req.body["messages"][0] == {"role": "system", "content": "sys"}
    assert req.body["provider"] == {"sort": "price"}
    c = parse_openai_chat({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 4, "completion_tokens": 1}})
    assert (c.text, c.tokens_in, c.tokens_out) == ("ok", 4, 1)
    with pytest.raises(ProviderError):
        parse_openai_chat({"error": {"message": "bad"}})


def test_http_provider_retries_then_succeeds(monkeypatch):
    monkeypatch.setenv("ZR_TEST_KEY", "k")
    attempts = []

    async def transport(req, timeout):
        attempts.append(req.url)
        if len(attempts) < 3:
            raise ProviderError("HTTP 429", status=429, retryable=True)
        return {"choices": [{"message": {"content": "done"}}], "usage": {}}

    p = HttpProvider(transport=transport, retries=2, backoff=0)
    c = asyncio.run(p.complete(spec("openai-chat"), "", "x"))
    assert c.text == "done" and len(attempts) == 3


def test_http_provider_does_not_retry_client_errors(monkeypatch):
    monkeypatch.setenv("ZR_TEST_KEY", "k")
    attempts = []

    async def transport(req, timeout):
        attempts.append(1)
        raise ProviderError("HTTP 400", status=400, retryable=False)

    with pytest.raises(ProviderError):
        asyncio.run(HttpProvider(transport=transport, backoff=0).complete(spec("anthropic"), "", "x"))
    assert len(attempts) == 1


def test_missing_key_fails_before_network(monkeypatch):
    monkeypatch.delenv("ZR_TEST_KEY", raising=False)

    async def transport(req, timeout):  # pragma: no cover - must not be reached
        raise AssertionError("network used")

    with pytest.raises(ProviderError, match="ZR_TEST_KEY"):
        asyncio.run(HttpProvider(transport=transport).complete(spec("anthropic"), "", "x"))

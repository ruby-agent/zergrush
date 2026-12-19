"""Model providers.

Three wire formats are supported, each as a pair of pure functions
(build request, parse response) plus a shared HTTP transport:

- ``anthropic``         POST {base_url}/v1/messages
- ``openai-responses``  POST {base_url}/responses
- ``openai-chat``       POST {base_url}/chat/completions  (OpenRouter, vLLM, routers, ...)

Plus ``fake``, a deterministic offline provider used by tests and ``--dry-run``.

HTTP uses ``urllib`` in a worker thread, so the package needs no HTTP library.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Protocol

from zergrush.config import ModelSpec

ANTHROPIC_VERSION = "2023-06-01"


@dataclass
class Completion:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    stop_reason: str = ""


class ProviderError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class Provider(Protocol):
    async def complete(self, spec: ModelSpec, system: str, prompt: str) -> Completion: ...


@dataclass
class HttpRequest:
    url: str
    headers: dict[str, str]
    body: dict[str, Any]


# ---------------------------------------------------------------- anthropic


def build_anthropic(spec: ModelSpec, system: str, prompt: str) -> HttpRequest:
    body: dict[str, Any] = {
        "model": spec.model,
        "max_tokens": spec.max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        body["system"] = system
    if spec.temperature is not None:
        body["temperature"] = spec.temperature
    body.update(spec.extra)
    headers = {
        "content-type": "application/json",
        "anthropic-version": ANTHROPIC_VERSION,
    }
    key = spec.api_key()
    if key:
        headers["x-api-key"] = key
    return HttpRequest(f"{spec.base_url}/v1/messages", headers, body)


def parse_anthropic(data: dict[str, Any]) -> Completion:
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    usage = data.get("usage") or {}
    tokens_in = (
        int(usage.get("input_tokens") or 0)
        + int(usage.get("cache_creation_input_tokens") or 0)
        + int(usage.get("cache_read_input_tokens") or 0)
    )
    stop = data.get("stop_reason") or ""
    if stop == "refusal" and not text:
        raise ProviderError("model refused the request", retryable=False)
    return Completion(text, tokens_in, int(usage.get("output_tokens") or 0), stop)


# --------------------------------------------------------- openai responses


def _bearer(spec: ModelSpec) -> dict[str, str]:
    headers = {"content-type": "application/json"}
    key = spec.api_key()
    if key:
        headers["authorization"] = f"Bearer {key}"
    return headers


def build_openai_responses(spec: ModelSpec, system: str, prompt: str) -> HttpRequest:
    body: dict[str, Any] = {
        "model": spec.model,
        "input": prompt,
        "max_output_tokens": spec.max_tokens,
        "store": False,
    }
    if system:
        body["instructions"] = system
    if spec.temperature is not None:
        body["temperature"] = spec.temperature
    body.update(spec.extra)
    return HttpRequest(f"{spec.base_url}/responses", _bearer(spec), body)


def parse_openai_responses(data: dict[str, Any]) -> Completion:
    if data.get("error"):
        raise ProviderError(str(data["error"]))
    parts: list[str] = []
    if isinstance(data.get("output_text"), str):
        parts.append(data["output_text"])
    else:
        for item in data.get("output", []) or []:
            if item.get("type") != "message":
                continue
            for c in item.get("content", []) or []:
                if c.get("type") == "output_text":
                    parts.append(c.get("text", ""))
    usage = data.get("usage") or {}
    return Completion(
        "".join(parts),
        int(usage.get("input_tokens") or 0),
        int(usage.get("output_tokens") or 0),
        str(data.get("status") or ""),
    )


# ------------------------------------------------------------- openai chat


def build_openai_chat(spec: ModelSpec, system: str, prompt: str) -> HttpRequest:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body: dict[str, Any] = {"model": spec.model, "messages": messages, "max_tokens": spec.max_tokens}
    if spec.temperature is not None:
        body["temperature"] = spec.temperature
    body.update(spec.extra)
    return HttpRequest(f"{spec.base_url}/chat/completions", _bearer(spec), body)


def parse_openai_chat(data: dict[str, Any]) -> Completion:
    if data.get("error"):
        raise ProviderError(str(data["error"]))
    choices = data.get("choices") or []
    if not choices:
        raise ProviderError("no choices in response")
    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    if isinstance(content, list):  # some routers return content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    usage = data.get("usage") or {}
    return Completion(
        content,
        int(usage.get("prompt_tokens") or 0),
        int(usage.get("completion_tokens") or 0),
        str(choices[0].get("finish_reason") or ""),
    )


# ---------------------------------------------------------------- transport

Transport = Callable[[HttpRequest, float], Awaitable[dict[str, Any]]]


def _post_sync(req: HttpRequest, timeout: float) -> dict[str, Any]:
    data = json.dumps(req.body).encode("utf-8")
    r = urllib.request.Request(req.url, data=data, headers=req.headers, method="POST")
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        retryable = e.code == 429 or e.code >= 500
        raise ProviderError(f"HTTP {e.code}: {detail}", status=e.code, retryable=retryable) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise ProviderError(f"network error: {e}", retryable=True) from None
    except json.JSONDecodeError as e:
        raise ProviderError(f"bad JSON from server: {e}") from None


async def urllib_transport(req: HttpRequest, timeout: float) -> dict[str, Any]:
    return await asyncio.to_thread(_post_sync, req, timeout)


_WIRE = {
    "anthropic": (build_anthropic, parse_anthropic),
    "openai-responses": (build_openai_responses, parse_openai_responses),
    "openai-chat": (build_openai_chat, parse_openai_chat),
}


class HttpProvider:
    def __init__(self, transport: Transport = urllib_transport, retries: int = 2, backoff: float = 2.0):
        self.transport = transport
        self.retries = retries
        self.backoff = backoff

    async def complete(self, spec: ModelSpec, system: str, prompt: str) -> Completion:
        build, parse = _WIRE[spec.api]
        if spec.key_env and not spec.api_key():
            raise ProviderError(f"env var {spec.key_env} is not set")
        req = build(spec, system, prompt)
        attempt = 0
        while True:
            try:
                return parse(await self.transport(req, spec.timeout))
            except ProviderError as e:
                if not e.retryable or attempt >= self.retries:
                    raise
                attempt += 1
                await asyncio.sleep(self.backoff * attempt + random.random())


# --------------------------------------------------------------------- fake


class FakeProvider:
    """Deterministic offline provider.

    It recognises the stage from the prompt and answers in the JSON shape that
    stage asks for, so a whole run can execute with no network. Ideas are
    drawn from a small vocabulary so clusters form naturally.

    As a matcher it says ``full`` when the target text appears in the idea,
    ``partial`` when they share a word of five letters or more, else ``none``.
    A judge whose family name has an even number of letters is strict: it
    downgrades ``full`` to ``partial`` for combined (cross) ideas, so two judges
    disagree on those.
    """

    THEMES = ["shared checklist", "weekly digest", "pairing hour", "small bot", "quiet audit"]

    def __init__(self, delay: float = 0.0, fail_models: set[str] | None = None):
        self.delay = delay
        self.fail_models = fail_models or set()
        self.calls = 0

    async def complete(self, spec: ModelSpec, system: str, prompt: str) -> Completion:
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if spec.name in self.fail_models:
            raise ProviderError(f"fake failure for {spec.name}")
        seed = sum(map(ord, spec.name + prompt)) % 997
        if "STAGE: match" in prompt:
            text = json.dumps({"matches": _fake_matches(spec, prompt)})
        elif "STAGE: spread" in prompt:
            n = _int_after(prompt, "exactly", 3)
            ideas = [
                {"text": f"{self.THEMES[(seed + i) % len(self.THEMES)]}: idea from {spec.family} #{i}"}
                for i in range(n)
            ]
            text = json.dumps({"ideas": ideas})
        elif "STAGE: cross" in prompt:
            n = _int_after(prompt, "exactly", 3)
            ids = re.findall(r"\[(I\d+)\]", prompt)
            ideas = []
            for i in range(n):
                srcs = ids[(seed + i) % max(len(ids), 1) :][:2] if ids else []
                theme = self.THEMES[(seed + i) % len(self.THEMES)]
                ideas.append({"text": f"{theme} combined by {spec.family} #{i}", "sources": srcs})
            text = json.dumps({"ideas": ideas})
        elif "STAGE: judge" in prompt:
            ids = re.findall(r"\[(I\d+)\]", prompt)
            scores = [{"id": i, "score": (seed + k) % 10 + 1, "why": "fake"} for k, i in enumerate(ids)]
            text = json.dumps({"scores": scores})
        elif "STAGE: cluster" in prompt:
            groups: dict[str, list[str]] = {}
            for iid, body in re.findall(r"\[(I\d+)\] (.*)", prompt):
                theme = next((t for t in self.THEMES if t in body), "other")
                groups.setdefault(theme, []).append(iid)
            clusters = [{"id": f"C{k + 1}", "title": t, "members": m} for k, (t, m) in enumerate(groups.items())]
            text = json.dumps({"clusters": clusters})
        elif "STAGE: angles" in prompt:
            n = _int_after(prompt, "exactly", 6)
            text = json.dumps({"angles": [f"vantage {k + 1} seen by {spec.family}" for k in range(n)]})
        elif "STAGE: merge" in prompt:
            cids = re.findall(r"\[(C\d+)\]", prompt)
            text = "Final answer (fake). Strongest themes: " + ", ".join(f"[{c}]" for c in cids[:3])
        else:
            text = f"fake answer from {spec.name}"
        tokens_in = max(1, len(system + prompt) // 4)
        return Completion(text, tokens_in, max(1, len(text) // 4), "end_turn")


def _fake_matches(spec: ModelSpec, prompt: str) -> list[dict[str, Any]]:
    head, _, ideas_part = prompt.partition("\nIDEAS:\n")
    targets_part = head.partition("\nTARGETS:\n")[2]
    targets = [(tid, re.sub(r" \(notes: .*\)$", "", body).lower())
               for tid, body in re.findall(r"^\[([^\]]+)\] (.*)$", targets_part, re.M)]
    strict = len(spec.family) % 2 == 0
    out = []
    for iid, body in re.findall(r"^\[(I\d+)\] (.*)$", ideas_part, re.M):
        low = body.lower()
        words = set(re.findall(r"[a-z]{5,}", low))
        verdicts = {}
        for tid, ttext in targets:
            if ttext in low:
                verdicts[tid] = "partial" if strict and "combined" in low else "full"
            elif words & set(re.findall(r"[a-z]{5,}", ttext)):
                verdicts[tid] = "partial"
            else:
                verdicts[tid] = "none"
        out.append({"id": iid, "targets": verdicts})
    return out


def _int_after(text: str, word: str, default: int) -> int:
    m = re.search(rf"{word} (\d+)", text)
    return int(m.group(1)) if m else default


class Router:
    """Dispatch by ``spec.api``. Tests can swap any provider."""

    def __init__(self, http: Provider | None = None, fake: Provider | None = None):
        self.http = http or HttpProvider()
        self.fake = fake or FakeProvider()

    async def complete(self, spec: ModelSpec, system: str, prompt: str) -> Completion:
        provider = self.fake if spec.api == "fake" else self.http
        return await provider.complete(spec, system, prompt)

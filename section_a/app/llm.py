"""OpenAI-compatible chat client (OpenAI, Groq, OpenRouter, Together, vLLM, Ollama ...) with a per-case call budget."""
from __future__ import annotations

import json
import os
import re
import time

import asyncio

from openai import AsyncOpenAI, BadRequestError, RateLimitError


class BudgetExceeded(Exception):
    pass


class LLMError(Exception):
    pass


def _client() -> AsyncOpenAI:
    base = os.environ.get("LLM_BASE_URL") or None
    key = os.environ.get("LLM_API_KEY") or "not-needed"  # Ollama ignores the key
    return AsyncOpenAI(base_url=base, api_key=key, timeout=float(os.environ.get("LLM_TIMEOUT_S", "90")), max_retries=0)


_CLIENT: AsyncOpenAI | None = None
_JSON_MODE = {"supported": os.environ.get("LLM_JSON_MODE", "1") != "0"}


def extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        val = json.loads(text)
        return val if isinstance(val, dict) else {"value": val}
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start != -1:  # first balanced {...} that parses
        depth = 0
        for i in range(start, len(text)):
            depth += text[i] == "{"
            depth -= text[i] == "}"
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    break
        start = text.find("{", start + 1)
    raise LLMError(f"no JSON object in model output: {text[:200]!r}")


class LLM:
    """One instance per case. Every request (including retries) counts toward max_calls."""

    def __init__(self, tracer, max_calls: int | None = None):
        global _CLIENT
        _CLIENT = _CLIENT or _client()
        self.model = os.environ.get("LLM_MODEL", "llama3.1")
        self.max_calls = max_calls or int(os.environ.get("LLM_MAX_CALLS", "10"))
        self.calls = 0
        self.tracer = tracer

    @property
    def remaining(self) -> int:
        return self.max_calls - self.calls

    async def json(self, agent: str, system: str, user: str, purpose: str, attempts: int = 2) -> dict:
        last = None
        for _ in range(attempts):
            if self.calls >= self.max_calls:
                raise BudgetExceeded(f"LLM call budget of {self.max_calls} used up")
            self.calls += 1
            t0 = time.perf_counter()
            try:
                text = await self._chat(system, user)
                if not text.strip():
                    raise LLMError("empty model output")
                out = extract_json(text)
                self.tracer.log(agent, "plan", None, {"purpose": purpose}, "ok", (time.perf_counter() - t0) * 1000,
                                llm_call=self.calls, output=out)
                return out
            except Exception as e:  # noqa: BLE001
                last = f"{type(e).__name__}: {e}"
                self.tracer.log(agent, "error", None, {"purpose": purpose}, "error",
                                (time.perf_counter() - t0) * 1000, llm_call=self.calls, error=last[:500])
        raise LLMError(last)

    async def _chat(self, system: str, user: str) -> str:
        """Rate-limit (429) rejections are waited out and re-sent; they do no LLM work, so they do not
        count toward the per-case budget. Every request that reaches the model does count."""
        deadline = time.monotonic() + float(os.environ.get("LLM_RATE_LIMIT_MAX_WAIT_S", "180"))
        while True:
            try:
                return await self._chat_once(system, user)
            except RateLimitError as e:
                m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([0-9.]+)(ms|s)", str(e))
                wait = 5.0
                if m:
                    secs = float(m.group(3)) / (1000 if m.group(4) == "ms" else 1)
                    wait = int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + secs
                self.tracer.log("llm", "error", None, None, "rate_limited", 0.0, wait_s=round(wait, 1),
                                error=str(e)[:300])
                if time.monotonic() + wait > deadline:
                    raise LLMError(f"rate limit: provider asks to wait {wait:.0f}s ({str(e)[:160]})") from e
                await asyncio.sleep(wait + 0.5)

    async def _chat_once(self, system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        kw = dict(model=self.model, messages=msgs, temperature=0)
        extra = os.environ.get("LLM_EXTRA_BODY")  # e.g. {"reasoning_effort": "low"} for reasoning models
        if extra:
            kw["extra_body"] = json.loads(extra)
        if _JSON_MODE["supported"]:
            try:
                r = await _CLIENT.chat.completions.create(response_format={"type": "json_object"}, **kw)
                return r.choices[0].message.content or ""
            except BadRequestError as e:
                if "response_format" not in str(e) and "json" not in str(e).lower():
                    raise
                _JSON_MODE["supported"] = False  # provider has no JSON mode; fall back to plain prompting
        r = await _CLIENT.chat.completions.create(**kw)
        return r.choices[0].message.content or ""

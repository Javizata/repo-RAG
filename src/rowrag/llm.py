"""LLM backends behind one small interface: ``complete(messages, task=..., ...) -> Completion``.

* ``OllamaLLM``        local models through Ollama's native ``/api/chat``.
* ``OpenAICompatLLM``  anything that speaks ``/chat/completions`` (OpenAI, Groq, OpenRouter, vLLM, LM Studio...).
* ``ExtractiveLLM``    no model at all: answers with the best-matching sentences (demo / CI / baseline).
* ``ScriptedLLM``      canned replies per task, for deterministic tests.

Sampling parameters are always passed explicitly by the caller (never left to server defaults:
Ollama's default temperature is 0.8, which is too hot for factual QA). ``num_ctx`` is sent on every
Ollama call; changing it between calls makes Ollama reload the model, which is very expensive.
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from typing import Callable, Protocol

from .config import Settings
from .http import BackendError, HttpError, explain_ollama, post_json, post_lines
from .models import Passage
from .prompts import NO_ANSWER, parse_answer_prompt
from .text import STOPWORDS, stem, words

__all__ = ["BackendError", "Completion", "ExtractiveLLM", "LLM", "OllamaLLM", "OpenAICompatLLM", "ScriptedLLM",
           "extractive_answer", "make_llm"]


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_s: float = 0.0


class LLM(Protocol):
    name: str

    def complete(self, messages: list[dict], *, task: str = "answer", temperature: float = 0.0,
                 max_tokens: int = 512, json_mode: bool = False, seed: int | None = None,
                 on_token: Callable[[str], None] | None = None) -> Completion: ...


# --------------------------------------------------------------------------- #
class OllamaLLM:
    def __init__(self, host: str, model: str, *, num_ctx: int = 8192, keep_alive: str = "30m",
                 timeout: float = 600.0, think: bool | str | None = None) -> None:
        self.host, self.model = host.rstrip("/"), model
        self.url = self.host + "/api/chat"
        self.num_ctx, self.keep_alive, self.timeout, self.think = num_ctx, keep_alive, timeout, think
        self.name = f"ollama:{model}"

    def _explain(self, exc: HttpError) -> str:
        return explain_ollama(exc, self.host, self.model)

    def complete(self, messages, *, task="answer", temperature=0.0, max_tokens=512, json_mode=False,
                 seed=None, on_token=None) -> Completion:
        options = {"temperature": temperature, "num_predict": max_tokens, "num_ctx": self.num_ctx}
        if seed is not None:
            options["seed"] = seed
        payload = {"model": self.model, "messages": messages, "stream": on_token is not None,
                   "keep_alive": self.keep_alive, "options": options}
        if json_mode:
            payload["format"] = "json"
        if self.think is not None:
            payload["think"] = self.think
        started = time.perf_counter()
        final: dict = {}
        try:
            if on_token is None:
                final = post_json(self.url, payload, timeout=self.timeout, retries=0)
                text = final["message"]["content"]
            else:
                parts: list[str] = []
                for line in post_lines(self.url, payload, timeout=self.timeout):
                    obj = json.loads(line)
                    if "error" in obj:
                        raise BackendError(obj["error"])
                    delta = obj.get("message", {}).get("content", "")
                    if delta:
                        parts.append(delta)
                        on_token(delta)
                    if obj.get("done"):
                        final = obj
                text = "".join(parts)
        except HttpError as exc:
            raise BackendError(self._explain(exc)) from exc
        return Completion(text, final.get("prompt_eval_count", 0), final.get("eval_count", 0),
                          time.perf_counter() - started)


class OpenAICompatLLM:
    def __init__(self, base_url: str, api_key: str, model: str, *, timeout: float = 600.0) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.model, self.timeout = model, timeout
        self.name = f"openai:{model}"

    def _send(self, payload: dict, on_token) -> tuple[str, dict]:
        if on_token is None:
            data = post_json(self.url, payload, headers=self.headers, timeout=self.timeout, retries=1)
            return data["choices"][0]["message"].get("content") or "", data.get("usage") or {}
        parts: list[str] = []
        usage: dict = {}
        for line in post_lines(self.url, payload, headers=self.headers, timeout=self.timeout):
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            usage = obj.get("usage") or usage
            for choice in obj.get("choices", []):
                delta = (choice.get("delta") or {}).get("content")
                if delta:
                    parts.append(delta)
                    on_token(delta)
        return "".join(parts), usage

    def complete(self, messages, *, task="answer", temperature=0.0, max_tokens=512, json_mode=False,
                 seed=None, on_token=None) -> Completion:
        payload = {"model": self.model, "messages": messages, "temperature": temperature,
                   "max_tokens": max_tokens, "stream": on_token is not None}
        if seed is not None:
            payload["seed"] = seed
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        started = time.perf_counter()
        try:
            try:
                text, usage = self._send(payload, on_token)
            except HttpError as exc:
                if json_mode and exc.status in (400, 422):  # server without JSON mode: the prompt still asks for JSON
                    payload.pop("response_format")
                    text, usage = self._send(payload, on_token)
                else:
                    raise
        except HttpError as exc:
            raise BackendError(str(exc)) from exc
        return Completion(text, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                          time.perf_counter() - started)


# --------------------------------------------------------------------------- #
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_NOISE = re.compile(r"^(?:```|Columns:|Table:|[^:]{1,40} values: )")


def _units(text: str) -> list[str]:
    units: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Context: "):  # the sentence that introduces a code block is an answer candidate
            line = line[len("Context: "):]
        if not line or _NOISE.match(line):
            continue
        if len(line) > 300:
            units.extend(s for s in _SENTENCE.split(line) if s)
        else:
            units.append(line)
    return units


def extractive_answer(question: str, passages: list[Passage], max_units: int = 3) -> str:
    """Cited sentences that share the most (stemmed, non-stopword) terms with the question."""
    wanted = {stem(w) for w in words(question) if w not in STOPWORDS and len(w) > 1}
    if not wanted:
        return NO_ANSWER
    scored = []
    for rank, passage in enumerate(passages):
        for pos, unit in enumerate(_units(passage.text)):
            overlap = len(wanted & {stem(w) for w in words(unit)})
            if overlap:
                scored.append((-overlap, rank, pos, passage.n, unit))
    threshold = max(1, math.ceil(0.5 * len(wanted)))
    ranked = sorted(scored)
    if not ranked or -ranked[0][0] < threshold:
        return NO_ANSWER
    floor = max(threshold, math.ceil(0.7 * -ranked[0][0]))  # supporting lines must be nearly as relevant as the best
    best = [s for s in ranked[:max_units] if -s[0] >= floor]
    best.sort(key=lambda s: (s[1], s[2]))
    return "\n".join(f"{unit} [{n}]" for _, _, _, n, unit in best)


class ExtractiveLLM:
    """Model-free backend. Only the final answer is produced; every other task declines, which makes
    the pipeline fall back to plain hybrid retrieval (all LLM stages are fail-open)."""

    name = "extractive"

    def complete(self, messages, *, task="answer", temperature=0.0, max_tokens=512, json_mode=False,
                 seed=None, on_token=None) -> Completion:
        if task != "answer":
            return Completion("")
        question, passages = parse_answer_prompt(messages[-1]["content"])
        text = extractive_answer(question, passages)
        if on_token:
            on_token(text)
        return Completion(text)


class ScriptedLLM:
    """Canned replies per task. A value may be a string, an Exception (raised), a callable taking the
    messages, or a list consumed in order (the last item repeats). Unscripted tasks raise."""

    name = "scripted"

    def __init__(self, script: dict[str, object]) -> None:
        self.script = dict(script)
        self.calls: list[dict] = []

    def complete(self, messages, *, task="answer", temperature=0.0, max_tokens=512, json_mode=False,
                 seed=None, on_token=None) -> Completion:
        self.calls.append({"task": task, "messages": messages, "temperature": temperature,
                           "max_tokens": max_tokens, "json_mode": json_mode, "seed": seed})
        if task not in self.script:
            raise BackendError(f"ScriptedLLM has no reply for task {task!r}")
        value = self.script[task]
        if isinstance(value, list):
            value = value.pop(0) if len(value) > 1 else value[0]
        if isinstance(value, Exception):
            raise value
        if callable(value):
            value = value(messages)
        if on_token:
            on_token(value)
        return Completion(value)

    def tasks(self) -> list[str]:
        return [c["task"] for c in self.calls]


def _parse_think(value: str) -> bool | str | None:
    low = value.strip().lower()
    if not low:
        return None
    if low in ("false", "off", "no", "0"):
        return False
    if low in ("true", "on", "yes", "1"):
        return True
    return low  # a named level such as "low" | "medium" | "high"


def make_llm(s: Settings) -> LLM:
    if s.llm_backend == "ollama":
        return OllamaLLM(s.ollama_host, s.llm_model, num_ctx=s.num_ctx, keep_alive=s.keep_alive,
                         timeout=s.timeout_s, think=_parse_think(s.think))
    if s.llm_backend == "openai":
        if not s.openai_base_url:
            raise ValueError("LLM_BACKEND=openai requires OPENAI_BASE_URL")
        return OpenAICompatLLM(s.openai_base_url, s.openai_api_key, s.llm_model, timeout=s.timeout_s)
    if s.llm_backend == "extractive":
        return ExtractiveLLM()
    raise ValueError(f"unknown LLM backend: {s.llm_backend!r} (ollama | openai | extractive)")

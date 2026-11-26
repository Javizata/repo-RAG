"""Embedding backends.

* ``OllamaEmbedder`` / ``OpenAIEmbedder`` call a real model over HTTP.
* ``HashingEmbedder`` is a deterministic, model-free baseline (signed feature hashing of the BM25
  tokens). It makes the whole pipeline runnable offline (tests, CI, first contact) and doubles as
  an ablation baseline: it captures lexical overlap only, never semantics.

Asymmetric models such as nomic-embed-text need task prefixes ("search_document: " /
"search_query: "); they are configurable because other models use none.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Protocol

from .config import Settings
from .http import BackendError, HttpError, explain_ollama, post_json
from .text import tokenize


def normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class Embedder(Protocol):
    name: str

    def fingerprint(self) -> str: ...
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def fingerprint(self) -> str:
        return f"hashing:{self.dim}"

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token, count in Counter(tokenize(text)).items():
            h = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[h % self.dim] += sign * (1.0 + math.log(count))
        return normalize(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class OllamaEmbedder:
    name = "ollama"

    def __init__(self, host: str, model: str, doc_prefix: str = "", query_prefix: str = "",
                 batch: int = 16, timeout: float = 300.0, num_ctx: int = 8192) -> None:
        self.host = host.rstrip("/")
        self.url = self.host + "/api/embed"
        self.model, self.doc_prefix, self.query_prefix = model, doc_prefix, query_prefix
        self.batch, self.timeout, self.num_ctx = batch, timeout, num_ctx

    def fingerprint(self) -> str:
        return f"ollama:{self.model}:{self.doc_prefix}:{self.query_prefix}"

    def _embed(self, texts: list[str]) -> list[list[float]]:
        # one num_ctx for every call: changing it makes Ollama reload the model
        payload = {"model": self.model, "input": texts, "truncate": True, "options": {"num_ctx": self.num_ctx}}
        try:
            data = post_json(self.url, payload, timeout=self.timeout)
        except HttpError as exc:
            raise BackendError(explain_ollama(exc, self.host, self.model)) from exc
        return [normalize(v) for v in data["embeddings"]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch):
            out.extend(self._embed([self.doc_prefix + t for t in texts[start:start + self.batch]]))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, doc_prefix: str = "",
                 query_prefix: str = "", batch: int = 64, timeout: float = 300.0) -> None:
        self.url = base_url.rstrip("/") + "/embeddings"
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.model, self.doc_prefix, self.query_prefix = model, doc_prefix, query_prefix
        self.batch, self.timeout = batch, timeout

    def fingerprint(self) -> str:
        return f"openai:{self.model}:{self.doc_prefix}:{self.query_prefix}"

    def _embed(self, texts: list[str]) -> list[list[float]]:
        try:
            data = post_json(self.url, {"model": self.model, "input": texts}, headers=self.headers,
                             timeout=self.timeout)
        except HttpError as exc:
            raise BackendError(str(exc)) from exc
        ordered = sorted(data["data"], key=lambda d: d.get("index", 0))
        return [normalize(d["embedding"]) for d in ordered]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch):
            out.extend(self._embed([self.doc_prefix + t for t in texts[start:start + self.batch]]))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]


def make_embedder(s: Settings) -> Embedder:
    if s.embed_backend == "hashing":
        return HashingEmbedder(s.hashing_dim)
    if s.embed_backend == "ollama":
        return OllamaEmbedder(s.ollama_host, s.embed_model, s.embed_doc_prefix, s.embed_query_prefix,
                              s.embed_batch, s.timeout_s)
    if s.embed_backend == "openai":
        if not s.openai_base_url:
            raise ValueError("EMBED_BACKEND=openai requires OPENAI_BASE_URL")
        return OpenAIEmbedder(s.openai_base_url, s.openai_api_key, s.embed_model, "", "", timeout=s.timeout_s)
    raise ValueError(f"unknown embed backend: {s.embed_backend!r} (ollama | openai | hashing)")

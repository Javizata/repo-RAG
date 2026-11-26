"""Runtime configuration. Every field can be overridden by an environment variable
(``ROWRAG_<FIELD>``, or a conventional alias such as ``OLLAMA_HOST``) or by a ``.env`` file.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

_ALIASES = {
    "llm_backend": "LLM_BACKEND",
    "llm_model": "LLM_MODEL",
    "embed_backend": "EMBED_BACKEND",
    "embed_model": "EMBED_MODEL",
    "ollama_host": "OLLAMA_HOST",
    "openai_base_url": "OPENAI_BASE_URL",
    "openai_api_key": "OPENAI_API_KEY",
    "github_token": "GITHUB_TOKEN",
}


@dataclass
class Settings:
    # --- backends -----------------------------------------------------------
    llm_backend: str = "ollama"          # ollama | openai | extractive
    llm_model: str = "qwen2.5:7b"
    embed_backend: str = "ollama"        # ollama | openai | hashing
    embed_model: str = "nomic-embed-text"
    ollama_host: str = "http://localhost:11434"
    openai_base_url: str = ""
    openai_api_key: str = ""
    github_token: str = ""

    # --- generation (the final-answer temperature is explicit on purpose) ----
    temperature: float = 0.1
    seed: int = 7
    max_tokens: int = 700
    num_ctx: int = 8192                  # sent on EVERY Ollama call to avoid model reloads
    keep_alive: str = "30m"
    think: str = ""                      # reasoning models: "false" turns the thinking trace off ("" = model default)
    timeout_s: float = 600.0

    # --- retrieval ------------------------------------------------------------
    mode: str = "full"                   # bm25 | dense | rrf | union | rerank | full
    corpus_lang: str = "en"
    translate: bool = True
    multi_query: bool = True
    multi_query_n: int = 3
    rerank: bool = True
    table_qa: bool = True
    k1: float = 1.2                      # Lucene / Elasticsearch defaults (k1=1.2, b=0.75)
    b: float = 0.75
    rrf_k: int = 60
    pool_bm25: int = 20
    pool_dense: int = 10
    pool_orig_bm25: int = 12
    pool_orig_dense: int = 6
    pool_exp_bm25: int = 8
    pool_exp_dense: int = 6
    pool_max: int = 40
    rerank_snippet_chars: int = 400
    top_k_context: int = 10
    context_max_chars: int = 14000
    table_window: int = 8

    # --- embeddings -----------------------------------------------------------
    embed_doc_prefix: str = "search_document: "
    embed_query_prefix: str = "search_query: "
    embed_batch: int = 16
    embed_max_chars: int = 7000
    hashing_dim: int = 384

    @classmethod
    def from_env(cls, env: dict | None = None, dotenv: str | None = ".env") -> "Settings":
        merged: dict[str, str] = {}
        if dotenv and Path(dotenv).is_file():
            merged.update(load_dotenv(dotenv))
        merged.update(os.environ if env is None else env)
        defaults = cls()
        kwargs: dict = {}
        for f in fields(cls):
            for key in (f"ROWRAG_{f.name.upper()}", _ALIASES.get(f.name)):
                if key and merged.get(key, "") != "":
                    kwargs[f.name] = _coerce(merged[key], getattr(defaults, f.name))
                    break
        return cls(**kwargs)


def _coerce(raw: str, default):
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


def load_dotenv(path: str) -> dict[str, str]:
    """Minimal KEY=VALUE parser (comments, blank lines and quotes supported)."""
    out: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key.strip()] = value
    return out

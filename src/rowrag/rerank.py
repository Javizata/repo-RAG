"""Second-stage ranking: a listwise LLM reranker (fail-open, token-budgeted) plus an identifier boost.

Why a reranker at all: BM25 and cosine similarity score a passage *independently* of the others and
of the exact wording of the question. A cross-reading model can tell the passage that contains the
answer from the one that merely discusses the topic. The price is one LLM call over the candidate
pool, so the pool is shown as short snippets and the whole stage is optional and fail-open: any error
or malformed reply keeps the retrieval order.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import LLM
from .models import Hit
from .prompts import extract_json, rerank_messages
from .text import STOPWORDS, fold

_BACKTICK = re.compile(r"`([^`\n]{2,60})`")
_SNAKE = re.compile(r"\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+\b")
_DOTTED = re.compile(r"\b[\w-]+(?:\.[\w-]+)+\b")
_FLAG = re.compile(r"(?<![\w-])--[a-z][\w-]*")
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{1,}\b")
_CAMEL = re.compile(r"\b(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b")


def question_entities(question: str) -> list[str]:
    """Identifier-like strings that a correct passage should contain verbatim (folded, deduplicated).

    Only identifiers and acronyms count (num_ctx, OLLAMA_HOST, v0.5.0, --verbose, GPU, macOS). Plain
    capitalised words are *not* entities: boosting every Capitalised Word promotes passages that merely
    repeat a common name.
    """
    found: list[str] = []
    for rx in (_BACKTICK, _SNAKE, _DOTTED, _FLAG, _ACRONYM, _CAMEL):
        for m in rx.finditer(question):
            token = m.group(1) if rx is _BACKTICK else m.group(0)
            parts = re.split(r"[.\-_]", token.strip("."))
            if rx is _DOTTED and all(len(p) <= 1 for p in parts):  # "e.g", "i.e"
                continue
            folded = fold(token).strip(". ")
            if len(folded) >= 2 and folded not in STOPWORDS:
                found.append(folded)
    return list(dict.fromkeys(found))


def boost_entities(hits: list[Hit], entities: list[str], max_group: int) -> tuple[list[Hit], int]:
    """Lift the hits that contain the most *discriminative* identifiers above the rest.

    An identifier present in more than half of the candidates (e.g. the product name) carries no
    signal and is ignored. The relative order produced by the reranker is preserved inside both groups.
    """
    if not entities or len(hits) < 3:
        return hits, 0
    folded = [fold(f"{h.chunk.path}\n{h.chunk.text}") for h in hits]
    useful = [e for e in entities if 0 < sum(e in f for f in folded) <= len(hits) / 2]
    if not useful:
        return hits, 0
    scores = [sum(e in f for e in useful) for f in folded]
    best = max(scores)
    group = [i for i, s in enumerate(scores) if s == best]
    if best == 0 or len(group) > max_group:
        return hits, 0
    lifted = set(group)
    order = group + [i for i in range(len(hits)) if i not in lifted]
    moved = sum(1 for pos, i in enumerate(group) if pos != i)
    return [hits[i] for i in order], moved


def fit_budget(n_items: int, snippet_chars: int, *, num_ctx: int, reserve_tokens: int,
               question_chars: int = 300, overhead_tokens: int = 350, min_snippet: int = 150) -> tuple[int, int]:
    """Return (items, snippet_chars) such that the rerank prompt fits the context window.

    The reranker prompt is ``n * (snippet + framing)`` characters. Silent truncation by the server
    would drop the *last* candidates without telling anyone, so we shrink snippets first (down to a
    floor) and only then drop the tail of the pool.
    """
    budget_chars = max(0, (num_ctx - reserve_tokens - overhead_tokens) * 3 - question_chars)
    per_item = lambda s: s + 14  # noqa: E731  ("[12] " + newline + safety)
    while n_items > 0 and n_items * per_item(snippet_chars) > budget_chars and snippet_chars > min_snippet:
        snippet_chars = max(min_snippet, int(snippet_chars * 0.8))
    if n_items * per_item(snippet_chars) > budget_chars:
        n_items = max(0, budget_chars // per_item(snippet_chars))
    return n_items, snippet_chars


@dataclass
class RerankResult:
    hits: list[Hit]
    ok: bool
    note: str = ""
    ranked: int = 0
    candidates: int = 0
    snippet_chars: int = 0
    boosted: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    entities: list[str] = field(default_factory=list)


def _snippet(hit: Hit, chars: int) -> str:
    """Breadcrumb plus the start of the text, capped as a whole so the token budget is exact."""
    return f"{hit.chunk.path} :: {' '.join(hit.chunk.text.split())}"[:chars]


def rerank(llm: LLM, question: str, hits: list[Hit], *, keep: int, snippet_chars: int, num_ctx: int,
           max_group: int, reserve_tokens: int = 160, entity_text: str | None = None) -> RerankResult:
    """Reorder ``hits``; never raises, never drops a candidate.

    ``entity_text`` is where identifiers are looked for (the original and the translated question).
    """
    entities = question_entities(entity_text if entity_text is not None else question)
    n, chars = fit_budget(len(hits), snippet_chars, num_ctx=num_ctx, reserve_tokens=reserve_tokens,
                          question_chars=len(question))
    base = RerankResult(hits=hits, ok=False, candidates=len(hits), snippet_chars=chars, entities=entities)
    if len(hits) < 2 or n < 2:
        base.note = "too few candidates"
        return base
    window = hits[:n]
    items = [(i + 1, _snippet(h, chars)) for i, h in enumerate(window)]
    try:
        reply = llm.complete(rerank_messages(question, items, keep), task="rerank", temperature=0.0,
                             max_tokens=reserve_tokens, json_mode=True)
    except Exception as exc:  # fail-open by design: ranking is an optimisation, not a requirement
        base.note = f"llm error: {exc}"
        reordered, moved = boost_entities(hits, entities, max_group)
        base.hits, base.boosted = reordered, moved
        return base
    base.prompt_tokens, base.completion_tokens = reply.prompt_tokens, reply.completion_tokens
    parsed = extract_json(reply.text)
    raw = parsed.get("ranking") if parsed else None
    chosen: list[int] = []
    if isinstance(raw, list):
        for value in raw:
            try:
                idx = int(value)
            except (TypeError, ValueError):
                continue
            if 1 <= idx <= n and idx - 1 not in chosen:
                chosen.append(idx - 1)
    if not chosen:
        base.note = "unparseable reply" if raw is None else "empty ranking"
        reordered, moved = boost_entities(hits, entities, max_group)
        base.hits, base.boosted = reordered, moved
        return base
    picked = set(chosen)
    ordered = [hits[i] for i in chosen] + [h for i, h in enumerate(hits) if i not in picked]
    ordered, moved = boost_entities(ordered, entities, max_group)
    return RerankResult(hits=ordered, ok=True, ranked=len(chosen), candidates=len(hits), snippet_chars=chars,
                        boosted=moved, prompt_tokens=reply.prompt_tokens,
                        completion_tokens=reply.completion_tokens, entities=entities)

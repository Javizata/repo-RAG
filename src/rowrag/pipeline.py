"""The RAG pipeline: retrieve (language routing -> candidate pool -> rerank -> table lookup), then generate.

Every LLM-assisted stage before generation (condense, translate, expand, rerank, table plan) is
*fail-open*: if the model is down, slow or replies with garbage, the stage is recorded as
``failed``/``fallback`` in the trace and the pipeline continues with plain hybrid retrieval. Only the
final generation is allowed to raise.

Modes (used for ablations, see ``rowrag eval``):
    bm25    lexical only                      dense   embeddings only
    rrf     reciprocal-rank fusion of both    union   candidate pool (translate + expansions), no rerank
    rerank  union + LLM rerank + id boost     full    rerank + table lookup (default)
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .config import Settings
from .embeddings import Embedder
from .fusion import interleave, rrf
from .index import Index
from .llm import LLM
from .models import Hit, Passage
from .prompts import (NO_ANSWER, abstention, answer_messages, condense_messages, expand_messages,
                      extract_json, is_abstention, strip_sentinel, translate_messages)
from .rerank import rerank
from .tableqa import TableOutcome, TableStore, answer_from_tables
from .text import detect_language

MODES = ("bm25", "dense", "rrf", "union", "rerank", "full")
LLM_MODES = ("union", "rerank", "full")

_CITATION = re.compile(r"\[(\d{1,3})\]")
_CODE_FENCE = re.compile(r"```.*?```", re.S)


@dataclass
class Stage:
    name: str
    ms: float
    status: str = "ok"                 # ok | skipped | fallback | failed
    info: dict = field(default_factory=dict)


@dataclass
class Retrieval:
    question: str                      # the standalone question that was actually used
    lang: str | None
    search_query: str                  # the query in the corpus language
    mode: str
    hits: list[Hit]
    table: TableOutcome | None
    stages: list[Stage]
    expansions: list[str] = field(default_factory=list)


@dataclass
class Source:
    n: int
    title: str
    url: str
    cited: bool


@dataclass
class Answer:
    question: str
    text: str
    abstained: bool
    lang: str | None
    mode: str
    sources: list[Source]
    passages: list[Passage]
    retrieval: Retrieval
    stages: list[Stage]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)


class _SentinelGuard:
    """Streaming filter: never show the user the internal abstention sentinel."""

    def __init__(self, emit) -> None:
        self.emit, self.buf, self.released = emit, "", False

    def __call__(self, delta: str) -> None:
        if self.released:
            self.emit(delta)
            return
        self.buf += delta
        if NO_ANSWER.startswith(self.buf.lstrip()):
            return  # could still turn out to be the sentinel
        self.released = True
        self.emit(self.buf)


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


class Pipeline:
    def __init__(self, index: Index, llm: LLM, embedder: Embedder, settings: Settings | None = None, *,
                 store: TableStore | None = None) -> None:
        self.index, self.llm, self.embedder = index, llm, embedder
        self.s = settings or Settings()
        self._store = store
        self.warnings: list[str] = []
        built = index.manifest.get("embedder")
        if built and built != embedder.fingerprint():
            self.warnings.append(f"the index was built with embedder {built!r} but queries use "
                                 f"{embedder.fingerprint()!r}; dense results will be unreliable")

    @property
    def tables(self) -> TableStore:
        if self._store is None:
            self._store = TableStore.from_index(self.index)
        return self._store

    # ------------------------------------------------------------------ stages
    def _condense(self, q: str, history: list[tuple[str, str]], stages: list[Stage]) -> str:
        t0 = time.perf_counter()
        try:
            reply = self.llm.complete(condense_messages(history, q), task="condense", temperature=0.0, max_tokens=120)
        except Exception as exc:
            stages.append(Stage("condense", _ms(t0), "failed", {"error": str(exc)}))
            return q
        lines = reply.text.strip().splitlines()
        out = lines[0].strip().strip("\"'") if lines else ""
        if not out or len(out) > 4 * len(q) + 200:
            stages.append(Stage("condense", _ms(t0), "fallback", {"reason": "empty or implausible rewrite"}))
            return q
        stages.append(Stage("condense", _ms(t0), "ok", {"query": out}))
        return out

    def _translate(self, q: str, lang: str | None, stages: list[Stage]) -> tuple[str, bool]:
        s = self.s
        if not (s.translate and lang and lang != s.corpus_lang):
            return q, False
        t0 = time.perf_counter()
        try:
            reply = self.llm.complete(translate_messages(q, s.corpus_lang), task="translate",
                                      temperature=0.0, max_tokens=200)
        except Exception as exc:
            stages.append(Stage("translate", _ms(t0), "failed", {"error": str(exc)}))
            return q, False
        lines = reply.text.strip().splitlines()
        out = lines[0].strip().strip("\"'") if lines else ""
        if not out or out == q or len(out) > 3 * len(q) + 40:  # a model that "answers" instead of translating
            stages.append(Stage("translate", _ms(t0), "fallback", {"reason": "empty or implausible translation"}))
            return q, False
        stages.append(Stage("translate", _ms(t0), "ok", {"from": lang, "to": s.corpus_lang, "query": out}))
        return out, True

    def _expand(self, search_q: str, original: str, stages: list[Stage]) -> list[str]:
        s = self.s
        if not (s.multi_query and s.multi_query_n > 0):
            return []
        t0 = time.perf_counter()
        try:
            reply = self.llm.complete(expand_messages(search_q, s.multi_query_n, s.corpus_lang), task="expand",
                                      temperature=0.0, max_tokens=220, json_mode=True)
        except Exception as exc:
            stages.append(Stage("expand", _ms(t0), "failed", {"error": str(exc)}))
            return []
        parsed = extract_json(reply.text)
        raw = parsed.get("queries") if parsed else None
        queries: list[str] = []
        known = {search_q.strip().lower(), original.strip().lower()}
        for item in raw if isinstance(raw, list) else []:
            if isinstance(item, str) and item.strip() and item.strip().lower() not in known:
                known.add(item.strip().lower())
                queries.append(item.strip())
        queries = queries[:s.multi_query_n]
        stages.append(Stage("expand", _ms(t0), "ok" if queries else "fallback", {"queries": queries}))
        return queries

    def _dense(self, text: str, n: int, failures: list[str]) -> list[Hit]:
        try:
            return self.index.search_dense(self.embedder.embed_query(text), n)
        except Exception as exc:  # e.g. embedding server down: degrade to lexical-only, but say so
            failures.append(str(exc))
            return []

    def _pool(self, plan: list[tuple[str, str, int, int]], stages: list[Stage]) -> list[Hit]:
        s = self.s
        t0 = time.perf_counter()
        failures: list[str] = []
        named: list[tuple[str, list[Hit]]] = []
        for name, text, n_bm25, n_dense in plan:
            named.append((f"bm25:{name}", self.index.search_bm25(text, n_bm25)))
            named.append((f"dense:{name}", self._dense(text, n_dense, failures)))
        chunks, member = {}, {}
        for list_name, hits in named:
            for h in hits:
                chunks.setdefault(h.chunk.id, h.chunk)
                member.setdefault(h.chunk.id, []).append(list_name)
        id_lists = [[h.chunk.id for h in hits] for _, hits in named]
        fused = rrf(id_lists, k=s.rrf_k)
        order = interleave(*id_lists)
        pool = [Hit(chunks[i], fused[i], "+".join(member[i])) for i in order[:s.pool_max]]
        info = {"lists": {name: len(hits) for name, hits in named}, "distinct": len(order), "kept": len(pool)}
        if failures:
            info["dense_failures"] = failures[:1]
        stages.append(Stage("pool", _ms(t0), "ok" if not failures else "fallback", info))
        return pool

    # --------------------------------------------------------------- retrieval
    def retrieve(self, question: str, *, mode: str | None = None,
                 history: list[tuple[str, str]] | None = None) -> Retrieval:
        s = self.s
        mode = mode or s.mode
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; choose one of {', '.join(MODES)}")
        q = question.strip()
        if not q:
            raise ValueError("empty question")
        stages: list[Stage] = []
        if history and mode in LLM_MODES:
            q = self._condense(q, history, stages)
        lang = detect_language(q)
        search_q, translated, expansions = q, False, []

        if mode == "bm25":
            t0 = time.perf_counter()
            hits = self.index.search_bm25(q, s.pool_max)
            stages.append(Stage("bm25", _ms(t0), "ok", {"hits": len(hits)}))
        elif mode == "dense":
            t0 = time.perf_counter()
            hits = self.index.search_dense(self.embedder.embed_query(q), s.pool_max)
            stages.append(Stage("dense", _ms(t0), "ok", {"hits": len(hits)}))
        elif mode == "rrf":
            t0 = time.perf_counter()
            bm, dn = self.index.search_bm25(q, s.pool_bm25), self.index.search_dense(self.embedder.embed_query(q), s.pool_dense)
            fused = rrf([[h.chunk.id for h in bm], [h.chunk.id for h in dn]], k=s.rrf_k)
            chunks = {h.chunk.id: h.chunk for h in bm + dn}
            hits = [Hit(chunks[i], sc, "rrf") for i, sc in sorted(fused.items(), key=lambda kv: -kv[1])]
            stages.append(Stage("rrf", _ms(t0), "ok", {"hits": len(hits)}))
        else:
            search_q, translated = self._translate(q, lang, stages)
            expansions = self._expand(search_q, q, stages)
            plan = [("main", search_q, s.pool_bm25, s.pool_dense)]
            if translated:
                plan.append(("orig", q, s.pool_orig_bm25, s.pool_orig_dense))
            plan += [(f"exp{i}", e, s.pool_exp_bm25, s.pool_exp_dense) for i, e in enumerate(expansions, 1)]
            hits = self._pool(plan, stages)

        table: TableOutcome | None = None
        if mode in ("rerank", "full") and s.rerank and hits:
            t0 = time.perf_counter()
            res = rerank(self.llm, search_q, hits, keep=s.top_k_context, snippet_chars=s.rerank_snippet_chars,
                         num_ctx=s.num_ctx, max_group=s.top_k_context, entity_text=f"{q} {search_q}")
            hits = res.hits
            stages.append(Stage("rerank", _ms(t0), "ok" if res.ok else "fallback", {
                "note": res.note, "ranked": res.ranked, "candidates": res.candidates,
                "snippet_chars": res.snippet_chars, "identifier_boost": res.boosted, "entities": res.entities,
                "prompt_tokens": res.prompt_tokens}))
        if mode == "full" and s.table_qa and hits:
            t0 = time.perf_counter()
            table = answer_from_tables(self.llm, self.tables, search_q, hits, window=s.table_window)
            stages.append(Stage("table", _ms(t0), "ok" if table.used else "skipped", {
                "used": table.used, "note": table.note, "candidates": table.candidates, "plan": table.plan}))
        return Retrieval(q, lang, search_q, mode, hits, table, stages, expansions)

    # --------------------------------------------------------------- generation
    def _passages(self, r: Retrieval) -> tuple[list[Passage], int]:
        s = self.s
        budget = min(s.context_max_chars, max(2000, (s.num_ctx - s.max_tokens - 450) * 3))
        passages: list[Passage] = []
        used = skipped = 0
        if r.table and r.table.used:
            passages.append(Passage(1, r.table.title, r.table.url, r.table.text, "table"))
            used += len(r.table.text)
        for h in r.hits[:s.top_k_context]:
            if passages and used + len(h.chunk.text) > budget:
                skipped += 1
                continue
            passages.append(Passage(len(passages) + 1, h.chunk.path, h.chunk.url, h.chunk.text))
            used += len(h.chunk.text)
        return passages, skipped

    def ask(self, question: str, *, mode: str | None = None, history: list[tuple[str, str]] | None = None,
            on_token=None) -> Answer:
        started = time.perf_counter()
        s = self.s
        r = self.retrieve(question, mode=mode, history=history)
        passages, skipped = self._passages(r)
        stages = list(r.stages)
        warnings = list(self.warnings)
        if skipped:
            warnings.append(f"{skipped} passage(s) dropped to fit the context budget")
        reply_tokens = (0, 0)
        if not passages:
            stages.append(Stage("generate", 0.0, "skipped", {"reason": "no passages retrieved"}))
            text, abstained, cited = abstention(r.lang), True, []
        else:
            guard = _SentinelGuard(on_token) if on_token else None
            t0 = time.perf_counter()
            reply = self.llm.complete(answer_messages(r.question, passages, r.lang), task="answer",
                                      temperature=s.temperature, max_tokens=s.max_tokens, seed=s.seed,
                                      on_token=guard)
            reply_tokens = (reply.prompt_tokens, reply.completion_tokens)
            raw = reply.text.strip()
            abstained = not raw or is_abstention(raw)
            cited = []
            if abstained:
                text = abstention(r.lang)
            else:
                text = strip_sentinel(raw)
                valid = {p.n for p in passages}
                numbers = [int(n) for n in _CITATION.findall(_CODE_FENCE.sub("", text))]
                cited = sorted({n for n in numbers if n in valid})
                bad = sorted({n for n in numbers if n not in valid})
                if bad:
                    warnings.append(f"the answer cites passage(s) {bad} that were not provided")
            stages.append(Stage("generate", _ms(t0), "ok", {
                "abstained": abstained, "cited": cited, "prompt_tokens": reply.prompt_tokens,
                "completion_tokens": reply.completion_tokens, "temperature": s.temperature, "seed": s.seed,
                "passages": len(passages)}))
        if abstained:
            sources: list[Source] = []
        elif cited:
            sources = [Source(p.n, p.title, p.url, True) for p in passages if p.n in cited]
        else:
            sources = [Source(p.n, p.title, p.url, False) for p in passages[:3]]
        return Answer(r.question, text, abstained, r.lang, r.mode, sources, passages, r, stages,
                      reply_tokens[0], reply_tokens[1], _ms(started), warnings)

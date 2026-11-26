"""Evaluation harness: golden questions -> retrieval and answer metrics, per pipeline mode.

Golden file (JSONL, one object per line)::

    {"id": "q01", "question": "...", "question_en": "...", "lang": "en", "type": "lookup",
     "answerable": true, "expect_source": ["docs/faq.mdx"], "expect_text": ["num_ctx"],
     "expect_answer": ["2048"]}

* ``expect_source``  doc_id substrings; a retrieved chunk is *relevant* if its doc matches ...
* ``expect_text``    ... and (when given) its text contains at least one of these strings.
* ``expect_answer``  strings that must all appear in the answer; ``a|b`` means "a or b".
* ``answerable``     false = the corpus has no answer, so the right behaviour is to abstain.
* ``question_en``    English wording for the LLM-free baselines (bm25/dense/rrf cannot translate).

The metrics are simple on purpose: they are meant to be read, not just reported.
"""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from .models import Chunk
from .pipeline import LLM_MODES, MODES, Pipeline
from .text import detect_language, fold

LLM_FREE = tuple(m for m in MODES if m not in LLM_MODES)


def load_golden(path: str | Path) -> list[dict]:
    items: list[dict] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            item = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from None
        for key in ("id", "question"):
            if not item.get(key):
                raise ValueError(f"{path}:{lineno}: missing '{key}'")
        item.setdefault("answerable", True)
        if item["answerable"] and not item.get("expect_source"):
            raise ValueError(f"{path}:{lineno}: answerable items need 'expect_source'")
        items.append(item)
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate ids")
    return items


def is_relevant(chunk: Chunk, item: dict) -> bool:
    if not any(src in chunk.doc_id for src in item.get("expect_source", [])):
        return False
    needles = item.get("expect_text") or []
    if not needles:
        return True
    haystack = fold(f"{chunk.path}\n{chunk.text}")
    return any(fold(n) in haystack for n in needles)


def first_relevant_rank(chunks: list[Chunk], item: dict) -> int | None:
    for rank, chunk in enumerate(chunks, 1):
        if is_relevant(chunk, item):
            return rank
    return None


def answer_is_correct(answer: str, item: dict) -> bool:
    text = fold(answer)
    return all(any(fold(alt.strip()) in text for alt in need.split("|")) for need in item.get("expect_answer", []))


@dataclass
class ItemResult:
    id: str
    mode: str
    type: str
    lang: str
    answerable: bool
    rank: int | None = None
    abstained: bool | None = None
    correct: bool | None = None
    lang_ok: bool | None = None
    cited: bool | None = None
    total_ms: float = 0.0
    stages: dict = field(default_factory=dict)
    answer: str = ""
    error: str = ""


def _evaluate_item(pipeline: Pipeline, item: dict, mode: str, answers: bool, depth: int) -> ItemResult:
    lang = item.get("lang") or detect_language(item["question"]) or "en"
    res = ItemResult(item["id"], mode, item.get("type", "other"), lang, item["answerable"])
    question = (item.get("question_en") or item["question"]) if mode in LLM_FREE else item["question"]
    started = time.perf_counter()
    try:
        if answers:
            ans = pipeline.ask(question, mode=mode)
            retrieval, stages = ans.retrieval, ans.stages
            res.answer, res.abstained = ans.text, ans.abstained
            if item["answerable"]:
                res.correct = (not ans.abstained) and answer_is_correct(ans.text, item)
                res.cited = (not ans.abstained) and any(s.cited for s in ans.sources)
            else:
                res.correct = ans.abstained
            guess = detect_language(ans.text) if not ans.abstained else None
            res.lang_ok = None if guess is None else guess == lang
        else:
            retrieval = pipeline.retrieve(question, mode=mode)
            stages = retrieval.stages
    except Exception as exc:  # one failing item must not abort a long run; it is counted and shown
        res.error = f"{type(exc).__name__}: {exc}"
        return res
    res.total_ms = round((time.perf_counter() - started) * 1000, 1)
    res.stages = {s.name: s.ms for s in stages}
    if item["answerable"]:
        res.rank = first_relevant_rank([h.chunk for h in retrieval.hits[:depth]], item)
    return res


def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def summarize(results: list[ItemResult], k_values: tuple[int, ...]) -> dict:
    ok = [r for r in results if not r.error]
    ranked = [r for r in ok if r.answerable]
    out: dict = {"items": len(results), "errors": len(results) - len(ok)}
    if ranked:
        for k in k_values:
            out[f"hit@{k}"] = _rate([r.rank is not None and r.rank <= k for r in ranked])
        out["mrr"] = round(statistics.mean(1 / r.rank if r.rank else 0.0 for r in ranked), 3)
    answered = [r for r in ok if r.correct is not None]
    if answered:
        out["accuracy"] = _rate([bool(r.correct) for r in answered if r.answerable])
        out["abstain_ok"] = _rate([bool(r.correct) for r in answered if not r.answerable])
        out["false_abstain"] = _rate([bool(r.abstained) for r in answered if r.answerable])
        out["cited"] = _rate([bool(r.cited) for r in answered if r.answerable and not r.abstained])
        out["lang_ok"] = _rate([r.lang_ok for r in answered if r.lang_ok is not None])
    if ok:
        times = sorted(r.total_ms for r in ok)
        out["latency_ms"] = {"mean": round(statistics.mean(times)), "p50": round(statistics.median(times)),
                             "p95": round(times[min(len(times) - 1, int(len(times) * 0.95))])}
        names = sorted({n for r in ok for n in r.stages})
        out["stage_ms"] = {n: round(statistics.mean(r.stages[n] for r in ok if n in r.stages)) for n in names}
    by_type: dict[str, dict] = {}
    for kind in sorted({r.type for r in ranked}):
        sub = [r for r in ranked if r.type == kind]
        by_type[kind] = {"n": len(sub), "hit@5": _rate([r.rank is not None and r.rank <= 5 for r in sub])}
    if by_type:
        out["by_type"] = by_type
    return out


def run_eval(pipeline: Pipeline, items: list[dict], *, modes: list[str], answers: bool = False,
             k_values: tuple[int, ...] = (1, 3, 5, 10), progress=None) -> dict:
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ValueError(f"unknown mode(s): {', '.join(unknown)}")
    depth = max(k_values)
    report: dict = {"meta": {"items": len(items), "answers": answers, "k": list(k_values),
                             "llm": pipeline.llm.name, "embedder": pipeline.embedder.fingerprint(),
                             "index": pipeline.index.manifest.get("scheme"),
                             "settings": {"temperature": pipeline.s.temperature, "seed": pipeline.s.seed,
                                          "top_k_context": pipeline.s.top_k_context}},
                    "modes": {}, "items": []}
    for mode in modes:
        results = []
        for i, item in enumerate(items, 1):
            results.append(_evaluate_item(pipeline, item, mode, answers, depth))
            if progress:
                progress(mode, i, len(items))
        report["modes"][mode] = summarize(results, k_values)
        report["items"].extend(r.__dict__ for r in results)
    return report


def _fmt(value) -> str:
    return "-" if value is None else (f"{value:.2f}" if isinstance(value, float) else str(value))


def format_report(report: dict) -> str:
    meta, modes = report["meta"], report["modes"]
    ks = meta["k"]
    lines = [f"Eval: {meta['items']} questions | llm={meta['llm']} | embedder={meta['embedder']} | "
             f"index={meta['index']}", ""]
    cols = [f"hit@{k}" for k in ks] + ["mrr"]
    if meta["answers"]:
        cols += ["accuracy", "abstain_ok", "false_abstain", "cited", "lang_ok"]
    header = ["mode"] + cols + ["p50 ms", "errors"]
    rows = [[m] + [_fmt(s.get(c)) for c in cols] + [_fmt(s.get("latency_ms", {}).get("p50")), str(s["errors"])]
            for m, s in modes.items()]
    widths = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]
    for row in [header, ["-" * w for w in widths]] + rows:
        lines.append("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip())
    types = sorted({t for s in modes.values() for t in s.get("by_type", {})})
    if types:
        lines += ["", "hit@5 by question type:"]
        lines.append("  ".join(["type".ljust(10)] + [m.ljust(7) for m in modes]))
        for t in types:
            cells = [_fmt(s.get("by_type", {}).get(t, {}).get("hit@5")).ljust(7) for s in modes.values()]
            n = next((s["by_type"][t]["n"] for s in modes.values() if t in s.get("by_type", {})), 0)
            lines.append("  ".join([f"{t} ({n})".ljust(10)] + cells))
    stage_rows = {m: s.get("stage_ms") for m, s in modes.items() if s.get("stage_ms")}
    if stage_rows:
        lines += ["", "mean stage latency (ms):"]
        for m, stages in stage_rows.items():
            lines.append(f"  {m:<7} " + "  ".join(f"{n}={v}" for n, v in stages.items()))
    return "\n".join(lines)

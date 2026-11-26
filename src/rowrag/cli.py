"""Command line interface: ingest | ask | retrieve | chat | eval | stats | doctor."""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from . import __version__
from .chunking import ChunkerConfig
from .config import Settings
from .connectors import ConnectorError, GitHubConnector, LocalConnector
from .embeddings import make_embedder
from .evalkit import format_report, load_golden, run_eval
from .http import HttpError, default_fetch
from .index import Index
from .llm import BackendError, make_llm
from .pipeline import MODES, Answer, Pipeline, Stage


class CliError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def build_settings(args: argparse.Namespace) -> Settings:
    s = Settings.from_env(dotenv=args.env)
    over: dict = {}
    for attr, field in (("llm_backend", "llm_backend"), ("llm_model", "llm_model"),
                        ("embed_backend", "embed_backend"), ("embed_model", "embed_model"),
                        ("temperature", "temperature"), ("top_k", "top_k_context"), ("mode", "mode"),
                        ("corpus_lang", "corpus_lang")):
        value = getattr(args, attr, None)
        if value is not None:
            over[field] = value
    for attr, field in (("no_translate", "translate"), ("no_expand", "multi_query"),
                        ("no_rerank", "rerank"), ("no_table_qa", "table_qa")):
        if getattr(args, attr, False):
            over[field] = False
    return replace(s, **over)


def load_pipeline(args: argparse.Namespace) -> Pipeline:
    s = build_settings(args)
    directory = Path(args.index)
    if not (directory / "manifest.json").is_file():
        raise CliError(f"no index in {directory}{'/' if not str(directory).endswith('/') else ''}. "
                       "Run `rowrag ingest github ...` or `rowrag ingest local PATH` first.")
    index = Index.load(directory, s)
    saved = index.manifest.get("embed") or {}
    if saved and getattr(args, "embed_backend", None) is None:  # the index decides which embedder fits it
        s = replace(s, embed_backend=saved.get("backend", s.embed_backend),
                    embed_model=saved.get("model", s.embed_model),
                    hashing_dim=saved.get("hashing_dim", s.hashing_dim))
    return Pipeline(index, make_llm(s), make_embedder(s), s)


def _short(value, limit: int = 90) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def format_stages(stages: list[Stage]) -> str:
    lines = []
    for st in stages:
        info = " ".join(f"{k}={_short(v)}" for k, v in st.info.items() if v not in (None, "", [], {}))
        lines.append(f"  {st.name:<9} {st.ms:>8.0f} ms  {st.status:<8} {info}".rstrip())
    return "\n".join(lines)


def print_answer(ans: Answer, *, streamed: bool, trace: bool) -> None:
    if not streamed or ans.abstained:
        print(ans.text)
    else:
        print()
    if ans.sources:
        print("\nSources:")
        for s in ans.sources:
            print(f"  [{s.n}] {s.title}\n      {s.url}" if s.cited else f"  (consulted) {s.title}\n      {s.url}")
    for w in ans.warnings:
        print(f"warning: {w}", file=sys.stderr)
    if trace:
        print(f"\nTrace ({ans.mode} | lang={ans.lang} | {ans.total_ms:.0f} ms | "
              f"prompt={ans.prompt_tokens} tok, completion={ans.completion_tokens} tok):", file=sys.stderr)
        print(format_stages(ans.stages), file=sys.stderr)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_ingest(args: argparse.Namespace) -> int:
    s = build_settings(args)
    if args.source == "github":
        connector = GitHubConnector(
            args.repo, ref=args.ref, path=args.path, token=s.github_token, releases=not args.no_releases,
            releases_until=args.releases_until, max_releases=args.max_releases, notes_for=args.notes_for)
    else:
        connector = LocalConnector(args.path)
    cfg = ChunkerConfig(prose_max_chars=args.prose_chars, table_max_chars=args.table_chars,
                        code_max_chars=args.code_chars, overlap_chars=args.overlap, min_chars=args.min_chars)
    print(f"Reading {args.source} source ...", file=sys.stderr)
    t0 = time.perf_counter()
    docs = connector.documents(progress=lambda i, n: print(f"\r  documents {i}/{n}", end="", file=sys.stderr))
    print(f"\n  {len(docs)} documents in {time.perf_counter() - t0:.1f}s", file=sys.stderr)
    if not docs:
        raise CliError("the source produced no documents (is the path right, and does it contain .md / .mdx files?)")
    if connector.describe().get("tree_truncated"):
        print("warning: GitHub truncated the file listing; some documents may be missing "
              "(point --path at a smaller folder)", file=sys.stderr)

    directory = Path(args.index)
    previous = None
    if (directory / "manifest.json").is_file() and not args.rebuild:
        try:
            previous = Index.load(directory, s)
        except (OSError, ValueError, KeyError):
            previous = None
    embedder = make_embedder(s)
    t0 = time.perf_counter()
    index = Index.build(docs, chunker_cfg=cfg, embedder=embedder, settings=s, previous=previous,
                        sources=[connector.describe()],
                        progress=lambda i, n: print(f"\r  embedding {i}/{n}", end="", file=sys.stderr))
    index.manifest["embed"] = {"backend": s.embed_backend, "model": s.embed_model, "hashing_dim": s.hashing_dim}
    index.save(directory)
    st = index.stats()
    m = index.manifest
    print(f"\nIngested {st['documents']} documents -> {st['chunks']} chunks "
          f"({st['by_kind'].get('table', 0)} table chunks in {st['tables']} tables, "
          f"{st['by_kind'].get('code', 0)} code, {st['by_kind'].get('prose', 0)} prose)")
    print(f"Embedded {m['embedded']} chunks, reused {m['reused']} with {m['embedder']} "
          f"in {time.perf_counter() - t0:.1f}s")
    print(f"Index saved to {directory} (scheme {m['scheme']}, {st['dense_mib']} MiB of vectors)")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    pipe = load_pipeline(args)
    streaming = not (args.no_stream or args.json)
    ans = pipe.ask(args.question, mode=args.mode,
                   on_token=(lambda t: print(t, end="", flush=True)) if streaming else None)
    if args.json:
        print(json.dumps({
            "question": ans.question, "answer": ans.text, "abstained": ans.abstained, "lang": ans.lang,
            "mode": ans.mode, "sources": [s.__dict__ for s in ans.sources], "warnings": ans.warnings,
            "tokens": {"prompt": ans.prompt_tokens, "completion": ans.completion_tokens},
            "total_ms": ans.total_ms,
            "stages": [{"name": x.name, "ms": x.ms, "status": x.status, "info": x.info} for x in ans.stages],
        }, ensure_ascii=False, indent=2))
        return 0
    print_answer(ans, streamed=streaming, trace=args.trace)
    return 0


def cmd_retrieve(args: argparse.Namespace) -> int:
    pipe = load_pipeline(args)
    r = pipe.retrieve(args.question, mode=args.mode)
    print(f"mode={r.mode} lang={r.lang} query={r.search_query!r}")
    for rank, h in enumerate(r.hits[:args.k], 1):
        snippet = " ".join(h.chunk.text.split())[:110]
        print(f"{rank:>2}. {h.score:7.3f}  {h.chunk.kind:<5} {h.chunk.path}\n      {snippet}")
    if r.table and r.table.used:
        print("\n" + r.table.title + "\n" + r.table.text)
    if args.trace:
        print("\nTrace:", file=sys.stderr)
        print(format_stages(r.stages), file=sys.stderr)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    pipe = load_pipeline(args)
    print(f"rowrag {__version__} chat | mode={pipe.s.mode} | /mode NAME, /trace, /reset, /quit")
    history: list[tuple[str, str]] = []
    trace = args.trace
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in ("/quit", "/exit"):
            return 0
        if line == "/trace":
            trace = not trace
            print(f"trace {'on' if trace else 'off'}")
            continue
        if line == "/reset":
            history.clear()
            print("history cleared")
            continue
        if line.startswith("/mode"):
            name = line.partition(" ")[2].strip()
            if name in MODES:
                pipe.s = replace(pipe.s, mode=name)
                print(f"mode = {name}")
            else:
                print(f"modes: {', '.join(MODES)}")
            continue
        try:
            ans = pipe.ask(line, history=history, on_token=lambda t: print(t, end="", flush=True))
        except BackendError as exc:
            print(f"error: {exc}")
            continue
        print_answer(ans, streamed=True, trace=trace)
        history.append((line, ans.text))


def cmd_eval(args: argparse.Namespace) -> int:
    pipe = load_pipeline(args)
    items = load_golden(args.golden)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    report = run_eval(pipe, items, modes=modes, answers=args.answers,
                      progress=lambda m, i, n: print(f"\r  {m}: {i}/{n}", end="", file=sys.stderr))
    print(file=sys.stderr)
    print(format_report(report))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nfull report written to {args.out}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    directory = Path(args.index)
    if not (directory / "manifest.json").is_file():
        raise CliError(f"no index in {directory}")
    index = Index.load(directory, build_settings(args))
    print(json.dumps({"stats": index.stats(), "sources": index.manifest.get("sources"),
                      "created_at": index.manifest.get("created_at")}, indent=2, ensure_ascii=False))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    s = build_settings(args)
    failures = 0

    def report(ok: bool, label: str, detail: str = "") -> None:
        nonlocal failures
        failures += not ok
        print(f"[{'ok' if ok else 'FAIL'}] {label}" + (f" - {detail}" if detail else ""))

    print(f"rowrag {__version__} | python {sys.version.split()[0]} | llm={s.llm_backend}:{s.llm_model} "
          f"| embeddings={s.embed_backend}:{s.embed_model}")
    if "ollama" in (s.llm_backend, s.embed_backend):
        try:
            status, body, _ = default_fetch(s.ollama_host.rstrip("/") + "/api/tags", timeout=5)
            report(status == 200, f"Ollama reachable at {s.ollama_host}")
            have = {m["name"] for m in json.loads(body.decode("utf-8")).get("models", [])} if status == 200 else set()
            for backend, model in ((s.llm_backend, s.llm_model), (s.embed_backend, s.embed_model)):
                if backend == "ollama":
                    present = model in have or f"{model}:latest" in have
                    report(present, f"model {model} is pulled", "" if present else f"run: ollama pull {model}")
        except HttpError as exc:
            report(False, f"Ollama reachable at {s.ollama_host}", f"{exc}. Start it with `ollama serve`.")
    try:
        t0 = time.perf_counter()
        vec = make_embedder(s).embed_query("hello")
        report(True, "embedding call", f"{len(vec)} dims in {(time.perf_counter() - t0) * 1000:.0f} ms")
    except Exception as exc:
        report(False, "embedding call", str(exc))
    try:
        t0 = time.perf_counter()
        reply = make_llm(s).complete([{"role": "user", "content": "Reply with the single word: ok"}],
                                     task="answer", temperature=0.0, max_tokens=8, seed=s.seed)
        report(True, "generation call", f"{reply.text.strip()[:30]!r} in {(time.perf_counter() - t0) * 1000:.0f} ms")
    except Exception as exc:
        report(False, "generation call", str(exc))
    return 1 if failures else 0


# --------------------------------------------------------------------------- #
# Argument parsing
# --------------------------------------------------------------------------- #
def _common() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    g = p.add_argument_group("backends and behaviour (defaults come from .env / environment)")
    g.add_argument("--env", default=".env", help="dotenv file to read (default: .env)")
    g.add_argument("--index", default="index", help="index directory (default: index)")
    g.add_argument("--llm-backend", choices=["ollama", "openai", "extractive"])
    g.add_argument("--llm-model")
    g.add_argument("--embed-backend", choices=["ollama", "openai", "hashing"])
    g.add_argument("--embed-model")
    g.add_argument("--temperature", type=float, help="final-answer temperature (default 0.1)")
    g.add_argument("--top-k", type=int, help="passages sent to the generator (default 10)")
    g.add_argument("--corpus-lang", help="language of the documents (default en)")
    g.add_argument("--no-translate", action="store_true")
    g.add_argument("--no-expand", action="store_true", help="disable multi-query expansion")
    g.add_argument("--no-rerank", action="store_true")
    g.add_argument("--no-table-qa", action="store_true")
    return p


def build_parser() -> argparse.ArgumentParser:
    common = _common()
    parser = argparse.ArgumentParser(prog="rowrag", description="Retrieval-augmented QA over technical documentation.")
    parser.add_argument("--version", action="version", version=f"rowrag {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    ing = sub.add_parser("ingest", help="read a source and build the index")
    ing_sub = ing.add_subparsers(dest="source", required=True)
    tuning = argparse.ArgumentParser(add_help=False)
    t = tuning.add_argument_group("chunking (safety caps, not tuned hyper-parameters)")
    t.add_argument("--prose-chars", type=int, default=ChunkerConfig.prose_max_chars)
    t.add_argument("--table-chars", type=int, default=ChunkerConfig.table_max_chars)
    t.add_argument("--code-chars", type=int, default=ChunkerConfig.code_max_chars)
    t.add_argument("--overlap", type=int, default=ChunkerConfig.overlap_chars)
    t.add_argument("--min-chars", type=int, default=ChunkerConfig.min_chars)
    t.add_argument("--rebuild", action="store_true", help="ignore the previous index (re-embed everything)")
    gh = ing_sub.add_parser("github", parents=[common, tuning], help="Markdown/MDX docs and releases of a GitHub repo")
    gh.add_argument("--repo", required=True, help="owner/name, e.g. ollama/ollama")
    gh.add_argument("--ref", default="HEAD", help="branch, tag or commit SHA (a SHA makes the corpus reproducible)")
    gh.add_argument("--path", default="docs", help="folder with the documentation (default: docs)")
    gh.add_argument("--no-releases", action="store_true")
    gh.add_argument("--releases-until", metavar="YYYY-MM-DD", help="ignore releases published after this date")
    gh.add_argument("--max-releases", type=int, default=200)
    gh.add_argument("--notes-for", type=int, default=10, help="include notes of the latest N releases")
    gh.set_defaults(func=cmd_ingest)
    loc = ing_sub.add_parser("local", parents=[common, tuning], help="a folder of Markdown/MDX files")
    loc.add_argument("path")
    loc.set_defaults(func=cmd_ingest)

    ask = sub.add_parser("ask", parents=[common], help="ask one question")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=MODES)
    ask.add_argument("--trace", action="store_true", help="print per-stage timings and decisions")
    ask.add_argument("--no-stream", action="store_true")
    ask.add_argument("--json", action="store_true", help="machine-readable output")
    ask.set_defaults(func=cmd_ask)

    ret = sub.add_parser("retrieve", parents=[common], help="show the retrieved passages (no generation)")
    ret.add_argument("question")
    ret.add_argument("--mode", choices=MODES)
    ret.add_argument("-k", type=int, default=10)
    ret.add_argument("--trace", action="store_true")
    ret.set_defaults(func=cmd_retrieve)

    chat = sub.add_parser("chat", parents=[common], help="interactive session with follow-up questions")
    chat.add_argument("--mode", choices=MODES)
    chat.add_argument("--trace", action="store_true")
    chat.set_defaults(func=cmd_chat)

    ev = sub.add_parser("eval", parents=[common], help="evaluate retrieval (and answers) on a golden set")
    ev.add_argument("--golden", default="eval/golden_ollama.jsonl")
    ev.add_argument("--modes", default="bm25,dense,rrf,union,rerank,full")
    ev.add_argument("--answers", action="store_true", help="also generate and grade answers (needs the LLM)")
    ev.add_argument("--out", help="write the full JSON report here")
    ev.set_defaults(func=cmd_eval)

    sub.add_parser("stats", parents=[common], help="index statistics").set_defaults(func=cmd_stats)
    sub.add_parser("doctor", parents=[common], help="check that the model backends work").set_defaults(func=cmd_doctor)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (CliError, ConnectorError, BackendError, HttpError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

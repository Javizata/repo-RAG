# rowrag

**Table-aware hybrid RAG for technical documentation, with zero runtime dependencies.**

Ask a question in English, Spanish, French or Portuguese about a documentation set and get an answer that is
**cited** and **grounded**, or an explicit *"I couldn't find this in the documentation"* instead of a guess.

The demo corpus is the public [ollama/ollama](https://github.com/ollama/ollama) documentation plus its GitHub
Releases, pinned to an exact commit so every result is reproducible. The source is pluggable: a connector is one
small class (see [Add your own source](#add-your-own-source)).

```text
$ rowrag ask "¿Cuál es la última versión estable de Ollama?" --trace
La última versión estable es v0.40.18, publicada el 2026-11-24 [1].

Sources:
  [1] Table lookup: Release table (ollama/ollama > Releases > ollama/ollama releases > Release table)
      https://github.com/ollama/ollama/releases
```

*(Illustrative: the corpus facts are real and the format is the real one; the sentence is what a correct run looks
like. Reproduce it with the quickstart below.)*

## Why it is interesting

| Problem in real documentation RAG | What rowrag does |
|---|---|
| Fixed-size windows cut commands and tables in half | **Structure-aware chunking**: heading-bounded sections; prose, code and tables become different chunk kinds; code is kept verbatim with the sentence that introduces it |
| "What is the latest version?" is an *ordering* problem, not a similarity problem | **Neuro-symbolic table QA**: the LLM only writes a small JSON plan; Python selects and orders rows (semantic versions, dates, pre-releases) |
| BM25 and embeddings each miss different questions | **Hybrid candidate pool** (interleaved union, not rank fusion) followed by an **LLM listwise rerank** |
| Users ask in another language than the docs | Language detection, translation to the corpus language, multi-query expansion |
| LLMs answer even when the docs do not | A sentinel-based **abstention**, localized to the user's language, plus validated citations |
| "It seems better" is not evidence | A golden-set **evaluation harness** with ablation modes (`bm25` ... `full`) and per-stage latency |
| Local model servers reload when `num_ctx` changes | `temperature`, `max_tokens` and `num_ctx` on **every** call (and `seed` on the answer), never left to server defaults |

Everything is standard library Python (about 3k lines of source, 165 tests that need no network and no model).

## Quickstart

Requirements: Python 3.10+ and [Ollama](https://ollama.com) (or any OpenAI-compatible endpoint).

```bash
pip install -e .                 # no runtime dependencies; or run `python -m rowrag` with PYTHONPATH=src
ollama pull qwen2.5:7b           # generation, translation, reranking, table plans
ollama pull nomic-embed-text     # embeddings
rowrag doctor                    # checks Ollama, both models, one embedding call and one generation call

# Ingest the pinned snapshot: docs/ of ollama/ollama + its releases up to a fixed date
rowrag ingest github --repo ollama/ollama --ref 924cc286cc592f49c481fa84e15fa60dbc75989e \
                     --path docs --releases-until 2026-11-24

rowrag ask "How do I make Ollama listen on my network instead of only localhost?"
rowrag ask "¿Cuánto tiempo permanece un modelo en memoria por defecto?" --trace
rowrag chat                      # follow-up questions are rewritten into standalone ones
```

No models yet? The whole pipeline also runs offline with a lexical hashing embedder and a model-free extractive
answerer (useful for development, CI and a first look; it is a baseline, not a demo of the LLM stages):

```bash
rowrag ingest local tests/fixtures --embed-backend hashing --index /tmp/demo
rowrag ask "What is the default of max_connections?" --index /tmp/demo --llm-backend extractive --embed-backend hashing
```

Other useful commands:

```bash
rowrag retrieve "num_ctx default" --mode bm25 -k 5     # inspect retrieval without generation
rowrag ask "..." --mode union --json                   # machine-readable answer + full trace
rowrag stats                                           # chunk-size distribution, vocabulary, index fingerprint
rowrag eval --modes bm25,dense,rrf,union,rerank,full --answers --out eval/report.json
```

## Architecture

```mermaid
flowchart TB
    subgraph ingest["Ingest: rowrag ingest ..."]
        direction LR
        SRC["Connector<br/>GitHub docs + releases / local folder / yours"] --> PARSE["Markdown + MDX parser"]
        PARSE --> CHUNK["Structure-aware chunker<br/>prose / code / table"]
        CHUNK --> IDX[("Index<br/>chunks.jsonl + vectors.f32 + BM25")]
    end
    subgraph ask["Ask: rowrag ask ..."]
        direction LR
        Q["Question<br/>EN / ES / FR / PT"] --> ROUTE["Detect language<br/>translate + expand"]
        ROUTE --> POOL["Candidate pool<br/>BM25 + dense, interleaved, cap 40"]
        POOL --> RERANK["LLM listwise rerank<br/>+ identifier boost"]
        RERANK --> TABLE["Table planner (LLM)<br/>executor (Python)"]
        TABLE --> GEN["Generation<br/>cited, abstains"]
    end
    IDX --> POOL
```

Every stage between the question and the generation is **fail-open**: if the model is down, slow or returns garbage,
the stage is marked `failed`/`fallback` in the trace and the pipeline continues with plain hybrid retrieval. Only the
final generation may raise. Modes expose the stages for ablation:

| mode | what runs |
|---|---|
| `bm25` / `dense` | one retriever |
| `rrf` | reciprocal-rank fusion of both (LLM-free baseline) |
| `union` | translate + multi-query + interleaved candidate pool, no rerank |
| `rerank` | `union` + LLM listwise rerank + identifier boost |
| `full` | `rerank` + table planner/executor (default) |

## Design decisions

The short version; [docs/DESIGN.md](docs/DESIGN.md) has the reasoning, the alternatives and the failure modes.

| Area | Choice | Why |
|---|---|---|
| Chunk unit | Heading-bounded sections; separate `prose` / `code` / `table` chunks | The author's own structure is the best boundary. Caps (prose 2400, code 3000, table 3000 chars) are *safety bounds*; the effective size comes from the document |
| Forced splits | Sentence / line boundaries, 200-char overlap on prose only; a tiny closing code fragment is glued back | Never cut mid-command; overlap only where a split is unavoidable |
| Tiny sections | Prose under 160 chars is folded into the previous prose chunk | Heading-only chunks poison retrieval |
| Code | Kept verbatim, introduced by its lead-in sentence; base64/hash blobs of 300+ chars are replaced by a marker | Commands are the answer in technical docs; a blob can exceed any cap because one line cannot be split |
| Tables | Parsed into typed rows kept *in the chunk payload*; rows serialized as `Row N -> col: value`; category first columns grouped | Table QA never re-parses text; every row keeps its original number |
| Breadcrumb | `repo > page > section` is prepended to both the BM25 text and the embedded text | Page and section names carry meaning the body often omits |
| Lexical | BM25 (Lucene IDF, k1=1.2, b=0.75), accent folding, tiny plural/silent-e stemmer, identifiers (`num_ctx`, `OLLAMA_HOST`, `v0.5.0`) kept whole *and* split | Identifiers are the most valuable query terms in technical docs |
| Dense | `nomic-embed-text` with `search_document:` / `search_query:` prefixes, exact cosine search | The model was trained with those prefixes; at this scale brute force has no recall loss and needs no service |
| Candidate pool | Round-robin **union** of all lists (main 20+10, original-language 12+6, 3 expansions 8+6 each), capped at 40 | RRF can bury a hit that only one retriever finds; a reranker can only fix what is in the pool |
| Rerank | One listwise LLM call over 400-char snippets, token-budgeted, fail-open; identifiers present in the question lift the chunks that contain them | Cross-reading is the cheapest big quality step; the boost ignores identifiers that appear in more than half of the candidates |
| Table QA | LLM writes `{table, filters, op, sort_by}`; Python matches (exact, token set, substring, subset) and orders (date / semver / number) | LLMs are poor at picking one row of a long table and at `v1.10.0 > v1.9.0` |
| Table discovery | Candidates = tables of retrieved chunks, interleaved with a BM25 over table *cards* (path, caption, columns, key values) | On the real corpus the Releases table chunk ranked 59th for "latest release": a table must be findable by what it is called |
| Generation | `temperature=0.1`, `seed=7`, `max_tokens=700`, `num_ctx=8192` on every call; answer in the user's language | Low variance for factual QA, reproducible runs, no model reloads |
| Abstention | The model answers `[[NO_ANSWER]]`; the pipeline localizes it. Citations outside the provided passages are reported | A sentinel is machine-checkable; free-text refusals are not |
| Dependencies | Standard library only; Ollama / OpenAI-compatible over HTTP | Auditable, portable, no supply chain. Cost: no ANN index (see limitations) |

## Evaluation

`eval/golden_ollama.jsonl` has 33 hand-written questions over the pinned snapshot: 25 English and 8 in Spanish, French
and Portuguese, covering lookups, how-tos, table rows, "latest release" and three unanswerable ones. Metrics:
`hit@k` / `MRR` (a chunk is relevant if it comes from the expected document *and* contains the expected text),
`accuracy`, `abstain_ok`, `false_abstain`, `cited`, `lang_ok`, and mean latency per stage.

LLM-free baselines, measured on the pinned snapshot (980 chunks). `dense` here is the offline hashing embedder, which
captures lexical overlap only; use `nomic-embed-text` for the semantic number:

| mode | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| `bm25` | 0.60 | 0.77 | 0.80 | 0.93 | 0.71 |
| `dense` (hashing) | 0.40 | 0.60 | 0.60 | 0.77 | 0.51 |
| `rrf` | 0.60 | 0.70 | 0.80 | 0.87 | 0.68 |

The only question none of these can answer is *"What is the latest stable release?"*: the right chunk ranks 59th for
BM25 (41st with the initial settings), far outside any candidate pool. That is exactly what the table stage exists for
(`full` mode). Run
`rowrag eval --modes bm25,dense,rrf,union,rerank,full --answers` with your models to fill in the remaining rows.

To compare local Ollama models on the same 33-question golden set and index:

```bash
python scripts/benchmark_models.py
```

By default this checks and evaluates `qwen2.5:7b` and `qwen3:8b` in `full` mode, including answer quality and
latency. Ensure both models are pulled and the index exists first. The full answer evaluation makes multiple model
calls per question and can take a while. JSON reports and a summary CSV are written to `benchmark-results/`.
Override the model tags with `--models`, for example `python scripts/benchmark_models.py --models qwen3:4b qwen3:8b`.

**Sensitivity of the chunking and BM25 parameters** (BM25 only, 30 answerable questions; one question is 3.3 points):

| Change | hit@5 | hit@10 | MRR |
|---|---|---|---|
| initial defaults (table cap 6000, k1 1.5) | 0.77 | 0.87 | 0.698 |
| table cap 3000 (**adopted**) | 0.77 | 0.93 | 0.707 |
| table cap 1500 / 800 | 0.80 | 0.93 | 0.709 / 0.711 |
| prose cap 1200 / 4000 | 0.77 | 0.87 | 0.698 |
| code cap 1500 / 6000 | 0.77 | 0.87 | 0.698 |
| min chunk 0 / 80 / 320 chars | 0.77 | 0.87 / 0.87 / 0.93 | 0.698 / 0.698 / 0.704 |
| k1 1.2 (**adopted**, Lucene default) / 2.0 | 0.80 / 0.77 | 0.93 / 0.87 | 0.708 / 0.698 |
| b 0.5 / 0.9 | 0.80 / 0.80 | 0.90 / 0.87 | 0.725 / 0.689 |

Reading: nothing moves by more than two questions, i.e. the results are within noise for n=30. The chunk caps behave as
safety bounds, as designed. Only the table cap showed a consistent direction, and the library-default k1 was adopted
instead of tuning on thirty questions. This is the kind of claim a bigger golden set would have to confirm.

## Add your own source

A connector returns Markdown plus provenance. Nothing downstream knows where the text came from.

```python
from rowrag.chunking import ChunkerConfig
from rowrag.config import Settings
from rowrag.embeddings import make_embedder
from rowrag.index import Index
from rowrag.models import SourceDocument

class MyConnector:
    kind = "mine"
    def documents(self, progress=None):
        return [SourceDocument(doc_id="page-1", title="Page 1", url="https://example.com/page-1",
                               body="# Page 1\n\nMarkdown or MDX...", breadcrumb=("My site", "Page 1"))]
    def describe(self):
        return {"kind": self.kind}

settings = Settings.from_env()
index = Index.build(MyConnector().documents(), chunker_cfg=ChunkerConfig(),
                    embedder=make_embedder(settings), settings=settings)
index.save("index")
```

HTML-based sources (a wiki, Notion, a CMS) only need an HTML-to-Markdown step inside the connector; tables should
come out as GFM pipe tables so the table stage can use them.

## Configuration

Precedence: command-line flags, real environment variables, `.env`, defaults. Every setting can be given as
`ROWRAG_<FIELD>` (for example `ROWRAG_TEMPERATURE=0.2`); the common ones also have plain aliases.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BACKEND` / `LLM_MODEL` | `ollama` / `qwen2.5:7b` | `ollama`, `openai` (any compatible endpoint) or `extractive` |
| `EMBED_BACKEND` / `EMBED_MODEL` | `ollama` / `nomic-embed-text` | `ollama`, `openai` or `hashing` |
| `OLLAMA_HOST` | `http://localhost:11434` | |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY` | | Groq, OpenRouter, vLLM, LM Studio, OpenAI... |
| `GITHUB_TOKEN` | | optional; raises the GitHub API limit from 60 to 5000 requests/hour |
| `ROWRAG_THINK` | *(model default)* | set to `false` for reasoning models so thinking tokens do not eat `max_tokens` |
| `ROWRAG_CORPUS_LANG` | `en` | language of the documents; questions in other languages are translated to it |
| `ROWRAG_TEMPERATURE`, `ROWRAG_SEED`, `ROWRAG_MAX_TOKENS`, `ROWRAG_NUM_CTX` | `0.1`, `7`, `700`, `8192` | generation |
| `ROWRAG_TOP_K_CONTEXT`, `ROWRAG_POOL_MAX` | `10`, `40` | passages sent to the generator, candidate pool size |

An index remembers the embedder that built it and queries use the same one automatically.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Cannot reach Ollama` | `ollama serve`, or set `OLLAMA_HOST` |
| `Ollama does not have the model ...` | `ollama pull <model>` (`rowrag doctor` lists what is missing) |
| `GitHub API rate limit reached` | set `GITHUB_TOKEN` |
| Behind a corporate proxy | set `HTTPS_PROXY`; local Ollama traffic always bypasses it |
| `CERTIFICATE_VERIFY_FAILED ... Basic Constraints` | the proxy's CA fails Python 3.13's strict profile: set `SSL_CERT_FILE` to the corporate CA bundle, or as a fallback `ROWRAG_TLS_RELAX_STRICT=1` (still verifies chain and host name) |
| Empty answers with a reasoning model | `ROWRAG_THINK=false` |
| Slow on CPU | `--no-expand --no-rerank --no-table-qa` (or `--mode union`) trade quality for latency |

## Limitations (honest ones)

* The golden set is small (33), written by one person against one snapshot. Treat the numbers as indicative and extend
  the set before drawing conclusions. The LLM-dependent stages are covered by deterministic tests with scripted models
  and a wire-level fake of the Ollama API, but their quality numbers depend on the models you run.
* Search is exact and pure Python: about 6 ms p50 per dense query on the development machine (980 chunks x 384
  dimensions, hashing embedder), linear in corpus size. Beyond tens of thousands of chunks, put the vectors in an ANN
  index or a vector database.
* The corpus can contradict itself (the Ollama docs give different default context lengths on different pages). rowrag
  reports what the retrieved passages say; it cannot know which page is current.
* Language detection is a stopword heuristic for EN / ES / FR / PT. Other languages fall back to "same as the corpus".
* The full pipeline makes 4 to 5 LLM calls per question (translate when needed, expand, rerank, table plan, answer).
  Disable stages with the flags above when latency matters more than quality.
* The hashing embedder and the extractive answerer are development baselines, not alternatives to real models.

Roadmap: more connectors (Docusaurus sites, Discourse, Notion exports), an optional Qdrant / pgvector index, a
cross-encoder reranker option, LLM-judged faithfulness metrics, and a small web demo.

## Project layout

```text
src/rowrag/
  connectors/   github.py (docs + releases, pinned to a commit), local.py, base.py
  markdown.py   Markdown + MDX parser           chunking.py   structure-aware chunker
  tables.py     table serialization / grouping  index.py      chunks + BM25 + vectors on disk, incremental
  bm25.py       inverted-index BM25             fusion.py     RRF and interleaved union
  embeddings.py Ollama / OpenAI / hashing       llm.py        Ollama / OpenAI / extractive / scripted
  rerank.py     listwise rerank + id boost      tableqa.py    plan -> execute, typed ordering, table cards
  prompts.py    every prompt, versioned         pipeline.py   modes, fail-open stages, trace, abstention
  evalkit.py    golden-set harness              cli.py        ingest | ask | retrieve | chat | eval | stats | doctor
eval/golden_ollama.jsonl
tests/          165 tests: parser, chunker, retrieval, rerank, table QA, pipeline, connectors, CLI, wire protocol
docs/DESIGN.md  rationale, alternatives, failure modes
```

## Tests

```bash
python -m unittest discover -s tests -t . -v      # standard library only, no network, no models
```

## License

MIT. The demo corpus (documentation and release notes of ollama/ollama) is not part of this repository; it is fetched
at ingest time and remains under its own license.

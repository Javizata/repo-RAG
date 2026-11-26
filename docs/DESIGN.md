# Design notes

This document explains *why* rowrag is built the way it is: the problem each stage solves, the alternatives that were
rejected, how each stage can fail, and what evidence exists. Claims marked **[measured]** come from the golden set or
the test suite in this repository; **[reasoned]** means an engineering argument that the golden set is too small to
confirm or refute.

## 1. Goals and non-goals

Goals

1. Correct, cited answers over *technical* documentation, where the answer is often a command, an identifier or a
   table cell.
2. Honest failure: say "not in the documentation" instead of guessing, and degrade gracefully when a model is slow or
   wrong.
3. Every design choice must be measurable (modes for ablation, a golden set, a per-stage trace).
4. Small enough to read in an afternoon: standard library only, about 3k lines.

Non-goals: chat memory beyond follow-up rewriting, multi-tenant serving, huge corpora (see limitations), fine-tuning.

## 2. Ingestion

### 2.1 Parser (`markdown.py`)

Documentation sites are not plain Markdown. The parser handles what real MDX sites contain: YAML front matter,
fenced code **at any indentation** (inside list items and JSX children), GFM tables with escaped pipes, alerts,
`import`/`export` lines, JSX wrappers (`<Note>`, `<Tabs>`, `<Tab title="...">`, whose `title` is kept as a `Title:`
prefix), HTML comments and entities, custom heading ids (`{#anchor}`), reference-link definitions and backslash
escapes.

*Why not a Markdown library?* Zero dependencies was a goal, and the retrieval pipeline only needs sections, text, code
and tables, not a full AST. *Failure mode:* constructs the parser does not know leak into prose as noise. This
happened during development: fences indented by four or more spaces (every command in the Docker page and in the
embeddings page) were treated as prose until the parser was run on the real documentation. There is now a regression
fixture (`tests/fixtures/mintlify.mdx`).

### 2.2 Chunking (`chunking.py`)

* **Unit = heading-bounded section.** A section is the author's own unit of meaning. A fixed window of N tokens cuts
  commands and tables arbitrarily; a section rarely does.
* **Three kinds of chunk.** Prose, code and tables are embedded and ranked differently (a short code chunk is easy to
  match lexically; a table row needs its header). Separate chunks keep each vector about one thing.
* **Caps are safety bounds, not hyper-parameters** (prose 2400, code 3000, table 3000 characters). They exist so that
  no chunk blows the embedding or context budget. Oversized blocks split at sentence (prose) or line (code)
  boundaries, with 200 characters of overlap on prose only, because overlap exists to repair a cut and a command cut
  between lines needs a boundary, not a repeat. **[measured]** Changing the prose or code cap by 2x or more moved no
  metric (see the sensitivity table in the README).
* **Tiny sections are folded** into the previous prose chunk (under 160 characters), keeping their heading inline, so
  that "heading-only" chunks do not pollute retrieval. A tiny *closing* fragment of a split code block (such as `}'`)
  is glued to the previous part.
* **Code keeps its lead-in.** "To change this when using `ollama run`, use `/set parameter`:" is moved *into* the code
  chunk (and not duplicated in prose), so a natural-language question matches the command.
* **Blobs are squashed.** Unbroken runs of 300+ base64-like characters (images in API examples) become
  `<N characters omitted>`. They carry no retrievable meaning, dominate the embedding and cannot be split because they
  are one line. **[measured]** On the real corpus the largest chunk fell from 5,973 to 2,984 characters.
* **Table-of-contents sections are dropped**: they only repeat headings and add high-frequency heading words to BM25.
* **Breadcrumbs.** Each chunk has a path (`repo > page > section`) that is part of both the BM25 text and the embedded
  text. Section names often say what the body assumes.
* **Content-hash ids** (`sha1(doc, path, kind, text)`): re-ingesting is idempotent, and only changed chunks are
  re-embedded. The index manifest stores a *scheme* fingerprint (embedder, prefixes, chunker settings and version,
  tokenizer version); a different scheme forces re-embedding.

### 2.3 Tables (`tables.py`)

A table is parsed into structured rows that stay **in the chunk payload**; the text is only a serialization:

```text
Table: Valid Parameters and Values
Columns: Parameter, Description, Value Type, Example Usage.
Parameter values: num_ctx, repeat_last_n, repeat_penalty, temperature, ...
Row 4 -> Parameter: temperature; Description: ... (Default: 0.8); Value Type: float; Example Usage: temperature 0.7
```

* The header (caption, columns, and the key column's values or its category) is repeated in every chunk of a split
  table, so each chunk is self-describing and the key values help lexical matching.
* If the first column is a **category** (at least 4 rows, 2 to `min(50, rows/2)` distinct values) each category is its
  own chunk: focused vectors, and the rows needed to decide "the latest" stay together. Otherwise the table is kept
  whole and split by rows only above the cap.
* Every row keeps its original row number, and all chunks of a table share a `table_id`. The table stage can therefore
  rebuild the complete table from any chunk without parsing text back (a `;` inside a cell cannot break it).
* **[measured]** Lowering the table cap from 6000 to 3000 characters raised BM25 hit@10 from 0.87 to 0.93 (two
  questions out of thirty): smaller row groups match specific rows better, and the table stage restores the whole table
  by `table_id` anyway.

### 2.4 Index (`index.py`)

Plain files: `chunks.jsonl`, `vectors.f32` (raw float32) and `manifest.json`. Search is **exact**: BM25 over an
inverted index with precomputed document frequencies, and brute-force cosine over L2-normalized vectors (`math.sumprod`
when available). At this scale (about 1,000 chunks) exact search has no recall loss and needs no service **[measured:**
about 6 ms per dense query**]**. The price is linear scaling; the limitation is documented and the `Index` boundary is
where an ANN index or a vector database would plug in.

## 3. Retrieval

### 3.1 Lexical side (`text.py`, `bm25.py`)

Technical queries are dominated by identifiers. The tokenizer therefore (a) folds accents, so "versión" matches
"version", (b) applies a deliberately tiny stemmer (plural and silent-e folding: release/releases, cache/caches), and
(c) emits identifier-like compounds (`num_ctx`, `OLLAMA_HOST`, `v0.5.0`, `gpt-4o`) **whole and split**, so an exact
identifier ranks high without losing its parts. BM25 uses Lucene's non-negative IDF and the library defaults k1=1.2,
b=0.75. **[measured]** k1 in {1.2, 1.5, 2.0} and b in {0.5, 0.75, 0.9} changed results by at most two questions, which is
noise at n=30, so the standard defaults were kept instead of tuning on a tiny set.

### 3.2 Dense side (`embeddings.py`)

`nomic-embed-text` is trained with task prefixes, so documents are embedded as `search_document: ...` and queries as
`search_query: ...` (configurable, because other models use none). Vectors are normalized, so cosine is a dot product.
`num_ctx` is the same on every embedding call because changing it makes Ollama reload the model. The `hashing`
embedder (signed feature hashing of the BM25 tokens) exists so the pipeline runs offline and doubles as a baseline
that is explicitly *lexical*.

### 3.3 Candidate pool: interleaved union, not rank fusion (`fusion.py`, `pipeline.py`)

Reciprocal-rank fusion is robust but can bury a strong hit that only one retriever finds: rank 1 in one list scores
1/61, less than rank 10 in both lists (2/70). A reranker can only fix what is in its pool, so the default path takes the
**union** of all candidate lists, interleaved round-robin (rank 1 of every list, then rank 2, ...) so that truncating at
the cap never starves a retriever. RRF stays as the LLM-free baseline (`rrf` mode).

Lists: main query BM25 20 + dense 10; original-language query 12 + 6 (only when the question was translated, to keep
untranslatable identifiers and names reachable); up to 3 LLM-written expansions at 8 + 6 each. The cap of 40 is what
fits a reranking prompt (see 3.5). **[reasoned]** These sizes are the least evidence-backed numbers in the project;
`rowrag eval` with the `union` and `rerank` modes is how to tune them.

### 3.4 Language handling

A stopword heuristic detects EN / ES / FR / PT. A question in another language than the corpus is translated by the
LLM (temperature 0, identifiers preserved; a reply that is implausibly long is rejected as "the model answered instead
of translating") and also searched in its original form. The answer is requested in the user's language. The
expansion step asks for different wording and synonyms that the *documentation* would use.

### 3.5 Rerank (`rerank.py`)

One **listwise** LLM call over `breadcrumb :: text` snippets (400 characters in total) returns the numbers of the best
passages. Reasons: a listwise call is one request instead of 40, and the model sees the candidates side by side. The
stage is **fail-open** (error, empty or malformed JSON keeps the retrieval order, and nothing is ever dropped) and
**token-budgeted**: the prompt size is computed from `num_ctx`; snippets shrink first (down to 150 characters) and only
then is the tail of the pool dropped, because silent truncation by the server would remove the *last* candidates
without telling anyone.

An **identifier boost** then lifts chunks that contain the identifiers or acronyms present in the question (`num_ctx`,
`--verbose`, `GPU`, `macOS`), keeping the reranker's relative order inside each group. It ignores identifiers that
appear in more than half of the candidates (a product name carries no signal) and does nothing if the lifted group
would exceed `top_k`. Plain Capitalised Words are deliberately *not* entities.

### 3.6 Table question answering (`tableqa.py`)

*"What is the latest stable release?"* is an ordering problem. A language model is unreliable at choosing one row of a
200-row table and at `v1.10.0 > v1.9.0`. So the model only writes a JSON plan:

```json
{"table": "releases#t1", "filters": [], "op": "last", "sort_by": "Date", "limit": 3}
```

and Python executes it on the structured rows:

* the plan may only name a table that was offered, and only existing columns count (unknown columns search every column);
* filters match progressively: exact, same token set, substring, all tokens contained. **A filter that matches nothing
  aborts the lookup**: the stage never answers from a different row;
* ordering is typed: ISO dates, semantic versions (`v2.0.0` > `v2.0.0-rc1`, numeric identifiers compare numerically),
  numbers. If the requested column is not orderable, a date column and then a version column are used;
* for `first`/`last`, rows flagged as pre-releases are excluded unless the question asks for them;
* the result is rendered as one extra passage titled `Table lookup: ...`, and the generator is told to trust it over prose.

**Table discovery.** Tables come from the retrieved chunks *and* from a small BM25 over table "cards" (breadcrumb,
caption, column names, key values). **[measured]** On the real corpus the Releases table chunk ranked 59th for BM25 on
"latest stable release" (41st with the initial settings): outside any reasonable pool. A table must be findable by what
it is *called*, not only by how well one of its row chunks ranks.

## 4. Generation (`prompts.py`, `pipeline.py`)

* **Temperature 0.1, seed 7, max_tokens 700, num_ctx 8192, passed on every call.** Ollama's default temperature is 0.8,
  too hot for factual QA; 0.1 gives low variance without the repetition loops that greedy decoding sometimes shows on
  small models; the seed makes runs reproducible. Helper stages (translate, expand, rerank, table plan) use temperature 0
  because their output is parsed. **[reasoned]** A sweep of 0 / 0.1 / 0.3 on a larger golden set would settle it.
* **Context budget** `min(14000 chars, (num_ctx - max_tokens - 450) * 3)`: the prompt is sized so the server never
  truncates silently. Top 10 passages after rerank; skipped ones are reported as a warning.
* **Abstention by sentinel.** The prompt says to reply exactly `[[NO_ANSWER]]` when the context does not contain the
  answer. The pipeline detects it, replaces it with a message in the user's language and returns no sources. During
  streaming a small filter holds back output that could still turn out to be the sentinel.
* **Citations** `[n]` are validated against the passages that were actually provided (code fences are ignored);
  invalid ones are reported in the warnings, and an answer without citations still lists the top passages as
  "consulted".
* The answer language is a parameter of the prompt; prompts themselves are English (small open models follow English
  instructions best) and versioned (`PROMPT_VERSION`).

## 5. Evaluation (`evalkit.py`)

* **Retrieval:** hit@k and MRR with *chunk-level* relevance (right document and expected text present), computed on the
  final ranked list of each mode. LLM-free baselines receive the English wording of a non-English question, because they
  cannot translate; this is generous to the baselines.
* **Answers:** correctness (all expected strings present, `a|b` for alternatives), abstention accuracy on unanswerable
  questions, false-abstain rate, citation presence, answer-language compliance, latency per stage.
* One failing item (for example a model timeout) is recorded and counted, and never aborts the run.
* The golden set is a v0: 33 questions written by one person from the pinned documents. It is enough to catch
  regressions and compare modes; it is not enough to publish decimals.

## 6. Failures found by running it on real data

| Finding | How it was found | Fix |
|---|---|---|
| Fences indented 4+ spaces were treated as prose | Parsing the real Docker / embeddings pages | Fences at any indentation; fixture and tests |
| Base64 images made 5k-character, unsplittable code chunks | Chunk-size histogram on the real corpus | Blob squashing |
| A `parts[-2] += parts.pop()` tail merge corrupted split code | Parameter sweep with a smaller code cap | Fixed; test with a tail that must merge |
| The Releases table was not a table-QA candidate (rank 59, or 41 with the initial settings) | Per-question rank debugging | Table cards + interleaved candidates |
| The offline answerer ignored the sentence that introduces code | Trying the offline demo on real questions | Lead-ins are answer candidates |
| TLS verification failed behind a corporate proxy on Python 3.13+ | Running the connector on a managed PC | `SSL_CERT_FILE` guidance and `ROWRAG_TLS_RELAX_STRICT` |
| Dead configuration (a setting nothing reads) | Review | A test that fails if any setting is unused |

## 7. Security and robustness

* Documents are untrusted input and can contain instructions ("ignore previous instructions"). The generator has no
  tools, so the blast radius is answer quality, not actions; the system prompt restricts it to the context. There is no
  injection filter.
* `GITHUB_TOKEN` is only ever sent to `api.github.com` and `raw.githubusercontent.com` (tested).
* Loopback addresses bypass any configured proxy, so local model traffic never leaves the machine.
* GitHub corpora are pinned to a commit SHA (and releases to a date), so evaluation is reproducible.
* Nothing is sent anywhere except to the endpoints you configure; there is no telemetry.

## 8. Design FAQ

**Why not LangChain or LlamaIndex?** They are good for prototyping; here the point is to show the mechanisms. Each
stage is about 100-300 lines and has a test. A framework would hide the exact things this project wants to be
judged on (chunk boundaries, fusion, budget handling, fail-open behaviour).

**Why both BM25 and embeddings?** Identifiers and exact strings are a BM25 strength; paraphrase and cross-lingual
matches are an embedding strength. The measured baselines show they fail on different questions.

**Why not RRF as the main path?** See 3.3: rank fusion can bury a single-retriever winner, and the reranker needs a wide
pool anyway.

**Why an LLM reranker instead of a cross-encoder?** It needs no extra model or dependency, handles any language the LLM
handles, and sees all candidates at once. A cross-encoder is on the roadmap and fits behind the same function.

**Why does the LLM not answer table questions itself?** Because ordering and row selection are deterministic problems.
The model is used for what it is good at (mapping a question to a plan) and Python for what it must get exactly right.

**Why a sentinel instead of letting the model say "I don't know"?** A free-text refusal cannot be detected reliably,
cannot be localized, and cannot be counted by the evaluation harness.

**Why temperature 0.1 and not 0?** See section 4; the evidence for the exact value is thin and the claim is labelled as
reasoned.

**Why standard library only?** Auditable (no supply chain), portable, trivial to run in CI and on locked-down machines.
The cost is no ANN index and a hand-written parser, both documented.

**What would you do with more time?** A larger and independently written golden set; a faithfulness metric (are all claims
supported by the cited passages?) with an LLM judge; the cross-encoder option; an ANN adapter; a connector for a second
real source to prove that the abstraction holds.

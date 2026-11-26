"""The searchable index: chunks + BM25 + dense vectors, persisted as plain files.

On disk (a directory):  ``manifest.json``  ``chunks.jsonl``  ``vectors.f32``

* Search is exact. At this scale (a few thousand chunks) brute force is optimal: no recall loss and
  no extra service. Swap ``search_dense`` for a vector database when the corpus outgrows ~20k chunks.
* The *scheme* fingerprint covers everything that changes the vectors (embedder, prefixes, chunker
  parameters, tokenizer). When it matches, unchanged chunks (same content-hash id) reuse their
  vectors, so re-ingesting an edited corpus only embeds what changed.
"""
from __future__ import annotations

import heapq
import json
import math
import operator
import sys
from array import array
from datetime import datetime, timezone
from pathlib import Path

from .bm25 import BM25
from .chunking import ChunkerConfig, chunk_corpus
from .config import Settings
from .embeddings import Embedder, normalize
from .models import Chunk, Hit
from .text import TOKENIZER_VERSION, tokenize

FORMAT_VERSION = 1
_DOT = getattr(math, "sumprod", None) or (lambda a, b: sum(map(operator.mul, a, b)))


def embedding_text(chunk: Chunk, max_chars: int) -> str:
    """The breadcrumb is part of the embedded text, so page/section names weigh in the vector."""
    return f"{chunk.path}\n\n{chunk.text}"[:max_chars]


def scheme_fingerprint(cfg: ChunkerConfig, embedder: Embedder) -> str:
    import hashlib

    payload = json.dumps({"embedder": embedder.fingerprint(), "chunker": cfg.fingerprint(),
                          "tokenizer": TOKENIZER_VERSION, "format": FORMAT_VERSION}, sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


class Index:
    def __init__(self, chunks: list[Chunk], vectors: list[array], manifest: dict,
                 k1: float = 1.2, b: float = 0.75) -> None:
        self.chunks, self.vectors, self.manifest = chunks, vectors, manifest
        self._by_id = {c.id: i for i, c in enumerate(chunks)}
        self._tables: dict[str, list[int]] = {}
        for i, c in enumerate(chunks):
            if c.table:
                self._tables.setdefault(c.table["table_id"], []).append(i)
        self.bm25 = BM25([tokenize(f"{c.path} {c.text}") for c in chunks], k1, b)

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, docs, *, chunker_cfg: ChunkerConfig, embedder: Embedder, settings: Settings,
              previous: "Index | None" = None, sources: list[dict] | None = None,
              progress=None) -> "Index":
        chunks = chunk_corpus(docs, chunker_cfg)
        scheme = scheme_fingerprint(chunker_cfg, embedder)
        reusable: dict[str, array] = {}
        if previous is not None and previous.manifest.get("scheme") == scheme:
            reusable = {c.id: previous.vectors[i] for i, c in enumerate(previous.chunks)}
        vectors: list[array | None] = [reusable.get(c.id) for c in chunks]
        todo = [i for i, v in enumerate(vectors) if v is None]
        step = max(1, settings.embed_batch)
        for start in range(0, len(todo), step):
            batch = todo[start:start + step]
            vecs = embedder.embed_documents([embedding_text(chunks[i], settings.embed_max_chars) for i in batch])
            for i, v in zip(batch, vecs):
                vectors[i] = array("f", v)
            if progress:
                progress(min(start + step, len(todo)), len(todo))
        dim = len(vectors[0]) if vectors else 0
        manifest = {
            "format": FORMAT_VERSION, "scheme": scheme, "embedder": embedder.fingerprint(), "dim": dim,
            "chunker": chunker_cfg.fingerprint(), "tokenizer": TOKENIZER_VERSION,
            "n_chunks": len(chunks), "n_tables": len({c.table["table_id"] for c in chunks if c.table}),
            "embedded": len(todo), "reused": len(chunks) - len(todo),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sources": sources or [],
        }
        return cls(chunks, [v for v in vectors if v is not None], manifest, settings.k1, settings.b)

    # ----------------------------------------------------------------- search
    def search_bm25(self, query: str, n: int) -> list[Hit]:
        return [Hit(self.chunks[i], score, "bm25") for i, score in self.bm25.search(tokenize(query), n)]

    def search_dense(self, qvec: list[float], n: int) -> list[Hit]:
        dim = self.manifest.get("dim", 0)
        if self.vectors and len(qvec) != dim:
            raise ValueError(
                f"query vector has {len(qvec)} dimensions but the index was built with {dim} "
                f"({self.manifest.get('embedder')}). Re-ingest or use the same embedding model."
            )
        q = normalize(qvec)
        scores = [_DOT(q, v) for v in self.vectors]
        top = heapq.nlargest(n, range(len(scores)), key=scores.__getitem__)
        return [Hit(self.chunks[i], scores[i], "dense") for i in top]

    def get(self, chunk_id: str) -> Chunk | None:
        i = self._by_id.get(chunk_id)
        return self.chunks[i] if i is not None else None

    def table_ids(self) -> list[str]:
        return list(self._tables)

    def table_chunks(self, table_id: str) -> list[Chunk]:
        return [self.chunks[i] for i in self._tables.get(table_id, [])]

    # ------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "chunks.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_json(), ensure_ascii=False) + "\n")
        flat = array("f")
        for v in self.vectors:
            flat.extend(v)
        with open(d / "vectors.f32", "wb") as f:
            flat.tofile(f)
        manifest = dict(self.manifest, byteorder=sys.byteorder)
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, settings: Settings | None = None) -> "Index":
        d = Path(directory)
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        chunks = [Chunk.from_json(json.loads(line))
                  for line in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        flat = array("f")
        flat.frombytes((d / "vectors.f32").read_bytes())
        if manifest.get("byteorder", sys.byteorder) != sys.byteorder:
            flat.byteswap()
        dim = manifest["dim"]
        vectors = [flat[i * dim:(i + 1) * dim] for i in range(len(chunks))] if dim else []
        s = settings or Settings()
        return cls(chunks, vectors, manifest, s.k1, s.b)

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        import statistics

        sizes = sorted(len(c.text) for c in self.chunks) or [0]
        by_kind: dict[str, int] = {}
        for c in self.chunks:
            by_kind[c.kind] = by_kind.get(c.kind, 0) + 1
        pct = lambda q: sizes[min(len(sizes) - 1, int(len(sizes) * q))]  # noqa: E731
        return {
            "chunks": len(self.chunks), "documents": len({c.doc_id for c in self.chunks}),
            "tables": self.manifest.get("n_tables", 0), "by_kind": by_kind,
            "chars": {"min": sizes[0], "median": int(statistics.median(sizes)), "p90": pct(0.9),
                      "p99": pct(0.99), "max": sizes[-1], "total": sum(sizes)},
            "tiny_chunks_lt_100": sum(1 for s in sizes if s < 100),
            "bm25": {"vocabulary": len(self.bm25.postings), "avg_doc_len": round(self.bm25.avgdl, 1)},
            "dense_mib": round(len(self.vectors) * self.manifest.get("dim", 0) * 4 / 2**20, 2),
            "scheme": self.manifest.get("scheme"), "embedder": self.manifest.get("embedder"),
        }

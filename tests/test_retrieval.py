import tempfile
import unittest
from dataclasses import replace
from unittest import mock

from rowrag.bm25 import BM25
from rowrag.chunking import ChunkerConfig
from rowrag.config import Settings
from rowrag.embeddings import HashingEmbedder, OllamaEmbedder, OpenAIEmbedder, make_embedder
from rowrag.fusion import rrf, union
from rowrag.http import BackendError, HttpError
from rowrag.index import Index
from rowrag.models import SourceDocument
from rowrag.text import tokenize

from .helpers import corpus_docs


class CountingEmbedder(HashingEmbedder):
    def __init__(self, dim=64):
        super().__init__(dim)
        self.embedded = 0

    def embed_documents(self, texts):
        self.embedded += len(texts)
        return super().embed_documents(texts)


def build(docs=None, embedder=None, previous=None):
    return Index.build(docs or corpus_docs(), chunker_cfg=ChunkerConfig(),
                       embedder=embedder or HashingEmbedder(64), settings=Settings(), previous=previous)


class BM25Tests(unittest.TestCase):
    def setUp(self):
        docs = ["gateway timeout seconds", "gateway tls termination", "release notes for gateway"]
        self.bm25 = BM25([d.split() for d in docs])

    def test_rare_term_beats_common_term(self):
        self.assertEqual(self.bm25.search(["gateway", "tls"])[0][0], 1)

    def test_unknown_terms_and_empty_index(self):
        self.assertEqual(self.bm25.search(["zzz"]), [])
        self.assertEqual(BM25([]).search(["a"]), [])

    def test_idf_is_never_negative(self):
        self.assertTrue(all(v >= 0 for v in self.bm25.idf.values()))

    def test_ties_are_deterministic(self):
        hits = BM25([["a"], ["a"], ["a"]]).search(["a"])
        self.assertEqual([i for i, _ in hits], [0, 1, 2])

    def test_limit(self):
        self.assertEqual(len(self.bm25.search(["gateway"], n=2)), 2)


class FusionTests(unittest.TestCase):
    def test_item_in_both_lists_wins(self):
        scores = rrf([["a", "b"], ["c", "b"]])
        self.assertEqual(max(scores, key=scores.get), "b")

    def test_weights(self):
        scores = rrf([["a"], ["b"]], weights=[1.0, 3.0])
        self.assertGreater(scores["b"], scores["a"])

    def test_rrf_can_bury_a_single_list_winner_but_union_keeps_it(self):
        bm25 = ["gold"] + [f"x{i}" for i in range(20)]
        dense = [f"x{i}" for i in range(20)]
        scores = rrf([bm25, dense])
        ranked = sorted(scores, key=scores.get, reverse=True)
        self.assertGreater(ranked.index("gold"), 5, "documents the weakness that motivates the union pool")
        self.assertIn("gold", union(bm25, dense)[:1])

    def test_union_preserves_first_occurrence_order(self):
        self.assertEqual(union(["a", "b"], ["b", "c"], ["a", "d"]), ["a", "b", "c", "d"])


class EmbedderTests(unittest.TestCase):
    def test_hashing_is_deterministic_and_normalized(self):
        e = HashingEmbedder(128)
        a, b = e.embed_query("max connections"), e.embed_query("max connections")
        self.assertEqual(a, b)
        self.assertAlmostEqual(sum(x * x for x in a), 1.0, places=6)

    def test_hashing_prefers_lexical_overlap(self):
        e = HashingEmbedder(256)
        q = e.embed_query("maximum connections limit")
        close, far = e.embed_documents(["connections limit maximum per gateway", "tls certificate rotation"])
        dot = lambda x, y: sum(i * j for i, j in zip(x, y))  # noqa: E731
        self.assertGreater(dot(q, close), dot(q, far))

    def test_ollama_batches_prefixes_and_normalizes(self):
        calls = []

        def fake_post(url, payload, **kw):
            calls.append((url, payload))
            return {"embeddings": [[3.0, 4.0] for _ in payload["input"]]}

        emb = OllamaEmbedder("http://h:1/", "nomic", "search_document: ", "search_query: ", batch=2)
        with mock.patch("rowrag.embeddings.post_json", fake_post):
            vecs = emb.embed_documents(["a", "b", "c", "d", "e"])
            q = emb.embed_query("hola")
        self.assertEqual(len(vecs), 5)
        self.assertEqual(vecs[0], [0.6, 0.8])
        self.assertEqual([len(p["input"]) for _, p in calls[:3]], [2, 2, 1])
        self.assertEqual(calls[0][0], "http://h:1/api/embed")
        self.assertEqual(calls[0][1]["input"][0], "search_document: a")
        self.assertTrue(calls[0][1]["truncate"])
        self.assertEqual({p["options"]["num_ctx"] for _, p in calls}, {8192}, "one num_ctx: no model reloads")
        self.assertEqual(calls[3][1]["input"], ["search_query: hola"])
        self.assertEqual(q, [0.6, 0.8])

    def test_ollama_errors_say_how_to_fix_them(self):
        emb = OllamaEmbedder("http://h:1", "nomic-embed-text")
        with mock.patch("rowrag.embeddings.post_json", mock.Mock(side_effect=HttpError(404, "u", "missing"))):
            with self.assertRaisesRegex(BackendError, "ollama pull nomic-embed-text"):
                emb.embed_query("q")
        with mock.patch("rowrag.embeddings.post_json", mock.Mock(side_effect=HttpError(0, "u", "refused"))):
            with self.assertRaisesRegex(BackendError, "ollama serve"):
                emb.embed_documents(["a"])

    def test_openai_reorders_by_index(self):
        def fake_post(url, payload, **kw):
            return {"data": [{"index": 1, "embedding": [0.0, 2.0]}, {"index": 0, "embedding": [2.0, 0.0]}]}

        emb = OpenAIEmbedder("http://x/v1", "k", "m")
        with mock.patch("rowrag.embeddings.post_json", fake_post):
            self.assertEqual(emb.embed_documents(["a", "b"]), [[1.0, 0.0], [0.0, 1.0]])

    def test_factory(self):
        self.assertIsInstance(make_embedder(Settings(embed_backend="hashing")), HashingEmbedder)
        with self.assertRaises(ValueError):
            make_embedder(Settings(embed_backend="nope"))
        with self.assertRaises(ValueError):
            make_embedder(Settings(embed_backend="openai", openai_base_url=""))


class IndexTests(unittest.TestCase):
    def test_bm25_finds_the_table_with_the_option(self):
        idx = build()
        top = idx.search_bm25("max_connections default", 3)[0].chunk
        self.assertEqual(top.kind, "table")
        self.assertIn("max_connections", top.text)

    def test_dense_search_returns_scored_hits(self):
        idx = build()
        emb = HashingEmbedder(64)
        hits = idx.search_dense(emb.embed_query("install on linux curl"), 3)
        self.assertEqual(len(hits), 3)
        self.assertGreaterEqual(hits[0].score, hits[1].score)
        self.assertIn("install", hits[0].chunk.path.lower())

    def test_table_siblings_are_retrievable_by_table_id(self):
        idx = build()
        table_chunk = next(c for c in idx.chunks if c.table and "Version" in c.table["columns"])
        siblings = idx.table_chunks(table_chunk.table["table_id"])
        self.assertGreaterEqual(len(siblings), 1)
        self.assertTrue(all(s.table["table_id"] == table_chunk.table["table_id"] for s in siblings))

    def test_save_load_roundtrip(self):
        idx = build()
        with tempfile.TemporaryDirectory() as d:
            idx.save(d)
            loaded = Index.load(d)
        self.assertEqual([c.id for c in loaded.chunks], [c.id for c in idx.chunks])
        self.assertEqual(loaded.manifest["scheme"], idx.manifest["scheme"])
        q = HashingEmbedder(64).embed_query("rate limiting")
        a, b = idx.search_dense(q, 5), loaded.search_dense(q, 5)
        self.assertEqual([h.chunk.id for h in a], [h.chunk.id for h in b])
        self.assertEqual([h.chunk.id for h in idx.search_bm25("rate limiting", 5)],
                         [h.chunk.id for h in loaded.search_bm25("rate limiting", 5)])

    def test_incremental_rebuild_embeds_only_changed_chunks(self):
        first = CountingEmbedder()
        idx = build(embedder=first)
        total = first.embedded
        self.assertEqual(total, len(idx.chunks))

        docs = corpus_docs()
        edited = replace(docs[0], body=docs[0].body.replace("Remove the binary.", "Delete the binary and the config."))
        second = CountingEmbedder()
        idx2 = build([edited] + docs[1:], embedder=second, previous=idx)
        self.assertEqual(second.embedded, 1)
        self.assertEqual(idx2.manifest["reused"], len(idx2.chunks) - 1)

    def test_scheme_change_forces_full_reembedding(self):
        idx = build(embedder=CountingEmbedder(64))
        other = CountingEmbedder(32)
        idx2 = build(embedder=other, previous=idx)
        self.assertEqual(other.embedded, len(idx2.chunks))
        self.assertNotEqual(idx.manifest["scheme"], idx2.manifest["scheme"])

    def test_chunker_change_changes_scheme(self):
        a = Index.build(corpus_docs(), chunker_cfg=ChunkerConfig(prose_max_chars=2400),
                        embedder=HashingEmbedder(64), settings=Settings())
        b = Index.build(corpus_docs(), chunker_cfg=ChunkerConfig(prose_max_chars=1200),
                        embedder=HashingEmbedder(64), settings=Settings())
        self.assertNotEqual(a.manifest["scheme"], b.manifest["scheme"])

    def test_stats(self):
        st = build().stats()
        self.assertEqual(st["chunks"], len(build().chunks))
        self.assertIn("table", st["by_kind"])
        self.assertGreater(st["bm25"]["vocabulary"], 10)

    def test_empty_corpus(self):
        idx = Index.build([], chunker_cfg=ChunkerConfig(), embedder=HashingEmbedder(8), settings=Settings())
        self.assertEqual(idx.search_bm25("x", 3), [])
        self.assertEqual(idx.search_dense([0.0] * 8, 3), [])

    def test_unicode_query_matches_accentless_text(self):
        doc = SourceDocument("a.md", "A", "u", "# Configuración\n\nLa configuración del gateway se guarda en disco.\n",
                             ("x",))
        idx = build([doc])
        self.assertTrue(idx.search_bm25("configuracion", 1))
        self.assertEqual(tokenize("Configuración"), tokenize("configuracion"))


if __name__ == "__main__":
    unittest.main()

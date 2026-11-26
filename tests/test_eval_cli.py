import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from rowrag.chunking import ChunkerConfig
from rowrag.cli import main
from rowrag.config import Settings
from rowrag.embeddings import HashingEmbedder
from rowrag.evalkit import (answer_is_correct, first_relevant_rank, format_report, is_relevant, load_golden,
                            run_eval)
from rowrag.index import Index
from rowrag.llm import ExtractiveLLM
from rowrag.models import Chunk
from rowrag.pipeline import Pipeline

from .helpers import FIX, corpus_docs

GOLDEN = [
    {"id": "f1", "question": "What is the default value of max_connections?", "type": "lookup", "lang": "en",
     "expect_source": ["config.md"], "expect_text": ["max_connections"], "expect_answer": ["1024"]},
    {"id": "f2", "question": "How do I install it on Linux?", "type": "howto", "lang": "en",
     "expect_source": ["install.md"], "expect_text": ["install.sh"], "expect_answer": ["install.sh"]},
    {"id": "f3", "question": "¿Qué versión añadió limitación de tasa?", "question_en": "Which version added rate limiting?",
     "type": "latest", "lang": "es", "expect_source": ["releases.md"], "expect_text": ["rate limiting"]},
    {"id": "f4", "question": "How do I bake sourdough bread?", "type": "negative", "lang": "en", "answerable": False},
]


def chunk(doc_id, text, path="p"):
    return Chunk(id="x", doc_id=doc_id, title="t", url="u", path=path, kind="prose", text=text)


def write_golden(directory, items=GOLDEN):
    path = Path(directory) / "golden.jsonl"
    path.write_text("# comment\n" + "\n".join(json.dumps(i, ensure_ascii=False) for i in items) + "\n", encoding="utf-8")
    return path


class GoldenTests(unittest.TestCase):
    def test_load_and_validate(self):
        with tempfile.TemporaryDirectory() as d:
            items = load_golden(write_golden(d))
            self.assertEqual([i["id"] for i in items], ["f1", "f2", "f3", "f4"])
            self.assertTrue(items[0]["answerable"])
            bad = Path(d) / "bad.jsonl"
            for content, message in (("{nope}\n", "invalid JSON"),
                                     ('{"id": "a"}\n', "missing 'question'"),
                                     ('{"id": "a", "question": "q"}\n', "expect_source"),
                                     ('{"id": "a", "question": "q", "answerable": false}\n'
                                      '{"id": "a", "question": "q", "answerable": false}\n', "duplicate")):
                bad.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_golden(bad)

    def test_relevance_needs_the_right_document_and_text(self):
        item = {"expect_source": ["docs/faq"], "expect_text": ["num_ctx", "context length"]}
        self.assertTrue(is_relevant(chunk("docs/faq.mdx", "Set NUM_CTX to 4096"), item))
        self.assertTrue(is_relevant(chunk("docs/faq.mdx", "x", path="FAQ > Context Length"), item))
        self.assertFalse(is_relevant(chunk("docs/faq.mdx", "unrelated"), item))
        self.assertFalse(is_relevant(chunk("docs/other.mdx", "num_ctx"), item))
        self.assertTrue(is_relevant(chunk("docs/faq.mdx", "anything"), {"expect_source": ["faq"]}))
        chunks = [chunk("a", "x"), chunk("docs/faq.mdx", "num_ctx")]
        self.assertEqual(first_relevant_rank(chunks, item), 2)
        self.assertIsNone(first_relevant_rank(chunks[:1], item))

    def test_answer_matching_supports_alternatives_and_ignores_accents(self):
        item = {"expect_answer": ["2048|2k", "tokens"]}
        self.assertTrue(answer_is_correct("The default is 2k Tokens [1].", item))
        self.assertFalse(answer_is_correct("The default is 2048.", item))
        self.assertTrue(answer_is_correct("Versión 1.2", {"expect_answer": ["version 1.2"]}))


def make_pipeline():
    emb = HashingEmbedder(256)
    s = Settings(llm_backend="extractive", embed_backend="hashing")
    index = Index.build(corpus_docs(), chunker_cfg=ChunkerConfig(), embedder=emb, settings=s)
    return Pipeline(index, ExtractiveLLM(), emb, s)


class RunEvalTests(unittest.TestCase):
    def test_retrieval_metrics_for_llm_free_modes(self):
        report = run_eval(make_pipeline(), [i | {"answerable": i.get("answerable", True)} for i in GOLDEN],
                          modes=["bm25", "dense", "rrf"])
        self.assertEqual(set(report["modes"]), {"bm25", "dense", "rrf"})
        bm25 = report["modes"]["bm25"]
        self.assertEqual(bm25["items"], 4)
        self.assertEqual(bm25["errors"], 0)
        self.assertGreaterEqual(bm25["hit@10"], 0.99)
        self.assertGreater(bm25["mrr"], 0.5)
        self.assertIn("lookup", bm25["by_type"])
        spanish = next(i for i in report["items"] if i["id"] == "f3" and i["mode"] == "bm25")
        self.assertIsNotNone(spanish["rank"], "baselines receive question_en, they cannot translate")

    def test_answer_metrics_with_the_extractive_backend(self):
        items = [dict(i, answerable=i.get("answerable", True)) for i in GOLDEN if i["id"] in ("f1", "f2", "f4")]
        report = run_eval(make_pipeline(), items, modes=["union"], answers=True)
        union = report["modes"]["union"]
        self.assertEqual(union["accuracy"], 1.0)
        self.assertEqual(union["abstain_ok"], 1.0)
        self.assertEqual(union["false_abstain"], 0.0)
        self.assertEqual(union["cited"], 1.0)
        self.assertIn("pool", union["stage_ms"])

    def test_one_failing_item_does_not_abort_the_run(self):
        pipe = make_pipeline()
        original = pipe.retrieve

        def flaky(question, **kw):
            if "install" in question:
                raise RuntimeError("boom")
            return original(question, **kw)

        pipe.retrieve = flaky
        report = run_eval(pipe, [dict(i, answerable=i.get("answerable", True)) for i in GOLDEN], modes=["bm25"])
        self.assertEqual(report["modes"]["bm25"]["errors"], 1)
        failed = [i for i in report["items"] if i["error"]]
        self.assertEqual(failed[0]["id"], "f2")
        self.assertIn("RuntimeError: boom", failed[0]["error"])

    def test_unknown_mode_and_report_formatting(self):
        pipe = make_pipeline()
        with self.assertRaises(ValueError):
            run_eval(pipe, [], modes=["nope"])
        items = [dict(i, answerable=i.get("answerable", True)) for i in GOLDEN]
        text = format_report(run_eval(pipe, items, modes=["bm25", "rrf"]))
        for needle in ("hit@1", "mrr", "bm25", "rrf", "hit@5 by question type", "lookup"):
            self.assertIn(needle, text)


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def test_ingest_ask_retrieve_stats_eval_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            idx = str(Path(tmp) / "index")
            offline = ["--env", str(Path(tmp) / "none.env"), "--index", idx,
                       "--llm-backend", "extractive", "--embed-backend", "hashing"]

            code, out, _ = run_cli("ingest", "local", str(FIX), *offline)
            self.assertEqual(code, 0)
            self.assertIn("Ingested 6 documents", out)
            self.assertIn("reused 0", out)

            code, out, _ = run_cli("ingest", "local", str(FIX), *offline)  # unchanged corpus: everything reused
            self.assertIn("Embedded 0 chunks", out)

            code, out, err = run_cli("ask", "What is the default of max_connections?", *offline, "--trace")
            self.assertEqual(code, 0)
            self.assertIn("1024", out)
            self.assertIn("Sources:", out)
            self.assertIn("generate", err)

            code, out, _ = run_cli("ask", "How do I bake sourdough bread?", *offline, "--json")
            data = json.loads(out)
            self.assertTrue(data["abstained"])
            self.assertEqual(data["sources"], [])

            code, out, _ = run_cli("retrieve", "max_connections", *offline, "--mode", "bm25", "-k", "3")
            self.assertEqual(code, 0)
            self.assertIn("table", out)

            code, out, _ = run_cli("stats", *offline)
            self.assertEqual(json.loads(out)["stats"]["documents"], 6)

            golden = write_golden(tmp)
            report = Path(tmp) / "report.json"
            code, out, _ = run_cli("eval", *offline, "--golden", str(golden), "--modes", "bm25,rrf", "--out", str(report))
            self.assertEqual(code, 0)
            self.assertIn("hit@5", out)
            self.assertEqual(len(json.loads(report.read_text(encoding="utf-8"))["items"]), 8)

    def test_the_index_remembers_its_embedder(self):
        with tempfile.TemporaryDirectory() as tmp:
            idx = str(Path(tmp) / "index")
            common = ["--env", str(Path(tmp) / "none.env"), "--index", idx]
            run_cli("ingest", "local", str(FIX), *common, "--embed-backend", "hashing", "--llm-backend", "extractive")
            # no --embed-backend here: the default would be ollama, but the manifest says hashing
            code, out, err = run_cli("ask", "max_connections default", *common, "--llm-backend", "extractive")
            self.assertEqual(code, 0, err)
            self.assertNotIn("embedder", err)

    def test_friendly_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = run_cli("ask", "q", "--env", "x.env", "--index", str(Path(tmp) / "missing"))
            self.assertEqual(code, 1)
            self.assertIn("rowrag ingest", err)
            code, _, err = run_cli("ingest", "github", "--repo", "not-a-repo", "--env", "x.env")
            self.assertEqual(code, 1)
            self.assertIn("owner/name", err)
            empty = Path(tmp) / "empty"
            empty.mkdir()
            code, _, err = run_cli("ingest", "local", str(empty), "--env", "x.env", "--embed-backend", "hashing",
                                   "--index", str(Path(tmp) / "idx"))
            self.assertEqual(code, 1)
            self.assertIn("no documents", err)

    def test_doctor_passes_offline(self):
        code, out, _ = run_cli("doctor", "--env", "x.env", "--llm-backend", "extractive", "--embed-backend", "hashing")
        self.assertEqual(code, 0)
        self.assertIn("[ok] embedding call", out)


if __name__ == "__main__":
    unittest.main()

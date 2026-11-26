import json
import re
import unittest

from rowrag.chunking import ChunkerConfig
from rowrag.config import Settings
from rowrag.embeddings import HashingEmbedder
from rowrag.index import Index
from rowrag.llm import BackendError, ScriptedLLM
from rowrag.pipeline import MODES, Pipeline
from rowrag.prompts import NO_ANSWER, abstention

from .helpers import corpus_docs

EMB = HashingEmbedder(256)


def rerank_reply(messages):
    """Behave like a competent reranker: passages mentioning max_connections first."""
    body = messages[-1]["content"].split("Passages:\n", 1)[1]
    rows = re.findall(r"^\[(\d+)\] (.*)$", body, re.M)
    first = [int(i) for i, t in rows if "max_connections" in t]
    rest = [int(i) for i, t in rows if "max_connections" not in t]
    return json.dumps({"ranking": (first + rest)[:10]})


def plan_reply(messages):
    options = re.search(r"id: (\S+)\n  caption: [^\n]*\n  columns: Option,", messages[-1]["content"])
    return json.dumps({"table": options.group(1) if options else None, "op": "lookup",
                       "filters": [{"column": "Option", "value": "max_connections"}]})


def script(**overrides):
    base = {"expand": json.dumps({"queries": ["maximum concurrent connections", "connection limit default"]}),
            "rerank": rerank_reply, "tableqa": plan_reply, "answer": "The default is 1024 [1]."}
    base.update(overrides)
    return base


def make(script_, *, settings=None, docs=None, embedder=None, llm_cls=ScriptedLLM):
    s = settings or Settings()
    emb = embedder or EMB
    index = Index.build(docs if docs is not None else corpus_docs(), chunker_cfg=ChunkerConfig(),
                        embedder=EMB, settings=s)
    llm = llm_cls(script_)
    return Pipeline(index, llm, emb, s), llm


class Chunky(ScriptedLLM):
    """Streams the scripted answer in 3-character pieces."""

    def complete(self, messages, *, task="answer", on_token=None, **kw):
        out = super().complete(messages, task=task, on_token=None, **kw)
        if on_token:
            for i in range(0, len(out.text), 3):
                on_token(out.text[i:i + 3])
        return out


Q = "What is the default value of max_connections?"


class RetrievalModeTests(unittest.TestCase):
    def test_baseline_modes_never_call_the_llm(self):
        p, llm = make({})
        for mode in ("bm25", "dense", "rrf"):
            r = p.retrieve(Q, mode=mode)
            self.assertTrue(r.hits, mode)
        self.assertEqual(llm.calls, [])
        self.assertEqual(p.retrieve(Q, mode="bm25").hits[0].chunk.kind, "table")

    def test_pipeline_stages_per_mode(self):
        p, llm = make(script())
        self.assertEqual([s.name for s in p.retrieve(Q, mode="union").stages], ["expand", "pool"])
        self.assertEqual([s.name for s in p.retrieve(Q, mode="rerank").stages], ["expand", "pool", "rerank"])
        self.assertEqual([s.name for s in p.retrieve(Q, mode="full").stages], ["expand", "pool", "rerank", "table"])

    def test_pool_is_capped_and_interleaved(self):
        p, _ = make(script(expand=json.dumps({"queries": ["a b c", "d e f", "g h i"]})), settings=Settings(pool_max=8))
        r = p.retrieve(Q, mode="union")
        self.assertLessEqual(len(r.hits), 8)
        self.assertEqual(len({h.chunk.id for h in r.hits}), len(r.hits))
        self.assertTrue(any("bm25" in h.source for h in r.hits) and any("dense" in h.source for h in r.hits))

    def test_validation(self):
        p, _ = make({})
        with self.assertRaises(ValueError):
            p.retrieve(Q, mode="magic")
        with self.assertRaises(ValueError):
            p.retrieve("   ")
        self.assertEqual(set(MODES), {"bm25", "dense", "rrf", "union", "rerank", "full"})


class AskTests(unittest.TestCase):
    def test_full_path_english(self):
        p, llm = make(script())
        ans = p.ask(Q)
        self.assertEqual(llm.tasks(), ["expand", "rerank", "tableqa", "answer"])
        self.assertFalse(ans.abstained)
        self.assertEqual(ans.text, "The default is 1024 [1].")
        self.assertEqual(ans.passages[0].origin, "table")
        self.assertIn("1024", ans.passages[0].text)
        self.assertEqual([s.n for s in ans.sources], [1])
        self.assertTrue(ans.sources[0].cited)
        gen = llm.calls[-1]
        self.assertEqual((gen["temperature"], gen["seed"], gen["max_tokens"]), (0.1, 7, 700))
        self.assertIn("Table lookup", gen["messages"][-1]["content"])
        self.assertEqual([s.name for s in ans.stages][-1], "generate")

    def test_spanish_question_is_translated_and_answered_in_spanish(self):
        p, llm = make(script(translate="What is the default value of max_connections?"))
        ans = p.ask("¿Cuál es el valor por defecto de max_connections?")
        self.assertEqual(ans.lang, "es")
        self.assertEqual(llm.tasks()[0], "translate")
        self.assertIn("bm25:orig", ans.retrieval.stages[2].info["lists"])
        self.assertEqual(ans.retrieval.search_query, "What is the default value of max_connections?")
        system = llm.calls[-1]["messages"][0]["content"]
        user = llm.calls[-1]["messages"][-1]["content"]
        self.assertIn("Write the answer in Spanish.", system)
        self.assertTrue(user.endswith("¿Cuál es el valor por defecto de max_connections?"))

    def test_abstention_is_localized_and_has_no_sources(self):
        p, _ = make(script(answer=NO_ANSWER, translate="What is the colour of the sky?"))
        ans = p.ask("¿De qué color es el cielo en el gateway?")
        self.assertTrue(ans.abstained)
        self.assertEqual(ans.text, abstention("es"))
        self.assertEqual(ans.sources, [])

    def test_invalid_citations_are_reported_not_trusted(self):
        p, _ = make(script(answer="It is 1024 [1] and also [99]."))
        ans = p.ask(Q)
        self.assertEqual([s.n for s in ans.sources], [1])
        self.assertTrue(any("[99]" in w for w in ans.warnings))

    def test_citations_inside_code_fences_are_not_citations(self):
        p, _ = make(script(answer="Use:\n```\nx[2]\n```\nDefault 1024 [1]."))
        ans = p.ask(Q)
        self.assertEqual([s.n for s in ans.sources], [1])

    def test_uncited_answer_still_lists_top_passages_as_consulted(self):
        p, _ = make(script(answer="It is 1024."))
        ans = p.ask(Q)
        self.assertEqual(len(ans.sources), 3)
        self.assertFalse(any(s.cited for s in ans.sources))

    def test_every_pre_generation_stage_is_fail_open(self):
        boom = BackendError("model server down")
        p, llm = make({"expand": boom, "rerank": boom, "tableqa": boom, "translate": boom,
                       "answer": "The default is 1024 [2]."})
        ans = p.ask("¿Cuál es el valor por defecto de max_connections?")
        status = {s.name: s.status for s in ans.stages}
        self.assertEqual(status["translate"], "failed")
        self.assertEqual(status["expand"], "failed")
        self.assertEqual(status["rerank"], "fallback")
        self.assertEqual(status["table"], "skipped")
        self.assertEqual(status["generate"], "ok")
        self.assertTrue(ans.passages, "hybrid retrieval alone still produced context")

    def test_the_generation_stage_is_not_swallowed(self):
        p, _ = make(script(answer=BackendError("down")))
        with self.assertRaises(BackendError):
            p.ask(Q)

    def test_dense_failure_degrades_to_lexical_and_says_so(self):
        class Down(HashingEmbedder):
            def embed_query(self, text):
                raise RuntimeError("embedding server down")

        p, _ = make(script(), embedder=Down(256))
        r = p.retrieve(Q, mode="union")
        pool = next(s for s in r.stages if s.name == "pool")
        self.assertEqual(pool.status, "fallback")
        self.assertIn("embedding server down", pool.info["dense_failures"][0])
        self.assertTrue(r.hits)

    def test_embedder_mismatch_is_flagged_and_does_not_crash(self):
        p, _ = make(script(), embedder=HashingEmbedder(128))
        self.assertTrue(any("hashing:256" in w for w in p.warnings))
        r = p.retrieve(Q, mode="union")
        pool = next(s for s in r.stages if s.name == "pool")
        self.assertIn("dimensions", pool.info["dense_failures"][0])

    def test_empty_index_abstains_without_calling_the_generator(self):
        p, llm = make(script(), docs=[])
        ans = p.ask(Q)
        self.assertTrue(ans.abstained)
        self.assertNotIn("answer", llm.tasks())

    def test_follow_up_questions_are_condensed_with_history(self):
        p, llm = make(script(condense="What is the default value of max_connections?"))
        ans = p.ask("And its default?", history=[("What is max_connections?", "It limits connections.")])
        self.assertEqual(llm.tasks()[0], "condense")
        self.assertEqual(ans.retrieval.question, "What is the default value of max_connections?")
        self.assertEqual(ans.passages[0].origin, "table")

    def test_context_budget_drops_the_lowest_ranked_passages(self):
        p, _ = make(script(), settings=Settings(context_max_chars=500))
        ans = p.ask(Q)
        self.assertTrue(any("dropped" in w for w in ans.warnings))
        self.assertLessEqual(sum(len(x.text) for x in ans.passages[1:]), 500 + 1)

    def test_baseline_mode_answers_with_plain_retrieval(self):
        p, llm = make({"answer": "1024 [1]"})
        ans = p.ask(Q, mode="bm25")
        self.assertEqual(llm.tasks(), ["answer"])
        self.assertTrue(ans.passages)
        self.assertNotEqual(ans.passages[0].origin, "table")


class StreamingTests(unittest.TestCase):
    def test_sentinel_is_never_streamed(self):
        p, _ = make(script(answer=NO_ANSWER), llm_cls=Chunky)
        got = []
        ans = p.ask(Q, on_token=got.append)
        self.assertTrue(ans.abstained)
        self.assertEqual("".join(got), "")

    def test_normal_answers_are_streamed_in_full(self):
        p, _ = make(script(answer="[1] says the default is 1024 [1]."), llm_cls=Chunky)
        got = []
        ans = p.ask(Q, on_token=got.append)
        self.assertEqual("".join(got), "[1] says the default is 1024 [1].")
        self.assertGreater(len(got), 1)
        self.assertFalse(ans.abstained)


if __name__ == "__main__":
    unittest.main()

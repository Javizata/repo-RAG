import json
import re
import unittest

from rowrag.llm import BackendError, ScriptedLLM
from rowrag.models import Chunk, Hit
from rowrag.rerank import boost_entities, fit_budget, question_entities, rerank


def hit(i, text, path="doc > sec"):
    return Hit(Chunk(id=f"c{i}", doc_id="d", title="D", url="u", path=path, kind="prose", text=text))


class EntityTests(unittest.TestCase):
    def test_identifiers_and_acronyms_only(self):
        q = ("What is the default of num_ctx in Ollama on macOS with --verbose and OLLAMA_HOST, "
             "see modelfile.mdx, e.g. v0.5.0 or `keep_alive` for the GPU?")
        found = question_entities(q)
        for expected in ("num_ctx", "macos", "--verbose", "ollama_host", "modelfile.mdx", "v0.5.0", "keep_alive", "gpu"):
            self.assertIn(expected, found)
        for noise in ("ollama", "what", "the", "e.g", "default"):
            self.assertNotIn(noise, found)

    def test_plain_question_has_no_entities(self):
        self.assertEqual(question_entities("How do I install it on Linux?"), [])


class BoostTests(unittest.TestCase):
    def hits(self):
        return [hit(i, "generic text about gateways") for i in range(6)] + [hit(6, "the num_ctx option sets it")]

    def test_hit_with_the_identifier_is_lifted_and_order_is_otherwise_preserved(self):
        out, moved = boost_entities(self.hits(), ["num_ctx"], max_group=3)
        self.assertEqual([h.chunk.id for h in out], ["c6", "c0", "c1", "c2", "c3", "c4", "c5"])
        self.assertGreaterEqual(moved, 1)

    def test_ubiquitous_identifier_is_ignored(self):
        hits = [hit(i, "ollama is here") for i in range(5)] + [hit(5, "other")]
        out, moved = boost_entities(hits, ["ollama"], max_group=3)
        self.assertEqual(out, hits)
        self.assertEqual(moved, 0)

    def test_group_larger_than_limit_is_not_boosted(self):
        hits = [hit(i, "mentions num_ctx") for i in range(4)] + [hit(i + 4, "nope") for i in range(6)]
        self.assertEqual(boost_entities(hits, ["num_ctx"], max_group=3)[0], hits)

    def test_prefers_hits_matching_more_identifiers(self):
        hits = [hit(0, "x"), hit(1, "has num_ctx only"), hit(2, "num_ctx and keep_alive both"), hit(3, "y"), hit(4, "z")]
        out, _ = boost_entities(hits, ["num_ctx", "keep_alive"], max_group=3)
        self.assertEqual(out[0].chunk.id, "c2")


class BudgetTests(unittest.TestCase):
    def test_default_pool_fits_an_8k_window_untouched(self):
        self.assertEqual(fit_budget(40, 400, num_ctx=8192, reserve_tokens=160), (40, 400))

    def test_small_windows_shrink_snippets_before_dropping_candidates(self):
        n, chars = fit_budget(40, 400, num_ctx=4096, reserve_tokens=160)
        self.assertEqual(n, 40)
        self.assertLess(chars, 400)
        self.assertGreaterEqual(chars, 150)

    def test_tiny_windows_drop_the_tail(self):
        n, chars = fit_budget(40, 400, num_ctx=1500, reserve_tokens=160)
        self.assertEqual(chars, 150)
        self.assertLess(n, 40)


def ranking_for(*numbers):
    return json.dumps({"ranking": list(numbers)})


class RerankTests(unittest.TestCase):
    def setUp(self):
        self.hits = [hit(i, f"passage number {i}") for i in range(6)]

    def run_rerank(self, reply, question="which passage?", hits=None):
        llm = ScriptedLLM({"rerank": reply})
        res = rerank(llm, question, hits or self.hits, keep=3, snippet_chars=80, num_ctx=8192, max_group=3)
        return res, llm

    def test_llm_order_first_then_the_rest_in_original_order(self):
        res, llm = self.run_rerank(ranking_for(5, 2))
        self.assertTrue(res.ok)
        self.assertEqual([h.chunk.id for h in res.hits], ["c4", "c1", "c0", "c2", "c3", "c5"])
        self.assertEqual(len(res.hits), 6, "nothing is ever dropped")
        call = llm.calls[0]
        self.assertTrue(call["json_mode"])
        self.assertEqual(call["temperature"], 0.0)
        self.assertIn("[1] doc > sec :: passage number 0", call["messages"][-1]["content"])

    def test_invalid_and_duplicate_ids_are_ignored(self):
        res, _ = self.run_rerank(ranking_for(3, 3, 99, "x", 0, -1, 1))
        self.assertEqual([h.chunk.id for h in res.hits][:2], ["c2", "c0"])
        self.assertEqual(res.ranked, 2)

    def test_failures_keep_the_retrieval_order(self):
        for reply in ("not json", ranking_for(), '{"ranking": "none"}', BackendError("down")):
            res, _ = self.run_rerank(reply)
            self.assertFalse(res.ok)
            self.assertEqual([h.chunk.id for h in res.hits], [h.chunk.id for h in self.hits])
            self.assertTrue(res.note)

    def test_identifier_boost_applies_even_when_the_llm_fails(self):
        hits = [hit(i, "filler") for i in range(5)] + [hit(5, "set num_ctx here")]
        res, _ = self.run_rerank(BackendError("down"), question="what is num_ctx?", hits=hits)
        self.assertEqual(res.hits[0].chunk.id, "c5")
        self.assertEqual(res.entities, ["num_ctx"])

    def test_single_candidate_needs_no_llm(self):
        llm = ScriptedLLM({})
        res = rerank(llm, "q", self.hits[:1], keep=3, snippet_chars=80, num_ctx=8192, max_group=3)
        self.assertFalse(res.ok)
        self.assertEqual(llm.calls, [])

    def test_snippets_are_budgeted_to_the_window(self):
        hits = [hit(i, "word " * 400) for i in range(40)]
        llm = ScriptedLLM({"rerank": ranking_for(1)})
        rerank(llm, "q", hits, keep=3, snippet_chars=400, num_ctx=2000, max_group=3)
        prompt = llm.calls[0]["messages"][-1]["content"]
        self.assertLess(len(prompt), (2000 - 160 - 350) * 3)
        listed = re.findall(r"^\[(\d+)\]", prompt, re.M)
        self.assertLess(len(listed), 40)


if __name__ == "__main__":
    unittest.main()

import json
import unittest

from rowrag.chunking import ChunkerConfig
from rowrag.config import Settings
from rowrag.embeddings import HashingEmbedder
from rowrag.index import Index
from rowrag.llm import BackendError, ScriptedLLM
from rowrag.models import Hit
from rowrag.tableqa import (TableStore, TableView, answer_from_tables, column_kind, execute_plan, match_rows,
                            pick_sort_column, render_result, sort_key)

from .helpers import corpus_docs


def build_index():
    return Index.build(corpus_docs(), chunker_cfg=ChunkerConfig(), embedder=HashingEmbedder(64), settings=Settings())


def releases_view(rows):
    return TableView("t#1", "Releases", ["Version", "Date", "Pre-release"],
                     [{"_row": i, "Version": v, "Date": d, "Pre-release": p} for i, (v, d, p) in enumerate(rows, 1)],
                     "repo > Releases", "https://example.com/releases")


class SortKeyTests(unittest.TestCase):
    def test_versions_compare_numerically_not_lexically(self):
        k = lambda v: sort_key(v, "version")  # noqa: E731
        self.assertGreater(k("v1.10.0"), k("v1.9.0"))
        self.assertGreater(k("1.10"), k("1.9.9"))
        self.assertGreater(k("v2.0.0"), k("v2.0.0-rc1"), "a release outranks its own pre-release")
        self.assertGreater(k("v2.0.0-rc.10"), k("v2.0.0-rc.2"))
        self.assertGreater(k("v2.0.0-rc1"), k("v1.99.0"))
        self.assertIsNone(k("kernel 5.4"))
        self.assertIsNone(k("12"))

    def test_dates_and_numbers(self):
        self.assertGreater(sort_key("2025-02-01", "date"), sort_key("2024-12-31", "date"))
        self.assertGreater(sort_key("2025-02-01T10:30:00Z", "date"), sort_key("2025-02-01", "date"))
        self.assertIsNone(sort_key("yesterday", "date"))
        self.assertGreater(sort_key("1024", "number"), sort_key("30", "number"))
        self.assertEqual(sort_key("1,5", "number"), (1.5,))

    def test_column_kind(self):
        self.assertEqual(column_kind(["2024-01-01", "2024-02-01", ""]), "date")
        self.assertEqual(column_kind(["v1.0.0", "v1.1.0", "n/a", "v1.2.0", "v1.3.0", "v1.4.0"]), "version")
        self.assertEqual(column_kind(["10", "20"]), "number")
        self.assertIsNone(column_kind(["a", "b"]))
        self.assertIsNone(column_kind(["", ""]))


class MatchTests(unittest.TestCase):
    ROWS = [{"Name": "num_ctx"}, {"Name": "num_predict"}, {"Name": "Flash Attention"}, {"Name": "OLLAMA_HOST"}]

    def match(self, value, column="Name"):
        rows, level = match_rows(self.ROWS, column, value, ["Name"])
        return [r["Name"] for r in rows], level

    def test_progressive_levels(self):
        self.assertEqual(self.match("`NUM_CTX`"), (["num_ctx"], "exact"))
        self.assertEqual(self.match("attention flash"), (["Flash Attention"], "tokens"))
        self.assertEqual(self.match("flash"), (["Flash Attention"], "substring"))
        self.assertEqual(self.match("nothing here"), ([], "none"))

    def test_unknown_column_searches_every_column(self):
        self.assertEqual(self.match("num_ctx", column=None)[0], ["num_ctx"])


class ExecutePlanTests(unittest.TestCase):
    def setUp(self):
        self.store = TableStore.from_index(build_index())
        self.releases = next(v for v in self.store.tables.values() if "Version" in v.columns)
        self.options = next(v for v in self.store.tables.values() if "Option" in v.columns)

    def test_store_merges_rows_in_original_order(self):
        self.assertEqual([r["_row"] for r in self.releases.rows], list(range(1, 8)))

    def test_latest_is_semantic_even_when_the_table_is_unordered(self):
        plan = {"op": "last", "sort_by": "Version", "filters": [{"column": "Version", "value": "v1."}]}
        res = execute_plan(self.releases, plan, "latest 1.x release?")
        self.assertEqual(res.rows[0]["Version"], "v1.10.0")  # lexical order would give v1.9.0
        self.assertEqual(res.filters[0]["match"], "substring")

    def test_latest_by_date_and_oldest(self):
        res = execute_plan(self.releases, {"op": "last", "sort_by": "Date", "limit": 2}, "latest release?")
        self.assertEqual([r["Version"] for r in res.rows], ["v2.0.0", "v2.0.0-rc1"])
        res = execute_plan(self.releases, {"op": "first", "sort_by": "Version", "limit": 1}, "first release?")
        self.assertEqual(res.rows[0]["Version"], "v1.0.0")

    def test_unorderable_requested_column_falls_back_to_a_date_column(self):
        res = execute_plan(self.releases, {"op": "last", "sort_by": "Notes", "limit": 1}, "latest?")
        self.assertEqual(res.sort, ("Date", "date"))
        self.assertEqual(res.rows[0]["Version"], "v2.0.0")

    def test_lookup_by_value_and_render(self):
        res = execute_plan(self.options, {"op": "lookup", "filters": [{"column": "Option", "value": "max_connections"}]},
                           "default max_connections?")
        self.assertEqual([r["Default"] for r in res.rows], ["1024"])
        text = render_result(res)
        self.assertIn("Row 2 -> Option: max_connections; Default: 1024;", text)
        self.assertIn("Columns: Option, Default, Description.", text)
        self.assertIn("Option = max_connections", text)

    def test_filter_without_matches_aborts_instead_of_answering_from_another_row(self):
        plan = {"op": "lookup", "filters": [{"column": "Option", "value": "does_not_exist"}]}
        self.assertIsNone(execute_plan(self.options, plan, "?"))

    def test_lookup_without_filters_is_meaningless(self):
        self.assertIsNone(execute_plan(self.options, {"op": "lookup"}, "?"))

    def test_count_and_list(self):
        res = execute_plan(self.options, {"op": "count"}, "how many options?")
        self.assertEqual(res.matched, 4)
        self.assertIn("= 4", render_result(res))
        res = execute_plan(self.options, {"op": "list", "limit": 2}, "list options")
        self.assertEqual(len(res.rows), 2)

    def test_garbage_plan_values_are_tolerated(self):
        plan = {"op": "teleport", "limit": "many", "filters": ["x", {"column": 3, "value": ""},
                {"column": "Option", "value": "timeout"}]}
        res = execute_plan(self.options, plan, "?")
        self.assertEqual(res.op, "lookup")
        self.assertEqual([r["Default"] for r in res.rows], ["30"])

    def test_prereleases_are_excluded_unless_asked_for(self):
        view = releases_view([("v0.3.0", "2024-01-01", "no"), ("v0.4.0-rc1", "2024-02-01", "yes"),
                              ("v0.3.1", "2024-01-15", "no")])
        plan = {"op": "last", "sort_by": "Date", "limit": 1}
        res = execute_plan(view, plan, "What is the latest release?")
        self.assertEqual(res.rows[0]["Version"], "v0.3.1")
        self.assertIn("excluded pre-releases", " ".join(res.notes))
        res = execute_plan(view, plan, "What is the latest pre-release?")
        self.assertEqual(res.rows[0]["Version"], "v0.4.0-rc1")

    def test_pick_sort_column_prefers_the_requested_orderable_column(self):
        self.assertEqual(pick_sort_column(self.releases, "version"), ("Version", "version"))
        self.assertEqual(pick_sort_column(self.releases, None), ("Date", "date"))
        self.assertIsNone(pick_sort_column(self.options, None))


class StageTests(unittest.TestCase):
    def setUp(self):
        self.index = build_index()
        self.store = TableStore.from_index(self.index)
        self.hits = [Hit(c) for c in self.index.chunks if c.table]
        self.options_id = next(t for t, v in self.store.tables.items() if "Option" in v.columns)

    def run_stage(self, reply):
        llm = ScriptedLLM({"tableqa": reply})
        return answer_from_tables(llm, self.store, "default max_connections?", self.hits), llm

    def test_good_plan_produces_a_table_lookup_passage(self):
        plan = {"table": self.options_id, "filters": [{"column": "Option", "value": "max_connections"}], "op": "lookup"}
        out, llm = self.run_stage(json.dumps(plan))
        self.assertTrue(out.used)
        self.assertTrue(out.title.startswith("Table lookup:"))
        self.assertIn("1024", out.text)
        offered = llm.calls[0]["messages"][-1]["content"]
        self.assertIn(self.options_id, offered)
        self.assertIn("sample rows", offered)
        self.assertEqual(llm.calls[0]["temperature"], 0.0)
        self.assertTrue(llm.calls[0]["json_mode"])

    def test_every_failure_mode_is_fail_open(self):
        cases = {
            "null table": '{"table": null}',
            "not offered": '{"table": "ghost#t9", "op": "count"}',
            "garbage": "I think the answer is 1024",
            "no rows": json.dumps({"table": self.options_id, "op": "lookup",
                                   "filters": [{"column": "Option", "value": "zzz"}]}),
            "llm error": BackendError("down"),
        }
        for name, reply in cases.items():
            out, _ = self.run_stage(reply)
            self.assertFalse(out.used, name)
            self.assertTrue(out.note, name)

    def test_skipped_when_no_table_matches_the_question(self):
        llm = ScriptedLLM({})
        prose = [Hit(c) for c in self.index.chunks if not c.table]
        out = answer_from_tables(llm, self.store, "q", prose)
        self.assertFalse(out.used)
        self.assertEqual(llm.calls, [], "no LLM call is spent when no table is in play")

    def test_a_table_is_found_by_what_it_is_called_even_if_no_chunk_of_it_was_retrieved(self):
        releases_id = next(t for t, v in self.store.tables.items() if "Version" in v.columns)
        self.assertEqual(self.store.search("what is the latest release version?", 1)[0].table_id, releases_id)
        self.assertEqual(self.store.search("which port does ACME_PORT set", 1)[0].columns[0], "Variable")
        prose = [Hit(c) for c in self.index.chunks if not c.table]
        plan = {"table": releases_id, "op": "last", "sort_by": "Date", "limit": 1}
        llm = ScriptedLLM({"tableqa": json.dumps(plan)})
        out = answer_from_tables(llm, self.store, "What is the latest release?", prose)
        self.assertTrue(out.used)
        self.assertIn("v2.0.0", out.text)

    def test_candidates_interleave_retrieved_tables_with_matching_cards(self):
        from rowrag.tableqa import candidate_tables

        hit_tables = [Hit(c) for c in self.index.chunks if c.table and "Option" in c.table["columns"]]
        views = candidate_tables(self.store, hit_tables, "latest release version", limit=2)
        self.assertEqual(views[0].columns[0], "Option", "retrieved tables come first")
        self.assertIn("Version", views[1].columns, "the table named by the question is the second candidate")


if __name__ == "__main__":
    unittest.main()

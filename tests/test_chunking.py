import unittest

from rowrag.chunking import ChunkerConfig, chunk_document, split_code, split_long, squash_blobs
from rowrag.models import SourceDocument, Table
from rowrag.tables import is_category, table_to_chunks

from .helpers import fixture_doc


def comp_table(n=8):
    rows = [{"Component": "Alpha" if i <= n // 2 else "Beta", "Env": str(i), "Version": f"1.{i}.0",
             "Date": f"2025-0{i}-01"} for i in range(1, n + 1)]
    return Table(columns=["Component", "Env", "Version", "Date"], rows=rows)


class TableChunkTests(unittest.TestCase):
    def test_category_first_column_is_grouped_and_keeps_original_row_numbers(self):
        specs = table_to_chunks(comp_table(), max_chars=6000)
        self.assertEqual([s.group for s in specs], ["Alpha", "Beta"])
        beta = specs[1]
        self.assertIn("Component: Beta", beta.text)
        self.assertIn("Row 5 -> Component: Beta; Env: 5; Version: 1.5.0; Date: 2025-05-01", beta.text)
        self.assertEqual([r["_row"] for r in beta.rows], [5, 6, 7, 8])

    def test_unique_key_column_keeps_the_table_whole(self):
        table = Table(columns=["Key", "Value"], rows=[{"Key": f"k{i}", "Value": str(i)} for i in range(6)])
        specs = table_to_chunks(table, max_chars=6000)
        self.assertEqual(len(specs), 1)
        self.assertIn("Key values: k0, k1, k2", specs[0].text)

    def test_is_category_threshold(self):
        self.assertTrue(is_category(["a", "b"] * 4, 8))
        self.assertFalse(is_category(list("abcdefgh"), 8))
        self.assertFalse(is_category(["a"] * 8, 8))
        self.assertFalse(is_category(["a", "b"], 2), "tiny tables are never grouped")

    def test_oversized_table_is_split_by_rows_repeating_the_header(self):
        table = Table(columns=["Key", "Value"], rows=[{"Key": f"key{i}", "Value": "x" * 40} for i in range(30)])
        specs = table_to_chunks(table, max_chars=400)
        self.assertGreater(len(specs), 2)
        self.assertTrue(all(s.text.startswith("Columns: Key, Value.") for s in specs))
        rows = [r["_row"] for s in specs for r in s.rows]
        self.assertEqual(rows, list(range(1, 31)))


class ChunkingTests(unittest.TestCase):
    def test_table_chunks_carry_structured_rows_for_table_qa(self):
        chunks = chunk_document(fixture_doc("config.md", breadcrumb=("acme", "Configuration")))
        tables = [c for c in chunks if c.kind == "table"]
        self.assertEqual(len(tables), 2)
        options = next(c for c in tables if "max_connections" in c.text)
        self.assertEqual(options.table["columns"], ["Option", "Default", "Description"])
        self.assertEqual(options.table["rows"][1]["Default"], "1024")
        self.assertTrue(options.table["table_id"].startswith("config.md#t"))
        self.assertEqual(options.path, "acme > Configuration > Options")  # H1 == doc title is not repeated
        other = chunk_document(fixture_doc("config.md"))  # breadcrumb ends with a different title: both are kept
        self.assertEqual(next(c for c in other if "max_connections" in c.text).path,
                         "acme > Config > Configuration > Options")

    def test_repeated_headings_do_not_collide(self):
        chunks = chunk_document(fixture_doc("config.md"))
        ids = [c.id for c in chunks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(sum(1 for c in chunks if c.heading == "Examples"), 2)

    def test_ids_are_stable_across_runs(self):
        first = [c.id for c in chunk_document(fixture_doc("install.md"))]
        second = [c.id for c in chunk_document(fixture_doc("install.md"))]
        self.assertEqual(first, second)

    def test_code_blocks_are_indexed_with_their_lead_in(self):
        chunks = chunk_document(fixture_doc("install.md"))
        code = [c for c in chunks if c.kind == "code"]
        self.assertEqual(len(code), 2)
        self.assertIn("curl -fsSL https://example.com/install.sh | sh", code[0].text)
        self.assertTrue(code[0].text.startswith("Context: Run the installer script:"))
        # the one-line intro is not duplicated as a tiny prose chunk
        self.assertFalse(any(c.text == "Run the installer script:" for c in chunks))

    def test_oversized_paragraph_splits_at_sentences_with_overlap(self):
        sentences = [f"Sentence number {i} explains one detail of the system." for i in range(120)]
        parts = split_long(" ".join(sentences), max_chars=600, overlap=150)
        self.assertGreater(len(parts), 5)
        self.assertTrue(all(p.endswith(".") for p in parts), "no mid-sentence cuts")
        self.assertTrue(all(len(p) <= 600 + 150 for p in parts))
        for prev, nxt in zip(parts, parts[1:]):
            self.assertTrue(nxt.split(".")[0] + "." in prev, "consecutive chunks share an overlap")

    def test_tiny_sections_are_folded_into_the_previous_prose_chunk(self):
        body = "# T\n\n## A\n\n" + ("A long enough paragraph. " * 12) + "\n\n## B\n\nshort b.\n\n## C\n\nshort c.\n"
        doc = SourceDocument(doc_id="t.md", title="T", url="u", body=body, breadcrumb=("T",))
        chunks = chunk_document(doc, ChunkerConfig(min_chars=160))
        self.assertEqual(len(chunks), 1)
        self.assertIn("B: short b.", chunks[0].text)
        self.assertIn("C: short c.", chunks[0].text)

    def test_table_of_contents_sections_are_not_indexed(self):
        body = ("# Reference\n\n## Table of Contents\n\n- [Format](#format)\n- [Examples](#examples)\n\n"
                "## Format\n\nThe format of the file is described here in enough detail to be useful to readers.\n")
        doc = SourceDocument(doc_id="r.md", title="Reference", url="u", body=body, breadcrumb=("Reference",))
        chunks = chunk_document(doc)
        self.assertEqual([c.heading for c in chunks], ["Format"])

    def test_long_base64_blobs_are_squashed_and_do_not_blow_the_cap(self):
        blob = "iVBORw0KGgo" * 100  # 1100 unbroken characters: one "line" that cannot be split
        code = f'curl -d \'{{"model": "x", "images": ["{blob}"]}}\'\n'
        self.assertIn("<1100 characters omitted>", squash_blobs(code))
        self.assertNotIn("iVBORw0KGgo", squash_blobs(code))
        body = f"# T\n\n## Request\n\n```shell\n{code}```\n"
        doc = SourceDocument(doc_id="b.md", title="T", url="u", body=body, breadcrumb=("T",))
        (chunk,) = chunk_document(doc, ChunkerConfig(code_max_chars=300))
        self.assertLess(len(chunk.text), 300)
        self.assertIn('"model": "x"', chunk.text)

    def test_a_tiny_closing_fragment_is_not_a_chunk_of_its_own(self):
        first, second = "x" * 98, "y" * 98  # each line nearly fills the cap, so "}'" cannot join its predecessor
        parts = split_code(f"{first}\n{second}\n}}'", 100)
        self.assertEqual(parts, [first, f"{second}\n}}'"])

    def test_real_world_mdx_chunks_keep_commands_in_code_chunks(self):
        chunks = chunk_document(fixture_doc("mintlify.mdx", breadcrumb=("org/repo", "Docker")))
        code = [c for c in chunks if c.kind == "code"]
        self.assertEqual(len(code), 5)
        self.assertTrue(any("sudo apt-get install -y toolkit" in c.text for c in code))
        self.assertFalse(any("apt-get" in c.text for c in chunks if c.kind == "prose"))


if __name__ == "__main__":
    unittest.main()

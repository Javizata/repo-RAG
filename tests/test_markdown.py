import unittest

from rowrag.markdown import clean_inline, parse_markdown

from .helpers import FIX


class MarkdownTests(unittest.TestCase):
    def setUp(self):
        self.doc = parse_markdown((FIX / "sample.mdx").read_text(encoding="utf-8"))

    def all_text(self):
        return "\n".join(b.text for s in self.doc.sections for b in s.blocks if b.kind == "text")

    def test_front_matter_title_and_mdx_noise_removed(self):
        self.assertEqual(self.doc.title, "MDX sample")
        text = self.all_text()
        for noise in ("import {", "export const", "a comment", "spanning lines", "<Card", "</Card>", "**"):
            self.assertNotIn(noise, text)
        self.assertIn("Model library: ", text)
        self.assertIn("Browse available models", text)
        self.assertIn("Note:", text)
        self.assertIn("Remember the default value.", text)

    def test_table_is_parsed_with_escaped_pipes(self):
        tables = [b.table for s in self.doc.sections for b in s.blocks if b.kind == "table"]
        self.assertEqual(len(tables), 1)
        table = tables[0]
        self.assertEqual(table.columns, ["Parameter", "Description", "Value Type"])
        self.assertEqual(len(table.rows), 3)
        self.assertEqual(table.rows[0]["Description"], "Context window size (Default: 2048)")
        self.assertEqual(table.rows[2]["Description"], "Stop sequences with a pipe | inside")

    def test_code_fence_content_is_not_parsed_as_markdown(self):
        codes = [b for s in self.doc.sections for b in s.blocks if b.kind == "code"]
        self.assertEqual([c.text for c in codes], ["# not a heading"])
        self.assertEqual([s.heading for s in self.doc.sections], ["MDX sample", "Parameters"])

    def test_heading_breadcrumb_nesting(self):
        doc = parse_markdown("# A\n\ntext a\n\n## B\n\ntext b\n\n### C\n\ntext c\n\n## D\n\ntext d\n")
        self.assertEqual([s.path for s in doc.sections],
                         [("A",), ("A", "B"), ("A", "B", "C"), ("A", "D")])

    def test_text_before_the_first_heading_is_kept(self):
        doc = parse_markdown("Intro paragraph.\n\n# Title\n\nBody.\n")
        self.assertEqual(doc.sections[0].path, ())
        self.assertEqual(doc.sections[0].blocks[0].text, "Intro paragraph.")

    def test_code_spans_survive_inline_cleaning(self):
        self.assertEqual(clean_inline("Use `<Card>` and **bold** [link](http://x.y) now"),
                         "Use `<Card>` and bold link now")

    def test_unclosed_fence_runs_to_the_end(self):
        doc = parse_markdown("# T\n\n```bash\necho hi\n")
        self.assertEqual(doc.sections[0].blocks[0].kind, "code")
        self.assertEqual(doc.sections[0].blocks[0].text, "echo hi")

    def test_heading_ids_and_backticks_do_not_pollute_the_breadcrumb(self):
        doc = parse_markdown("# T\n\n## How do I disable cloud? {#how-do-i-disable-cloud}\n\ntext\n\n"
                             "### Basic `Modelfile`\n\nmore\n")
        self.assertEqual([s.heading for s in doc.sections], ["How do I disable cloud?", "Basic Modelfile"])

    def test_link_definitions_are_dropped_and_escapes_resolved(self):
        doc = parse_markdown("# T\n\nThe default is 3 \\* the number of GPUs.\n\n[1]: https://example.com/library\n"
                             "[docs]: https://example.com \"Docs\"\n")
        text = "\n".join(b.text for b in doc.sections[0].blocks)
        self.assertIn("3 * the number of GPUs", text)
        self.assertNotIn("https://example.com", text)


class RealWorldMdxTests(unittest.TestCase):
    """Constructs found in real documentation sites: fences nested in lists and JSX children."""

    def setUp(self):
        self.doc = parse_markdown((FIX / "mintlify.mdx").read_text(encoding="utf-8"))
        self.blocks = [(s.heading, b) for s in self.doc.sections for b in s.blocks]

    def test_indented_fences_are_code_and_dedented_verbatim(self):
        codes = [b for _, b in self.blocks if b.kind == "code"]
        self.assertEqual(len(codes), 5)
        curl = next(c for c in codes if "gpgkey" in c.text)
        self.assertEqual(curl.text.splitlines(), [
            "curl -fsSL https://example.com/gpgkey \\",
            "    | sudo gpg --dearmor -o /usr/share/keyrings/key.gpg",
            "sudo apt-get update",
        ])
        self.assertEqual({c.lang for c in codes}, {"shell", "python"})

    def test_no_code_leaks_into_prose(self):
        prose = "\n".join(b.text for _, b in self.blocks if b.kind == "text")
        for leaked in ("apt-get", "docker run", "ollama.embed", "gpg --dearmor"):
            self.assertNotIn(leaked, prose)

    def test_jsx_wrappers_and_entities_are_cleaned_but_the_text_is_kept(self):
        prose = "\n".join(b.text for _, b in self.blocks if b.kind == "text")
        for noise in ("<Note>", "</Note>", "<Tabs>", "<Tab ", "&gt;"):
            self.assertNotIn(noise, prose)
        self.assertIn(">= 48 GiB VRAM: 256k context", prose)
        self.assertIn("CLI:", prose)
        self.assertIn("Generate embeddings directly from the command line:", prose)

    def test_headings_without_an_h1_still_form_a_breadcrumb(self):
        self.assertEqual(self.doc.title, "Docker")
        self.assertEqual([s.path for s in self.doc.sections],
                         [("CPU only",), ("Install with Apt",), ("Generate embeddings",)])


if __name__ == "__main__":
    unittest.main()

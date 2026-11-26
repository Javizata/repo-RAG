import json
import tempfile
import unittest
from pathlib import Path

from rowrag.chunking import ChunkerConfig
from rowrag.config import Settings
from rowrag.connectors import ConnectorError, GitHubConnector, LocalConnector
from rowrag.embeddings import HashingEmbedder
from rowrag.http import HttpError
from rowrag.index import Index
from rowrag.tableqa import TableStore, execute_plan

SHA = "a" * 40
INSTALL = "---\ntitle: Installing Acme\n---\n\n# Installing Acme\n\nRun the installer.\n\n## Linux\n\n```bash\nsh install.sh\n```\n"
FAQ = "# FAQ\n\n## How do I change the port?\n\nSet `ACME_PORT` before starting the gateway.\n"

RELEASES = [
    {"tag_name": "v1.10.0", "name": "Plugins | API", "published_at": "2025-03-01T10:00:00Z", "prerelease": False,
     "draft": False, "body": "## What's Changed\n* Added plugin API\n\n### Details\nSee docs."},
    {"tag_name": "v2.0.0-rc1", "name": "RC", "published_at": "2025-02-10T10:00:00Z", "prerelease": True,
     "draft": False, "body": ""},
    {"tag_name": "v1.9.0", "name": "Fixes", "published_at": "2025-01-05T10:00:00Z", "prerelease": False,
     "draft": False, "body": "Performance fixes."},
    {"tag_name": "v9.9.9", "name": "draft", "published_at": None, "created_at": "2025-04-01T00:00:00Z",
     "prerelease": False, "draft": True, "body": "nope"},
]


class FakeGitHub:
    def __init__(self, releases=RELEASES, tree_status=200, fail_first=0, rate_limited=False):
        self.requests, self.releases = [], releases
        self.tree_status, self.fail_first, self.rate_limited = tree_status, fail_first, rate_limited

    def __call__(self, url, headers=None, timeout=60.0):
        self.requests.append((url, dict(headers or {})))
        if self.rate_limited:
            return 403, b'{"message": "rate limit"}', {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1893456000"}
        if self.fail_first > 0:
            self.fail_first -= 1
            return 502, b"bad gateway", {}
        if "/commits/" in url:
            return 200, SHA.encode(), {}
        if "/git/trees/" in url:
            if self.tree_status != 200:
                return self.tree_status, b"{}", {}
            tree = [
                {"path": "install.md", "type": "blob", "size": len(INSTALL)},
                {"path": "guide/faq.mdx", "type": "blob", "size": len(FAQ)},
                {"path": "guide/diagram.png", "type": "blob", "size": 5000},
                {"path": "docs.json", "type": "blob", "size": 40},
                {"path": "guide", "type": "tree"},
                {"path": "empty.md", "type": "blob", "size": 1},
                {"path": "huge.md", "type": "blob", "size": 9_999_999},
            ]
            return 200, json.dumps({"sha": "t", "tree": tree, "truncated": False}).encode(), {}
        if "/releases?" in url:
            page = int(url.rsplit("page=", 1)[1])
            return 200, json.dumps(self.releases if page == 1 else []).encode(), {}
        if url.startswith("https://raw.githubusercontent.com/acme/gateway/" + SHA + "/docs/"):
            name = url.rsplit("/docs/", 1)[1]
            body = {"install.md": INSTALL, "guide/faq.mdx": FAQ, "empty.md": "  \n"}.get(name)
            return (200, body.encode(), {}) if body is not None else (404, b"", {})
        return 404, b"", {}


def connector(fake=None, **kw):
    fake = fake or FakeGitHub()
    kw.setdefault("sleep", lambda s: None)
    return GitHubConnector("acme/gateway", ref="main", path="docs", fetch=fake, **kw), fake


class GitHubConnectorTests(unittest.TestCase):
    def test_documents_are_pinned_titled_and_filtered(self):
        c, fake = connector(releases=False)
        docs = c.documents()
        self.assertEqual([d.doc_id for d in docs], ["docs/guide/faq.mdx", "docs/install.md"])
        faq, install = docs
        self.assertEqual(install.title, "Installing Acme")
        self.assertEqual(install.breadcrumb, ("acme/gateway", "Installing Acme"))
        self.assertEqual(faq.breadcrumb, ("acme/gateway", "guide", "FAQ"))
        self.assertEqual(faq.url, f"https://github.com/acme/gateway/blob/{SHA}/docs/guide/faq.mdx")
        self.assertEqual(c.describe()["sha"], SHA)
        urls = [u for u, _ in fake.requests]
        self.assertTrue(any(u.endswith(f"/git/trees/{SHA}:docs?recursive=1") for u in urls))
        self.assertFalse(any("diagram.png" in u or "huge.md" in u or "docs.json" in u for u in urls))

    def test_a_full_sha_needs_no_ref_lookup(self):
        fake = FakeGitHub()
        c = GitHubConnector("acme/gateway", ref=SHA, path="docs", fetch=fake, releases=False)
        c.documents()
        self.assertFalse(any("/commits/" in u for u, _ in fake.requests))

    def test_release_table_is_a_real_table_with_escaped_cells(self):
        c, _ = connector()
        docs = {d.doc_id: d for d in c.documents()}
        body = docs["releases"].body
        self.assertIn("| Version | Date | Pre-release | Title |", body)
        self.assertIn("| v1.10.0 | 2025-03-01 | no | Plugins \\| API |", body)
        self.assertIn("| v2.0.0-rc1 | 2025-02-10 | yes | RC |", body)
        self.assertNotIn("v9.9.9", body, "drafts are not releases")
        self.assertEqual(c.describe()["releases"], 3)

    def test_release_notes_keep_the_structure_flat(self):
        c, _ = connector()
        notes = {d.doc_id: d for d in c.documents()}["release-notes"].body
        self.assertIn("## v1.10.0 (2025-03-01)", notes)
        self.assertIn("**What's Changed**", notes)
        self.assertNotIn("### Details", notes)

    def test_releases_can_be_cut_off_for_reproducibility(self):
        c, _ = connector(releases_until="2025-02-28")
        body = {d.doc_id: d for d in c.documents()}["releases"].body
        self.assertNotIn("v1.10.0", body)
        self.assertIn("published up to 2025-02-28", body)
        self.assertIn("v2.0.0-rc1", body)

    def test_table_qa_over_the_ingested_releases(self):
        c, _ = connector()
        docs = c.documents()
        index = Index.build(docs, chunker_cfg=ChunkerConfig(), embedder=HashingEmbedder(32), settings=Settings())
        store = TableStore.from_index(index)
        view = next(v for v in store.tables.values() if "Version" in v.columns)
        res = execute_plan(view, {"op": "last", "sort_by": "Date", "limit": 1}, "What is the latest release?")
        self.assertEqual(res.rows[0]["Version"], "v1.10.0")  # the newer rc is a pre-release
        res = execute_plan(view, {"op": "last", "sort_by": "Version", "limit": 1}, "highest version, pre-releases too")
        self.assertEqual(res.rows[0]["Version"], "v2.0.0-rc1")

    def test_token_is_sent_only_to_github_hosts(self):
        c, fake = connector(token="SECRET", releases=False)
        c.documents()
        for url, headers in fake.requests:
            self.assertTrue(url.startswith(("https://api.github.com/", "https://raw.githubusercontent.com/")))
            self.assertEqual(headers["Authorization"], "Bearer SECRET")

    def test_transient_server_errors_are_retried(self):
        c, fake = connector(FakeGitHub(fail_first=2), releases=False)
        self.assertEqual(len(c.documents()), 2)

    def test_errors_are_actionable(self):
        c, _ = connector(FakeGitHub(tree_status=404), releases=False)
        with self.assertRaisesRegex(ConnectorError, "not found"):
            c.documents()
        c, _ = connector(FakeGitHub(rate_limited=True), releases=False)
        with self.assertRaisesRegex(ConnectorError, "GITHUB_TOKEN"):
            c.documents()

    def test_argument_validation(self):
        with self.assertRaises(ConnectorError):
            GitHubConnector("not a repo")
        with self.assertRaises(ConnectorError):
            GitHubConnector("a/b", releases_until="yesterday")

    def test_network_failure_surfaces_as_http_error(self):
        def down(url, headers=None, timeout=60.0):
            raise HttpError(0, url, "no route to host")

        c = GitHubConnector("a/b", ref="main", fetch=down, sleep=lambda s: None)
        with self.assertRaises(HttpError):
            c.documents()


class LocalConnectorTests(unittest.TestCase):
    def test_reads_markdown_and_skips_excluded_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "handbook"
            (root / "guide").mkdir(parents=True)
            (root / "node_modules" / "pkg").mkdir(parents=True)
            (root / "intro.md").write_text("# Intro\n\nHello.\n", encoding="utf-8")
            (root / "guide" / "setup-steps.mdx").write_text("Just text, no heading.\n", encoding="utf-8")
            (root / "node_modules" / "pkg" / "README.md").write_text("# ignore me\n", encoding="utf-8")
            (root / "notes.txt").write_text("not markdown", encoding="utf-8")
            (root / "blank.md").write_text("\n\n", encoding="utf-8")
            c = LocalConnector(root)
            docs = c.documents()
        self.assertEqual([d.doc_id for d in docs], ["guide/setup-steps.mdx", "intro.md"])
        self.assertEqual(docs[0].title, "Setup Steps")
        self.assertEqual(docs[0].breadcrumb, ("handbook", "guide", "Setup Steps"))
        self.assertEqual(docs[1].breadcrumb, ("handbook", "Intro"))
        self.assertTrue(docs[1].url.startswith("file:///"))
        self.assertEqual(c.describe()["files"], 2)

    def test_missing_directory(self):
        with self.assertRaises(ConnectorError):
            LocalConnector("definitely/not/here").documents()


if __name__ == "__main__":
    unittest.main()

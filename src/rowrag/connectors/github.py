"""GitHub connector: the Markdown/MDX files of a repository folder, pinned to a commit, plus Releases.

Why GitHub as a demo source: it is free and public, the documentation has everything a RAG system
must cope with (headings, tables, code, MDX components), and the Releases list is a real *table* where
"what is the latest version?" needs ordering, not semantic similarity.

Reproducibility: the ref is resolved to an immutable commit SHA and releases can be cut off at a date
(``releases_until``). Anyone ingesting with the same arguments gets the same corpus, so evaluation
results are comparable over time.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import quote

from ..http import HttpError, default_fetch
from ..markdown import parse_markdown
from ..models import SourceDocument
from .base import ConnectorError

_SHA = re.compile(r"^[0-9a-f]{40}$")
_REPO = re.compile(r"^[\w.-]+/[\w.-]+$")
_HEADING = re.compile(r"^#{1,6}\s+(.*)$", re.M)
API = "https://api.github.com"
RAW = "https://raw.githubusercontent.com"


def _header(headers: dict, name: str) -> str:
    low = name.lower()
    return next((v for k, v in headers.items() if k.lower() == low), "")


def _cell(value: str) -> str:
    return " ".join((value or "").replace("|", "\\|").split())


class GitHubConnector:
    kind = "github"

    def __init__(self, repo: str, *, ref: str = "HEAD", path: str = "docs", token: str = "",
                 releases: bool = True, releases_until: str | None = None, max_releases: int = 200,
                 notes_for: int = 10, exts: tuple[str, ...] = (".md", ".mdx"), max_file_bytes: int = 400_000,
                 fetch=default_fetch, workers: int = 6, sleep=time.sleep) -> None:
        if not _REPO.match(repo):
            raise ConnectorError(f"repo must look like 'owner/name', got {repo!r}")
        if releases_until and not re.match(r"^\d{4}-\d{2}-\d{2}$", releases_until):
            raise ConnectorError("releases_until must be a date like 2026-01-31")
        self.repo, self.ref, self.path = repo, ref, path.strip("/")
        self.token, self.use_releases, self.releases_until = token, releases, releases_until
        self.max_releases, self.notes_for = max_releases, notes_for
        self.exts, self.max_file_bytes = tuple(e.lower() for e in exts), max_file_bytes
        self._fetch, self.workers, self._sleep = fetch, max(1, workers), sleep
        self.sha = ""
        self.stats: dict = {}

    # ----------------------------------------------------------------- HTTP
    def _headers(self, accept: str) -> dict:
        h = {"Accept": accept, "X-GitHub-Api-Version": "2022-11-28"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _get(self, url: str, accept: str = "application/vnd.github+json") -> tuple[int, bytes, dict]:
        """GET with a small retry on transient failures; the token only ever goes to GitHub hosts."""
        for attempt in range(3):
            try:
                status, body, headers = self._fetch(url, self._headers(accept))
            except HttpError as exc:
                if attempt == 2 or "SSL" in exc.body:  # certificate problems are not transient
                    raise
                self._sleep(1.5 * (attempt + 1))
                continue
            if status >= 500 and attempt < 2:
                self._sleep(1.5 * (attempt + 1))
                continue
            return status, body, headers
        raise AssertionError("unreachable")

    def _check(self, status: int, body: bytes, headers: dict, what: str) -> None:
        if status == 200:
            return
        if status in (403, 429) and _header(headers, "x-ratelimit-remaining") == "0":
            reset = _header(headers, "x-ratelimit-reset")
            when = (datetime.fromtimestamp(int(reset), timezone.utc).strftime("%H:%M UTC") if reset.isdigit() else "later")
            raise ConnectorError(f"GitHub API rate limit reached while reading {what}. Set GITHUB_TOKEN "
                                 f"(5000 requests/hour instead of 60) or retry after {when}.")
        if status == 404:
            raise ConnectorError(f"{what}: not found. Check the repo / ref / path "
                                 "(private repositories need GITHUB_TOKEN).")
        raise ConnectorError(f"{what}: HTTP {status} {body[:200].decode('utf-8', 'replace')}")

    def _json(self, url: str, what: str):
        status, body, headers = self._get(url)
        self._check(status, body, headers, what)
        return json.loads(body.decode("utf-8"))

    # --------------------------------------------------------------- source
    def resolve_ref(self) -> str:
        if _SHA.match(self.ref):
            return self.ref
        url = f"{API}/repos/{self.repo}/commits/{quote(self.ref, safe='')}"
        status, body, headers = self._get(url, accept="application/vnd.github.sha")
        self._check(status, body, headers, f"ref {self.ref!r}")
        return body.decode("utf-8").strip()

    def list_files(self, sha: str) -> list[tuple[str, int]]:
        """(path from the repo root, size) of every matching blob below ``path``."""
        if self.path:
            data = self._json(f"{API}/repos/{self.repo}/git/trees/{sha}:{quote(self.path)}?recursive=1",
                              f"folder {self.path!r}")
            prefix = self.path + "/"
        else:
            data = self._json(f"{API}/repos/{self.repo}/git/trees/{sha}?recursive=1", "repository tree")
            prefix = ""
        self.stats["tree_truncated"] = bool(data.get("truncated"))
        files = [(prefix + e["path"], int(e.get("size") or 0)) for e in data.get("tree", [])
                 if e.get("type") == "blob" and e["path"].lower().endswith(self.exts)
                 and int(e.get("size") or 0) <= self.max_file_bytes]
        return sorted(files)

    def _document(self, path: str, body: str) -> SourceDocument:
        rel = path[len(self.path) + 1:] if self.path and path.startswith(self.path + "/") else path
        parts = rel.split("/")
        title = parse_markdown(body).title or parts[-1].rsplit(".", 1)[0].replace("-", " ").replace("_", " ").title()
        return SourceDocument(
            doc_id=path, title=title, url=f"https://github.com/{self.repo}/blob/{self.sha}/{quote(path)}",
            body=body, breadcrumb=(self.repo, *parts[:-1], title),
        )

    # ------------------------------------------------------------- releases
    def _release_rows(self) -> list[dict]:
        out: list[dict] = []
        page = 1
        while len(out) < self.max_releases:
            batch = self._json(f"{API}/repos/{self.repo}/releases?per_page=100&page={page}", "releases")
            if not batch:
                break
            for r in batch:
                date = (r.get("published_at") or r.get("created_at") or "")[:10]
                if r.get("draft") or (self.releases_until and date > self.releases_until):
                    continue
                out.append({"tag": r.get("tag_name") or "", "date": date, "pre": bool(r.get("prerelease")),
                            "title": r.get("name") or "", "body": r.get("body") or ""})
            if len(batch) < 100:
                break
            page += 1
        return out[:self.max_releases]

    def release_documents(self) -> list[SourceDocument]:
        rows = self._release_rows()
        self.stats["releases"] = len(rows)
        if not rows:
            return []
        url = f"https://github.com/{self.repo}/releases"
        cutoff = f", published up to {self.releases_until}" if self.releases_until else ""
        table = ["| Version | Date | Pre-release | Title |", "|---|---|---|---|"]
        table += [f"| {_cell(r['tag'])} | {r['date']} | {'yes' if r['pre'] else 'no'} | {_cell(r['title'])} |"
                  for r in rows]
        body = (f"# {self.repo} releases\n\nRelease history of {self.repo} from GitHub Releases "
                f"({len(rows)} releases{cutoff}). Newest first. 'Pre-release' is yes for release candidates "
                "and previews.\n\n## Release table\n\n" + "\n".join(table) + "\n")
        docs = [SourceDocument("releases", f"{self.repo} releases", url, body, (self.repo, "Releases"))]
        notes = []
        for r in rows[:self.notes_for]:
            text = _HEADING.sub(r"**\1**", r["body"].strip())[:6000]
            if text:
                notes.append(f"## {r['tag']} ({r['date']})\n\n{text}\n")
        if notes:
            docs.append(SourceDocument("release-notes", f"{self.repo} release notes", url,
                                       f"# {self.repo} release notes\n\n" + "\n".join(notes),
                                       (self.repo, "Release notes")))
        return docs

    # ------------------------------------------------------------------ API
    def documents(self, progress=None) -> list[SourceDocument]:
        self.sha = self.resolve_ref()
        files = self.list_files(self.sha)
        if not files:
            raise ConnectorError(f"no {'/'.join(self.exts)} files under {self.repo}:{self.path or '/'} @ {self.sha[:10]}")

        def load(item: tuple[str, int]) -> tuple[str, str]:
            path = item[0]
            status, body, headers = self._get(f"{RAW}/{self.repo}/{self.sha}/{quote(path)}", accept="*/*")
            self._check(status, body, headers, f"file {path}")
            return path, body.decode("utf-8", "replace")

        docs: list[SourceDocument] = []
        with ThreadPoolExecutor(self.workers) as pool:
            for i, (path, text) in enumerate(pool.map(load, files), 1):
                if text.strip():
                    docs.append(self._document(path, text))
                if progress:
                    progress(i, len(files))
        self.stats["files"] = len(docs)
        if self.use_releases:
            docs.extend(self.release_documents())
        return docs

    def describe(self) -> dict:
        return {"kind": self.kind, "repo": self.repo, "ref": self.ref, "sha": self.sha, "path": self.path,
                "files": self.stats.get("files", 0), "releases": self.stats.get("releases", 0),
                "releases_until": self.releases_until, "tree_truncated": self.stats.get("tree_truncated", False),
                "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

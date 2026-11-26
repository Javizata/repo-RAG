"""Local folder connector: every Markdown / MDX file under a directory."""
from __future__ import annotations

from pathlib import Path

from ..markdown import parse_markdown
from ..models import SourceDocument
from .base import ConnectorError


class LocalConnector:
    kind = "local"

    def __init__(self, root: str | Path, *, exts: tuple[str, ...] = (".md", ".mdx", ".markdown"),
                 exclude: tuple[str, ...] = ("node_modules", ".git", ".venv", "__pycache__")) -> None:
        self.root = Path(root).resolve()
        self.exts, self.exclude = tuple(e.lower() for e in exts), set(exclude)
        self._count = 0

    def documents(self, progress=None) -> list[SourceDocument]:
        if not self.root.is_dir():
            raise ConnectorError(f"{self.root} is not a directory")
        files = sorted(p for p in self.root.rglob("*")
                       if p.is_file() and p.suffix.lower() in self.exts
                       and not (self.exclude & set(p.relative_to(self.root).parts)))
        docs: list[SourceDocument] = []
        for i, path in enumerate(files, 1):
            body = path.read_text(encoding="utf-8", errors="replace")
            if not body.strip():
                continue
            rel = path.relative_to(self.root)
            title = parse_markdown(body).title or path.stem.replace("-", " ").replace("_", " ").title()
            docs.append(SourceDocument(
                doc_id=rel.as_posix(), title=title, url=path.as_uri(), body=body,
                breadcrumb=(self.root.name, *rel.parent.parts, title),
            ))
            if progress:
                progress(i, len(files))
        self._count = len(docs)
        return docs

    def describe(self) -> dict:
        return {"kind": self.kind, "root": str(self.root), "files": self._count}

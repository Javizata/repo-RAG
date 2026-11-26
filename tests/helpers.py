"""Shared helpers for the tests."""
import pathlib

from rowrag.models import SourceDocument

FIX = pathlib.Path(__file__).parent / "fixtures"


def fixture_doc(name: str, breadcrumb=None) -> SourceDocument:
    stem = pathlib.Path(name).stem
    return SourceDocument(
        doc_id=name,
        title=stem.title(),
        url=f"https://example.com/docs/{name}",
        body=(FIX / name).read_text(encoding="utf-8"),
        breadcrumb=breadcrumb or ("acme", stem.title()),
    )


def corpus_docs() -> list[SourceDocument]:
    return [fixture_doc(n) for n in ("install.md", "config.md", "releases.md", "notas.md")]

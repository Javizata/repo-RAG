"""Plain data containers shared by every stage of the pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class SourceDocument:
    """A document as delivered by a connector: Markdown text plus provenance."""

    doc_id: str                       # stable id inside the source, e.g. "docs/faq.mdx"
    title: str
    url: str                          # canonical URL used for citations
    body: str
    breadcrumb: tuple[str, ...] = ()  # e.g. ("owner/repo", "docs", "FAQ")
    updated_at: str | None = None


@dataclass
class Table:
    columns: list[str]
    rows: list[dict[str, str]]
    caption: str = ""


@dataclass
class Block:
    kind: str                         # "text" | "code" | "table"
    text: str = ""
    lang: str = ""
    table: Table | None = None


@dataclass
class Section:
    heading: str
    level: int
    path: tuple[str, ...]             # heading breadcrumb (without the document part)
    blocks: list[Block] = field(default_factory=list)


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    url: str
    path: str                         # "repo > docs > FAQ > Section"
    kind: str                         # "prose" | "code" | "table"
    text: str
    heading: str = ""
    ordinal: int = 0
    table: dict | None = None         # {"table_id", "columns", "rows", "group", "caption"}

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "Chunk":
        return Chunk(**d)


@dataclass
class Hit:
    chunk: Chunk
    score: float = 0.0
    source: str = ""


@dataclass
class Passage:
    """A numbered piece of evidence handed to the generator (a chunk or a computed table lookup)."""

    n: int
    title: str
    url: str
    text: str
    origin: str = "retrieval"         # "retrieval" | "table"

"""Structure-aware chunking: sections -> prose / code / table chunks with breadcrumbs.

Compared with fixed windows, a heading-bounded section is the author's own unit of meaning.
Caps are *safety bounds*, not tuned hyper-parameters: the effective size is set by the document
structure. Oversized blocks are split at sentence / line boundaries with a small overlap (never
at arbitrary character offsets), and tiny sections are folded into their predecessor.
Chunk ids are content hashes, so re-ingestion is idempotent and incremental.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass

from .markdown import parse_markdown
from .models import Block, Chunk, Section, SourceDocument
from .tables import table_to_chunks
from .text import fold


CHUNKER_VERSION = 2  # bump when the chunking algorithm changes (recorded in the index manifest)


@dataclass(frozen=True)
class ChunkerConfig:
    prose_max_chars: int = 2400
    table_max_chars: int = 3000
    code_max_chars: int = 3000
    overlap_chars: int = 200
    min_chars: int = 160

    def fingerprint(self) -> dict:
        return {"version": CHUNKER_VERSION, **asdict(self)}


@dataclass
class _Draft:
    kind: str
    text: str
    path: str
    heading: str
    table: dict | None = None


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[])")


def _hard_wrap(s: str, max_chars: int) -> list[str]:
    out: list[str] = []
    while len(s) > max_chars:
        cut = s.rfind(" ", 0, max_chars)
        if cut < max_chars // 2:
            cut = max_chars
        out.append(s[:cut].rstrip())
        s = s[cut:].lstrip()
    if s:
        out.append(s)
    return out


def _units(paragraph: str, max_chars: int) -> list[str]:
    units: list[str] = []
    for line in paragraph.split("\n"):
        if len(line) <= max_chars:
            units.append(line)
            continue
        for sentence in _SENT.split(line):
            units.extend(_hard_wrap(sentence, max_chars))
    return units


def split_long(paragraph: str, max_chars: int, overlap: int) -> list[str]:
    """Split an oversized paragraph at line/sentence boundaries, carrying a small overlap."""
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for unit in _units(paragraph, max_chars):
        add = len(unit) + 1
        if cur and size + add > max_chars:
            chunks.append("\n".join(cur))
            tail: list[str] = []
            carried = 0
            for prev in reversed(cur):
                if carried + len(prev) + 1 > overlap:
                    break
                tail.insert(0, prev)
                carried += len(prev) + 1
            cur, size = tail, carried
        cur.append(unit)
        size += add
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def split_prose(paragraphs: list[str], max_chars: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    cur = ""
    for p in (p.strip() for p in paragraphs):
        if not p:
            continue
        if len(p) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.extend(split_long(p, max_chars, overlap))
        elif cur and len(cur) + 2 + len(p) > max_chars:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def split_code(code: str, max_chars: int) -> list[str]:
    if len(code) <= max_chars:
        return [code]
    parts: list[str] = []
    cur: list[str] = []
    size = 0
    for line in code.split("\n"):
        if cur and size + len(line) + 1 > max_chars:
            parts.append("\n".join(cur))
            cur, size = [], 0
        cur.append(line)
        size += len(line) + 1
    if cur:
        parts.append("\n".join(cur))
    if len(parts) > 1 and len(parts[-1]) < 80:  # a closing "}'" is not worth a chunk of its own
        tail = parts.pop()
        parts[-1] += "\n" + tail
    return parts


_BLOB = re.compile(r"[A-Za-z0-9+/=_-]{300,}")


def squash_blobs(code: str) -> str:
    """Replace long unbroken runs (base64 images, hashes, minified data) with a short marker.

    They carry no retrievable meaning, would dominate the embedding, and can exceed any size cap
    because a single line cannot be split.
    """
    return _BLOB.sub(lambda m: f"<{len(m.group(0))} characters omitted>", code)


def _lead_in(buf: list[str]) -> str:
    """The sentence that introduces a code block ("To remount the partition:")."""
    if not buf:
        return ""
    last = buf[-1].strip().split("\n")[-1].strip()
    return last if last and (last.endswith(":") or len(last) <= 120) and len(last) <= 240 else ""


def _prose_drafts(buf: list[str], path: str, heading: str, cfg: ChunkerConfig) -> list[_Draft]:
    return [_Draft("prose", t, path, heading) for t in split_prose(buf, cfg.prose_max_chars, cfg.overlap_chars)]


def _code_drafts(block: Block, lead: str, path: str, heading: str, cfg: ChunkerConfig) -> list[_Draft]:
    drafts = []
    for part in split_code(squash_blobs(block.text), cfg.code_max_chars):
        body = f"```{block.lang}\n{part}\n```"
        drafts.append(_Draft("code", f"Context: {lead}\n{body}" if lead else body, path, heading))
    return drafts


def _trim(base: tuple[str, ...], sec_path: tuple[str, ...]) -> tuple[str, ...]:
    """Avoid 'FAQ > FAQ' when the document breadcrumb already ends with the H1."""
    if sec_path and base and fold(sec_path[0]) == fold(base[-1]):
        sec_path = sec_path[1:]
    return base + sec_path


def _merge_tiny(drafts: list[_Draft], cfg: ChunkerConfig) -> list[_Draft]:
    """Fold tiny prose chunks into the previous prose chunk (their heading is kept inline)."""
    out: list[_Draft] = []
    for d in drafts:
        prev = out[-1] if out else None
        if (prev and d.kind == "prose" and prev.kind == "prose" and len(d.text) < cfg.min_chars
                and len(prev.text) + len(d.text) + len(d.heading) + 4 <= cfg.prose_max_chars):
            label = f"{d.heading}: " if d.heading and d.heading != prev.heading else ""
            prev.text = f"{prev.text}\n\n{label}{d.text}"
            continue
        out.append(d)
    return out


_TOC_TITLES = {"table of contents", "contents", "toc", "tabla de contenidos", "indice", "sommaire",
               "table des matieres", "sumario"}


def _is_toc(sec: Section) -> bool:
    """A 'Table of contents' section only repeats the headings (and their words) of the page."""
    return fold(sec.heading).strip(": ") in _TOC_TITLES and all(b.kind == "text" for b in sec.blocks)


def chunk_id(doc_id: str, path: str, kind: str, text: str) -> str:
    raw = "\x1f".join((doc_id, path, kind, text)).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def chunk_document(doc: SourceDocument, cfg: ChunkerConfig | None = None) -> list[Chunk]:
    cfg = cfg or ChunkerConfig()
    parsed = parse_markdown(doc.body)
    title = parsed.title or doc.title or doc.doc_id
    base = tuple(doc.breadcrumb) if doc.breadcrumb else (title,)
    drafts: list[_Draft] = []
    table_no = 0
    for sec in parsed.sections:
        if _is_toc(sec):
            continue
        path = " > ".join(_trim(base, sec.path))
        buf: list[str] = []
        for blk in sec.blocks:
            if blk.kind == "text":
                buf.append(blk.text)
                continue
            lead = _lead_in(buf) if blk.kind == "code" else ""
            if lead and buf and buf[-1].strip() == lead:
                buf = buf[:-1]  # a one-line intro paragraph travels with its code chunk instead
            drafts.extend(_prose_drafts(buf, path, sec.heading, cfg))
            buf = []
            if blk.kind == "code":
                drafts.extend(_code_drafts(blk, lead, path, sec.heading, cfg))
            elif blk.kind == "table" and blk.table is not None:
                table_no += 1
                table_id = f"{doc.doc_id}#t{table_no}"
                for spec in table_to_chunks(blk.table, cfg.table_max_chars, caption_fallback=sec.heading):
                    drafts.append(_Draft("table", spec.text, path, sec.heading, {
                        "table_id": table_id, "columns": blk.table.columns, "rows": spec.rows,
                        "group": spec.group, "caption": blk.table.caption or sec.heading,
                    }))
        drafts.extend(_prose_drafts(buf, path, sec.heading, cfg))

    chunks: list[Chunk] = []
    seen: set[str] = set()
    for d in _merge_tiny(drafts, cfg):
        cid = chunk_id(doc.doc_id, d.path, d.kind, d.text)
        if cid in seen:
            continue
        seen.add(cid)
        chunks.append(Chunk(id=cid, doc_id=doc.doc_id, title=title, url=doc.url, path=d.path, kind=d.kind,
                            text=d.text, heading=d.heading, ordinal=len(chunks), table=d.table))
    return chunks


def chunk_corpus(docs, cfg: ChunkerConfig | None = None) -> list[Chunk]:
    """Chunk every document; identical chunks (same id) are kept once."""
    out: list[Chunk] = []
    seen: set[str] = set()
    for doc in docs:
        for c in chunk_document(doc, cfg):
            if c.id not in seen:
                seen.add(c.id)
                out.append(c)
    return out

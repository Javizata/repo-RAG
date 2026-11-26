"""A small, dependency-free Markdown/MDX parser tailored to retrieval.

It understands YAML front matter, ATX headings, fenced code blocks (kept verbatim, so commands
are never lost), GFM pipe tables, block quotes / alerts and the usual MDX noise (imports, JSX
tags, HTML comments). The output is a list of sections carrying a heading breadcrumb.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

from .models import Block, Section, Table
from .tables import normalize_columns

_FENCE_OPEN = re.compile(r"^(\s*)(`{3,}|~{3,})\s*([^\s`{]*)")
_ATX = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)(?:\s+#+)?\s*$")
_DELIM_CELL = re.compile(r"^\s*:?-{1,}:?\s*$")
_FRONT = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.S)
_IMPORT = re.compile(
    r"""^\s*import\s+[^\n]*\bfrom\s+['"][^'"]+['"];?\s*$"""
    r"""|^\s*import\s+['"][^'"]+['"];?\s*$"""
    r"""|^\s*export\s+(?:default\s+)?(?:const|let|function|\{)"""
)
_ALERT = re.compile(r"^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$", re.I)
_CODE_SPAN = re.compile(r"(`+)(.+?)\1", re.S)
_JSX_TITLE = re.compile(r"""<([A-Z][\w.]*)\s[^<>]*?\btitle=["']([^"']*)["'][^<>]*?/?>""")
_TAG = re.compile(r"</?[A-Za-z][\w:.-]*(?:\s[^<>]*)?/?>")
_ESCAPED = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|<>~])")
_HEADING_ID = re.compile(r"\s*\{#[\w.:-]+\}\s*$")
_LINK_DEF = re.compile(r"""^\s{0,3}\[[^\]]+\]:\s+\S+(?:\s+["'(].*["')])?\s*$""")


@dataclass
class ParsedDoc:
    title: str
    sections: list[Section] = field(default_factory=list)


def clean_inline(text: str) -> str:
    """Strip Markdown / HTML / JSX decoration but keep code spans (identifiers matter)."""
    spans: list[str] = []

    def keep(m: re.Match) -> str:
        spans.append(m.group(0))
        return f"\x00{len(spans) - 1}\x00"

    text = _CODE_SPAN.sub(keep, text)
    text = re.sub(r"<(https?://[^>\s]+)>", r"\1", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", text)
    text = _JSX_TITLE.sub(lambda m: f"{m.group(2)}: ", text)
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.I)
    text = _TAG.sub("", text)
    text = html.unescape(text)
    text = _ESCAPED.sub(r"\1", text)
    text = re.sub(r"\*\*(\S(?:.*?\S)?)\*\*", r"\1", text)
    text = re.sub(r"(?<![\w*])\*(\S(?:[^*\n]*?\S)?)\*(?![\w*])", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], text)


def _clean_text_block(lines: list[str]) -> str:
    out: list[str] = []
    for line in lines:
        line = re.sub(r"^\s*>\s?", "", line.lstrip())  # indentation is layout (lists, JSX children), not meaning
        alert = _ALERT.match(line.strip())
        if alert:
            line = alert.group(1).capitalize() + ":"
        out.append(line.rstrip())
    return clean_inline("\n".join(out)).strip()


def _split_front_matter(src: str) -> tuple[dict[str, str], str]:
    m = _FRONT.match(src)
    if not m:
        return {}, src
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() and not key.startswith((" ", "\t", "-")):
            meta[key.strip().lower()] = value.strip().strip("\"'")
    return meta, src[m.end():]


def _split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", s)]


def _is_delim_row(delim: str, header: str) -> bool:
    cells = _split_row(delim)
    return bool(cells) and all(_DELIM_CELL.match(c) for c in cells) and len(cells) == len(_split_row(header))


def _parse_table(lines: list[str], i: int) -> tuple[Table, int]:
    cols = normalize_columns([clean_inline(c) for c in _split_row(lines[i])])
    rows: list[dict[str, str]] = []
    j = i + 2
    while (j < len(lines) and lines[j].strip() and "|" in lines[j]
           and not _FENCE_OPEN.match(lines[j]) and not _ATX.match(lines[j])):
        cells = (_split_row(lines[j]) + [""] * len(cols))[: len(cols)]
        rows.append({c: clean_inline(v) for c, v in zip(cols, cells)})
        j += 1
    return Table(columns=cols, rows=rows), j


def _dedent(code: list[str], n: int) -> str:
    if n <= 0:
        return "\n".join(code)
    return "\n".join(line[n:] if line[:n].strip() == "" else line for line in code)


class _Parser:
    def __init__(self, src: str) -> None:
        src = src.replace("\r\n", "\n").replace("\r", "\n")
        self.meta, src = _split_front_matter(src)
        self.lines = src.split("\n")
        self.sections: list[Section] = []
        self.stack: list[tuple[int, str]] = []
        self.cur = Section(heading="", level=0, path=(), blocks=[])
        self.para: list[str] = []
        self.title = self.meta.get("title", "")

    def flush_para(self) -> None:
        if self.para:
            text = _clean_text_block(self.para)
            if text:
                self.cur.blocks.append(Block("text", text=text))
            self.para = []

    def close_section(self) -> None:
        self.flush_para()
        if self.cur.blocks:
            self.sections.append(self.cur)

    def run(self) -> ParsedDoc:
        lines, n, i = self.lines, len(self.lines), 0
        while i < n:
            line = lines[i]
            stripped = line.strip()

            fence = _FENCE_OPEN.match(line)
            if fence:
                self.flush_para()
                indent, marker, lang = fence.groups()
                closer = re.compile(r"^\s*" + re.escape(marker[0]) + "{" + str(len(marker)) + r",}\s*$")
                j, code = i + 1, []
                while j < n and not closer.match(lines[j]):
                    code.append(lines[j])
                    j += 1
                text = _dedent(code, len(indent)).rstrip("\n")
                if text.strip():
                    self.cur.blocks.append(Block("code", text=text, lang=lang.lower()))
                i = j + 1
                continue

            if stripped.startswith("<!--"):
                while i < n and "-->" not in lines[i]:
                    i += 1
                i += 1
                continue

            if not self.para and (_IMPORT.match(line) or _LINK_DEF.match(line)):
                i += 1
                continue

            heading = _ATX.match(line)
            if heading:
                level = len(heading.group(1))
                text = clean_inline(_HEADING_ID.sub("", heading.group(2))).replace("`", "").strip()
                self.close_section()
                while self.stack and self.stack[-1][0] >= level:
                    self.stack.pop()
                self.stack.append((level, text))
                if not self.title and level == 1:
                    self.title = text
                self.cur = Section(heading=text, level=level, path=tuple(t for _, t in self.stack), blocks=[])
                i += 1
                continue

            if "|" in line and i + 1 < n and _is_delim_row(lines[i + 1], line):
                self.flush_para()
                table, i = _parse_table(lines, i)
                if table.rows:
                    self.cur.blocks.append(Block("table", table=table))
                continue

            if not stripped:
                self.flush_para()
            else:
                self.para.append(line)
            i += 1

        self.close_section()
        return ParsedDoc(title=self.title, sections=self.sections)


def parse_markdown(src: str) -> ParsedDoc:
    return _Parser(src).run()

"""Table normalisation, serialisation and row-level chunking.

Rows are serialised as ``Row N -> column: value; ...``. The structured rows are *also* kept in
the chunk payload, so the table-QA step never has to parse text back (a fragility of the
text-only round trip: a ';' inside a cell would break it).
"""
from __future__ import annotations

from dataclasses import dataclass

from .models import Table


def normalize_columns(cols: list[str]) -> list[str]:
    out: list[str] = []
    seen: dict[str, int] = {}
    for i, col in enumerate(cols):
        name = (col or "").strip() or f"col{i + 1}"
        key = name.lower()
        if key in seen:
            seen[key] += 1
            name = f"{name}_{seen[key]}"
        else:
            seen[key] = 1
        out.append(name)
    return out


def is_category(values: list[str], n_rows: int) -> bool:
    """True when the first column repeats a few values (a category) instead of being a key.

    Tables with fewer than 4 rows are never grouped: a chunk per row would only create noise.
    """
    if n_rows < 4:
        return False
    return 2 <= len(set(values)) <= min(50, n_rows // 2)


def serialize_row(idx: int, row: dict, columns: list[str]) -> str:
    pairs = "; ".join(f"{c}: {row[c]}" for c in columns if row.get(c))
    return f"Row {idx} -> {pairs}"


@dataclass
class TableChunkSpec:
    text: str
    rows: list[dict]          # each row keeps its 1-based original index under "_row"
    group: str | None


def _pack(header: list[str], rows: list[dict], columns: list[str], max_chars: int,
          group: str | None) -> list[TableChunkSpec]:
    """Pack rows into chunks of at most ``max_chars``, repeating the header in every chunk."""
    prefix = "\n".join(header)
    specs: list[TableChunkSpec] = []
    lines: list[str] = []
    cur: list[dict] = []
    size = len(prefix)
    for row in rows:
        line = serialize_row(row["_row"], row, columns)
        if cur and size + 1 + len(line) > max_chars:
            specs.append(TableChunkSpec(prefix + "\n" + "\n".join(lines), cur, group))
            lines, cur, size = [], [], len(prefix)
        lines.append(line)
        cur.append(row)
        size += 1 + len(line)
    if cur:
        specs.append(TableChunkSpec(prefix + "\n" + "\n".join(lines), cur, group))
    return specs


def table_to_chunks(table: Table, max_chars: int, caption_fallback: str = "") -> list[TableChunkSpec]:
    """Turn a table into one or more chunks.

    * If the first column is a *category* (few distinct values), every category gets its own
      chunk: focused vectors, and all rows needed to decide "the latest" stay together.
    * Otherwise the table is kept whole and only split by rows when it exceeds ``max_chars``.
    """
    columns = table.columns
    first = columns[0]
    caption = table.caption or caption_fallback
    head: list[str] = []
    if caption:
        head.append(f"Table: {caption}")
    head.append(f"Columns: {', '.join(columns)}.")
    rows = [{"_row": i, **{c: r.get(c, "") for c in columns}} for i, r in enumerate(table.rows, 1)]
    keys = [(r[first] or "").strip() or "(empty)" for r in rows]
    if is_category(keys, len(rows)):
        groups: dict[str, list[dict]] = {}
        for key, row in zip(keys, rows):
            groups.setdefault(key, []).append(row)
        specs: list[TableChunkSpec] = []
        for key, grp in groups.items():
            specs.extend(_pack(head + [f"{first}: {key}"], grp, columns, max_chars, key))
        return specs
    distinct = list(dict.fromkeys(keys))[:40]
    return _pack(head + [f"{first} values: {', '.join(distinct)}."], rows, columns, max_chars, None)

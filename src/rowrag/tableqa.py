"""Table question answering: the LLM plans a lookup, plain Python executes it.

Language models are unreliable at *selecting* one row of a large table and at *ordering* versions or
dates ("v1.10.0" vs "v1.9.0"). So the model only emits a small JSON plan (table, filters, operation).
Rows are then selected and ordered deterministically, from the structured rows stored in the index,
and the exact result reaches the generator as one extra "Table lookup" passage.

Safety properties
* the plan can only name a table that was offered to the model, and only existing columns count;
* a filter that matches nothing aborts the lookup (we never answer from a *different* row);
* ordering is typed (date / semantic version / number), pre-releases sort below their release.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .bm25 import BM25
from .fusion import interleave
from .index import Index
from .llm import LLM
from .models import Hit
from .prompts import extract_json, tableqa_messages
from .tables import serialize_row
from .text import fold, stem, tokenize, words

OPS = ("lookup", "first", "last", "count", "list")


@dataclass
class TableView:
    table_id: str
    caption: str
    columns: list[str]
    rows: list[dict]
    path: str
    url: str


class TableStore:
    """All rows of every table, merged back from the (possibly split) table chunks.

    It also keeps a tiny BM25 index over one "card" per table (breadcrumb, caption, column names and
    the values of the key column), so a table can be found by *what it is about* even when none of its
    row chunks made it into the retrieval pool: "latest release" matches a table of releases, not
    because a chunk of that table ranks well, but because the table is *called* releases.
    """

    def __init__(self, tables: dict[str, TableView]) -> None:
        self.tables = tables
        self._ids = list(tables)
        self._bm25 = BM25([tokenize(self.card(t)) for t in tables.values()])

    @staticmethod
    def card(view: TableView) -> str:
        keys = " ".join(r.get(view.columns[0], "") for r in view.rows[:80])
        return f"{view.path} {view.caption} {' '.join(view.columns)} {keys}"

    def search(self, query: str, n: int = 3) -> list[TableView]:
        return [self.tables[self._ids[i]] for i, _ in self._bm25.search(tokenize(query), n)]

    @classmethod
    def from_index(cls, index: Index) -> "TableStore":
        tables: dict[str, TableView] = {}
        for tid in index.table_ids():
            chunks = index.table_chunks(tid)
            rows: dict[int, dict] = {}
            for c in chunks:
                for row in c.table["rows"]:
                    rows[row["_row"]] = row
            first = chunks[0]
            tables[tid] = TableView(tid, first.table.get("caption") or first.heading, first.table["columns"],
                                    [rows[k] for k in sorted(rows)], first.path, first.url)
        return cls(tables)

    def get(self, table_id: str) -> TableView | None:
        return self.tables.get(table_id)


# --------------------------------------------------------------------------- #
# Typed ordering
# --------------------------------------------------------------------------- #
_DATE = re.compile(r"^\s*(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2}))?")
_SEMVER = re.compile(r"^\s*v?(\d+)\.(\d+)(?:\.(\d+))?(?:[-+]([0-9A-Za-z.+\-]+))?\s*$")
_NUMBER = re.compile(r"^\s*[-+]?\d+(?:[.,]\d+)?\s*$")


def _pre_key(pre: str) -> tuple:
    return tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"[.\-+]", pre) if p)


def sort_key(value: str, kind: str) -> tuple | None:
    """Comparable key for ``value`` under ``kind`` ('date' | 'version' | 'number'), or None."""
    if kind == "date":
        m = _DATE.match(value or "")
        return tuple(int(g or 0) for g in m.groups()) if m else None
    if kind == "version":
        m = _SEMVER.match(value or "")
        if not m:
            return None
        major, minor, patch, pre = m.groups()
        # a release outranks its own pre-releases (v2.0.0 > v2.0.0-rc1)
        return (int(major), int(minor), int(patch or 0), 0 if pre else 1, _pre_key(pre or ""))
    if kind == "number":
        return (float(value.replace(",", ".")),) if value and _NUMBER.match(value) else None
    return None


def column_kind(values: list[str]) -> str | None:
    present = [v for v in values if (v or "").strip()]
    if not present:
        return None
    for kind in ("date", "version", "number"):
        if sum(sort_key(v, kind) is not None for v in present) >= 0.8 * len(present):
            return kind
    return None


_DATE_NAME = re.compile(r"date|time|released|published|created|updated|fecha", re.I)


def pick_sort_column(view: TableView, requested: str | None) -> tuple[str, str] | None:
    """The (column, kind) used for first/last: the requested column if orderable, else a date, else a version."""
    wanted = resolve_column(view.columns, requested) if requested else None
    candidates = ([wanted] if wanted else []) + [c for c in view.columns if c != wanted]
    kinds = {c: column_kind([r.get(c, "") for r in view.rows]) for c in candidates}
    if wanted and kinds[wanted]:
        return wanted, kinds[wanted]
    for rank in (lambda c, k: k == "date" and _DATE_NAME.search(c), lambda c, k: k == "date",
                 lambda c, k: k == "version"):
        for col, kind in kinds.items():
            if kind and rank(col, kind):
                return col, kind
    return None


# --------------------------------------------------------------------------- #
# Row matching
# --------------------------------------------------------------------------- #
def _norm(s: str) -> str:
    return " ".join(fold(s).replace("`", " ").replace('"', " ").replace("'", " ").split())


def _tokens(s: str) -> set[str]:
    return {stem(w) for w in words(s)}


def resolve_column(columns: list[str], name: str | None) -> str | None:
    if not name:
        return None
    target = _norm(name)
    for col in columns:
        if _norm(col) == target:
            return col
    for col in columns:
        if target and (target in _norm(col) or _norm(col) in target):
            return col
    return None


def match_rows(rows: list[dict], column: str | None, value: str, columns: list[str]) -> tuple[list[dict], str]:
    """Progressive matching: exact -> same token set -> substring -> all tokens contained."""
    target, target_tokens = _norm(value), _tokens(value)
    if not target:
        return [], "empty"
    cols = [column] if column else columns

    def cells(row):
        return [row.get(c, "") or "" for c in cols]

    levels = (
        ("exact", lambda cell: _norm(cell) == target),
        ("tokens", lambda cell: bool(target_tokens) and _tokens(cell) == target_tokens),
        ("substring", lambda cell: len(_norm(cell)) >= 2 and (target in _norm(cell) or _norm(cell) in target)),
        ("subset", lambda cell: bool(target_tokens) and target_tokens <= _tokens(cell)),
    )
    for name, test in levels:
        hit = [r for r in rows if any(test(c) for c in cells(r))]
        if hit:
            return hit, name
    return [], "none"


# --------------------------------------------------------------------------- #
# Plan execution
# --------------------------------------------------------------------------- #
_PRE_COLUMN = re.compile(r"pre-?release|draft", re.I)
_PRE_WORDS = re.compile(r"pre-?release|\brc\d*\b|beta|alpha|preview|nightly|candidate|draft", re.I)
_FALSY = {"", "no", "false", "0", "-", "n", "none"}


@dataclass
class TableResult:
    view: TableView
    op: str
    rows: list[dict]
    matched: int
    filters: list[dict] = field(default_factory=list)
    sort: tuple[str, str] | None = None
    notes: list[str] = field(default_factory=list)


def execute_plan(view: TableView, plan: dict, question: str, *, window: int = 8) -> TableResult | None:
    op = plan.get("op") if plan.get("op") in OPS else "lookup"
    try:
        limit = max(1, min(window, int(plan.get("limit") or window)))
    except (TypeError, ValueError):
        limit = window
    rows = list(view.rows)
    applied: list[dict] = []
    notes: list[str] = []
    raw_filters = plan.get("filters") if isinstance(plan.get("filters"), list) else []
    for f in raw_filters:
        if not isinstance(f, dict) or not str(f.get("value", "")).strip():
            continue
        column = resolve_column(view.columns, f.get("column"))
        matched, level = match_rows(rows, column, str(f["value"]), view.columns)
        if not matched:
            return None
        rows = matched
        applied.append({"column": column or "*", "value": str(f["value"]), "match": level})
    if op == "lookup" and not applied:
        return None

    sort: tuple[str, str] | None = None
    if op in ("first", "last"):
        sort = pick_sort_column(view, plan.get("sort_by"))
        if sort is None:
            return None
        filtered_cols = {a["column"] for a in applied}
        if not _PRE_WORDS.search(question):
            for col in view.columns:
                if _PRE_COLUMN.search(col) and col not in filtered_cols:
                    stable = [r for r in rows if fold(r.get(col, "") or "") in _FALSY]
                    if stable and len(stable) < len(rows):
                        rows = stable
                        notes.append(f"excluded pre-releases via '{col}'")
        column, kind = sort
        keyed = [(sort_key(r.get(column, ""), kind), r) for r in rows]
        keyed = [(k, r) for k, r in keyed if k is not None]
        if not keyed:
            return None
        keyed.sort(key=lambda kr: kr[0], reverse=(op == "last"))
        return TableResult(view, op, [r for _, r in keyed[:limit]], len(keyed), applied, sort, notes)
    return TableResult(view, op, rows[:limit], len(rows), applied, None, notes)


def render_result(res: TableResult) -> str:
    v = res.view
    head = [f"Table: {v.caption}" if v.caption else "Table", f"Columns: {', '.join(v.columns)}."]
    if res.op == "count":
        what = "; ".join(f"{a['column']} = {a['value']}" for a in res.filters) or "all rows"
        head.append(f"Computed: number of rows where {what} = {res.matched}.")
    elif res.sort:
        word = "latest (highest)" if res.op == "last" else "earliest (lowest)"
        head.append(f"Computed: rows ordered by {res.sort[0]} ({res.sort[1]}), {word} first; "
                    f"{res.matched} rows considered.")
    elif res.filters:
        what = "; ".join(f"{a['column']} = {a['value']}" for a in res.filters)
        head.append(f"Computed: rows where {what} ({res.matched} matching).")
    else:
        head.append(f"Computed: first {len(res.rows)} rows.")
    head.extend(f"Note: {n}." for n in res.notes)
    lines = [serialize_row(r["_row"], r, v.columns) for r in res.rows]
    return "\n".join(head + lines)


# --------------------------------------------------------------------------- #
# Stage entry point
# --------------------------------------------------------------------------- #
@dataclass
class TableOutcome:
    used: bool
    title: str = ""
    url: str = ""
    text: str = ""
    plan: dict | None = None
    note: str = ""
    candidates: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


def candidate_tables(store: TableStore, hits: list[Hit], question: str, limit: int = 3) -> list[TableView]:
    """Tables to offer the planner: those whose chunks were retrieved, interleaved with the tables whose
    *card* matches the question. Interleaving keeps both sources represented under the cap."""
    from_hits: list[str] = []
    for h in hits:
        tid = h.chunk.table["table_id"] if h.chunk.table else None
        if tid and tid not in from_hits and store.get(tid):
            from_hits.append(tid)
    from_cards = [v.table_id for v in store.search(question, limit)]
    return [store.tables[t] for t in interleave(from_hits, from_cards)[:limit]]


def _catalog(views: list[TableView]) -> list[dict]:
    out = []
    for v in views:
        samples = [serialize_row(r["_row"], r, v.columns) for r in v.rows[:2]]
        out.append({"id": v.table_id, "caption": v.caption or v.path, "columns": v.columns,
                    "n_rows": len(v.rows), "samples": samples})
    return out


def answer_from_tables(llm: LLM, store: TableStore, question: str, hits: list[Hit], *,
                       window: int = 8, max_tables: int = 3) -> TableOutcome:
    """Plan + execute a table lookup. Never raises; ``used=False`` means 'no table evidence'."""
    views = candidate_tables(store, hits, question, max_tables)
    if not views:
        return TableOutcome(False, note="no table matches the question")
    outcome = TableOutcome(False, candidates=[v.table_id for v in views])
    try:
        reply = llm.complete(tableqa_messages(question, _catalog(views)), task="tableqa", temperature=0.0,
                             max_tokens=220, json_mode=True)
    except Exception as exc:  # fail-open: the normal passages still go to the generator
        outcome.note = f"llm error: {exc}"
        return outcome
    outcome.prompt_tokens, outcome.completion_tokens = reply.prompt_tokens, reply.completion_tokens
    plan = extract_json(reply.text)
    if not plan:
        outcome.note = "unparseable plan"
        return outcome
    outcome.plan = plan
    chosen = next((v for v in views if v.table_id == plan.get("table")), None)
    if chosen is None:
        outcome.note = "model chose no table" if not plan.get("table") else "model chose a table that was not offered"
        return outcome
    result = execute_plan(chosen, plan, question, window=window)
    if result is None or not result.rows and result.op != "count":
        outcome.note = "plan matched no rows"
        return outcome
    outcome.used = True
    outcome.title = f"Table lookup: {chosen.caption or chosen.path} ({chosen.path})"
    outcome.url = chosen.url
    outcome.text = render_result(result)
    return outcome

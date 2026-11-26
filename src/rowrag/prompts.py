"""Every prompt in one place, versioned, plus the parsers for their outputs.

Design rules
------------
* One system prompt per task; instructions are short, numbered and testable.
* Prompts are in English (small open models follow English instructions best); the *answer* language
  is a parameter, so a Spanish question gets a Spanish answer from an English corpus.
* Structured tasks (rerank, table plan, expansions) answer in JSON and are parsed tolerantly; a
  failed parse never breaks the pipeline, it only skips that stage.
* Abstention uses a sentinel token rather than free text, so it can be detected reliably and then
  rendered in the user's language.
"""
from __future__ import annotations

import json
import re

from .models import Passage
from .text import LANG_NAMES

PROMPT_VERSION = "1"
NO_ANSWER = "[[NO_ANSWER]]"

ABSTAIN_MESSAGES = {
    "en": "I couldn't find this in the documentation.",
    "es": "No he encontrado esto en la documentación.",
    "fr": "Je n'ai pas trouvé cette information dans la documentation.",
    "pt": "Não encontrei isso na documentação.",
}

CONTEXT_MARK = "### Context"
QUESTION_MARK = "### Question"


def abstention(lang: str | None) -> str:
    return ABSTAIN_MESSAGES.get(lang or "en", ABSTAIN_MESSAGES["en"])


def lang_name(code: str | None) -> str:
    return LANG_NAMES.get(code or "en", "English")


# --------------------------------------------------------------------------- #
# Prompt builders
# --------------------------------------------------------------------------- #
def translate_messages(question: str, target: str) -> list[dict]:
    system = (
        f"Translate the user's search question into {lang_name(target)}. Keep product names, identifiers, "
        "option names, file names, commands and version numbers exactly as written. "
        "Output only the translation: no quotes, no comments."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def expand_messages(question: str, n: int, target: str) -> list[dict]:
    system = (
        "You write alternative search queries for a technical documentation search engine. "
        f"Given a question, write {n} short queries in {lang_name(target)} that use different wording or "
        "synonyms the documentation itself might use (for example 'default' and 'initial value', "
        "'raise' and 'increase'). Keep identifiers, option names and version numbers exactly as written. "
        'Reply with JSON only: {"queries": ["...", "..."]}'
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def rerank_messages(question: str, items: list[tuple[int, str]], keep: int) -> list[dict]:
    system = (
        "You are a relevance judge for a documentation search engine. Given a question and numbered "
        "passages, return the numbers of the passages that best help answer the question, most useful "
        "first. A passage that contains the exact answer (a value, a command, a table row) is better than "
        f"one that only discusses the topic. Return at most {keep} numbers and use only numbers shown. "
        'Reply with JSON only: {"ranking": [3, 1, 7]}'
    )
    body = "\n".join(f"[{n}] {snippet}" for n, snippet in items)
    user = f"Question: {question}\n\nPassages:\n{body}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def tableqa_messages(question: str, catalog: list[dict]) -> list[dict]:
    system = (
        "You turn a question into a lookup on ONE of the tables listed, or decide that no table helps. "
        "Reply with JSON only, using this schema:\n"
        '{"table": "<table id>" or null, "filters": [{"column": "<column name>", "value": "<text>"}], '
        '"op": "lookup" | "first" | "last" | "count" | "list", "sort_by": "<column name>" or null, '
        '"limit": <integer 1-8>}\n'
        "Rules:\n"
        "1. Use only the table ids and column names shown.\n"
        "2. 'filters' select rows by a value the question mentions or implies (for example the option "
        "name). Leave 'filters' empty to consider every row.\n"
        "3. 'last' with sort_by set to the date column (or the version column when there is no date) answers "
        "latest / newest / most recent; 'first' answers oldest / earliest; 'count' answers how many; "
        "'lookup' returns the matching rows; 'list' returns up to 'limit' rows.\n"
        '4. If no table is relevant, reply {"table": null}.'
    )
    parts = []
    for entry in catalog:
        samples = "\n".join(f"    {s}" for s in entry.get("samples", []))
        parts.append(f"- id: {entry['id']}\n  caption: {entry['caption']}\n"
                     f"  columns: {', '.join(entry['columns'])}\n  rows: {entry['n_rows']}\n  sample rows:\n{samples}")
    user = f"Question: {question}\n\nTables:\n" + "\n".join(parts)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def format_context(passages: list[Passage]) -> str:
    return "\n\n".join(f"[{p.n}] {p.title}\n{p.text}" for p in passages)


def answer_messages(question: str, passages: list[Passage], lang: str | None) -> list[dict]:
    language_rule = (f"Write the answer in {lang_name(lang)}." if lang
                     else "Write the answer in the language of the question.")
    system = (
        "You are a documentation assistant. Answer the question using ONLY the numbered context passages.\n"
        "Rules:\n"
        "1. Ground every claim in the context and cite it as [n] right after the claim. "
        "Never cite a passage you did not use.\n"
        f"2. If the context does not contain the answer, reply with exactly {NO_ANSWER} and nothing else. "
        "Do not guess and do not use outside knowledge.\n"
        "3. Copy identifiers, commands, option names, versions, dates and numbers exactly as written; "
        "never round or convert them.\n"
        "4. A passage titled 'Table lookup' is an exact result computed from a table; "
        "trust it over prose when they disagree.\n"
        "5. Lead with the answer, then add only the detail that is needed. "
        "Use a fenced code block for commands or configuration.\n"
        f"6. {language_rule}"
    )
    user = f"{CONTEXT_MARK}\n{format_context(passages)}\n\n{QUESTION_MARK}\n{question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def condense_messages(history: list[tuple[str, str]], question: str) -> list[dict]:
    system = (
        "Rewrite the user's last message as a standalone question, using the conversation for context. "
        "Keep its language and keep identifiers exactly as written. If it is already standalone, return it "
        "unchanged. Output only the question."
    )
    convo = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-3:])
    user = f"Conversation:\n{convo}\n\nLast message: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------- #
# Parsers
# --------------------------------------------------------------------------- #
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


def extract_json(text: str) -> dict | None:
    """Parse a JSON object from a model reply, tolerating code fences and surrounding prose."""
    text = _FENCE.sub("", (text or "").strip())
    for candidate in (text, text[text.find("{"):text.rfind("}") + 1] if "{" in text else ""):
        if not candidate:
            continue
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def is_abstention(text: str) -> bool:
    """The sentinel alone (or with a few stray words) means 'not in the documentation'."""
    return NO_ANSWER in text and len(text.replace(NO_ANSWER, "").strip()) < 40


def strip_sentinel(text: str) -> str:
    return text.replace(NO_ANSWER, "").strip()


_PASSAGE = re.compile(r"(?ms)^\[(\d+)\] (.*?)\n(.*?)(?=^\[\d+\] |\Z)")


def parse_answer_prompt(user_content: str) -> tuple[str, list[Passage]]:
    """Inverse of ``answer_messages`` (used by the model-free ExtractiveLLM and by tests)."""
    head, _, question = user_content.partition(f"\n\n{QUESTION_MARK}\n")
    context = head.partition(f"{CONTEXT_MARK}\n")[2]
    passages = [Passage(int(n), title.strip(), "", body.strip()) for n, title, body in _PASSAGE.findall(context)]
    return question.strip(), passages

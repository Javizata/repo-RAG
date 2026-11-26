"""Text normalisation, tokenisation and a small language detector (stdlib only).

Design notes
------------
* Accents are folded (NFKD) so "versión" and "version" match; the original
  regex-based approach used to split accented words into fragments.
* The stemmer folds plural / silent-e variants to the same skeleton
  ("release"/"releases", "cache"/"caches", "size"/"sizes" ...). It is deliberately
  tiny and deterministic; swap in a Snowball stemmer if you need more.
* Identifier-like tokens ("num_ctx", "OLLAMA_HOST", "v0.5.0", "gpt-4o") are kept
  whole *and* split, so exact identifiers rank high without losing their parts.
"""
from __future__ import annotations

import re
import unicodedata

TOKENIZER_VERSION = 1

_COMBINING = re.compile(r"[\u0300-\u036f]")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_WORD = re.compile(r"[a-z0-9]+")
_COMPOUND = re.compile(r"[a-z0-9]+(?:[_.\-/][a-z0-9]+)+")

# Singular nouns that end in "s" and must not be stripped.
_KEEP_S = {
    "status", "bonus", "virus", "corpus", "campus", "focus", "plus", "bias",
    "alias", "canvas", "atlas", "lens", "gas", "bus", "kubernetes",
}


def fold(text: str) -> str:
    """Lowercase and strip accents."""
    return _COMBINING.sub("", unicodedata.normalize("NFKD", text)).lower()


def stem(token: str) -> str:
    """Fold plural and silent-e variants to a common skeleton."""
    n = len(token)
    if n <= 3 or not token.isalpha():
        return token
    if token.endswith("ies") and n > 4:
        token = token[:-3] + "y"
    elif token.endswith("es") and n > 4:
        token = token[:-2]
    elif (
        token.endswith("s")
        and token not in _KEEP_S
        and not token.endswith(("ss", "ous", "ius", "sis", "xis"))
    ):
        token = token[:-1]
    if len(token) > 3 and token.endswith("e"):
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Tokens used by BM25: stemmed words plus whole identifier-like compounds."""
    tokens = [stem(t) for t in _WORD.findall(fold(_CAMEL.sub(" ", text)))]
    tokens.extend(_COMPOUND.findall(fold(text)))
    return tokens


def words(text: str) -> list[str]:
    """Folded, unstemmed words (for stopword / language logic)."""
    return _WORD.findall(fold(text))


def approx_tokens(n_chars: int) -> int:
    """Conservative chars-per-token estimate (about 3 for English technical text)."""
    return int(n_chars / 3)


# --------------------------------------------------------------------------- #
# Language detection (EN / ES / FR / PT) - heuristic, good enough for routing.
# --------------------------------------------------------------------------- #
LANG_NAMES = {"en": "English", "es": "Spanish", "fr": "French", "pt": "Portuguese"}

_STOP = {
    "en": "the of and to in is that for it as with be by on not this are or from at which but have an can "
          "you your will if when how what where who why does do".split(),
    "es": "de la que el en y los las del se por un para con una es su al lo como mas pero sus le ya o este "
          "si porque esta entre cuando muy sin sobre tambien hasta hay donde quien desde todo nos cual cuales "
          "cuanto cuantos puedo puedes debo".split(),
    "fr": "le la les des du de un une et est en que qui pour dans par sur au aux avec ce cette ces pas plus "
          "comment quel quelle quels quelles ou ne je tu il elle nous vous ils peut peux".split(),
    "pt": "o a os as de do da dos das um uma e em que para com por nao mais como qual quais voce sao ou se "
          "na no nas nos ao aos pelo pela quando onde quem quanto posso pode".split(),
}
_STOP_SETS = {lang: set(ws) for lang, ws in _STOP.items()}
STOPWORDS = frozenset().union(*_STOP_SETS.values())


def detect_language(text: str) -> str | None:
    """Return 'en' | 'es' | 'fr' | 'pt', or None when the text is too short or ambiguous."""
    low = text.lower()
    scores = {lang: 0.0 for lang in _STOP_SETS}
    scores["es"] += 3 * sum(low.count(c) for c in "ñ¿¡")
    scores["pt"] += 3 * sum(low.count(c) for c in "ãõ")
    scores["pt"] += 1.5 * low.count("ç")
    scores["fr"] += 1.5 * low.count("ç")
    scores["fr"] += min(3, sum(low.count(c) for c in "èêâîôûùœ"))
    for raw in re.findall(r"[a-zà-ÿ]+", low):
        if raw == "é":
            scores["pt"] += 1.5
        folded = fold(raw)
        for lang, stop in _STOP_SETS.items():
            if folded in stop:
                scores[lang] += 1
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    (best, best_score), (_, second_score) = ranked[0], ranked[1]
    if best_score < 2 or best_score < 1.3 * second_score:
        return None
    return best

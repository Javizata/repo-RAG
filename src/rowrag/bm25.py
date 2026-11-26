"""Okapi BM25 over an inverted index (document frequencies are computed once, not per query)."""
from __future__ import annotations

import math
from collections import Counter


class BM25:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.n_docs = len(docs_tokens)
        self.doc_len = [len(t) for t in docs_tokens]
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, tokens in enumerate(docs_tokens):
            for term, tf in Counter(tokens).items():
                self.postings.setdefault(term, []).append((i, tf))
        # Lucene-style IDF: always >= 0
        self.idf = {
            term: math.log(1 + (self.n_docs - len(post) + 0.5) / (len(post) + 0.5))
            for term, post in self.postings.items()
        }

    def search(self, query_tokens: list[str], n: int = 20) -> list[tuple[int, float]]:
        """Top-n (doc index, score). Repeated query terms count repeatedly (query tf)."""
        if not self.n_docs or not self.avgdl:
            return []
        scores: dict[int, float] = {}
        for term in query_tokens:
            post = self.postings.get(term)
            if not post:
                continue
            idf = self.idf[term]
            for i, tf in post:
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] = scores.get(i, 0.0) + idf * tf * (self.k1 + 1) / norm
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:n]

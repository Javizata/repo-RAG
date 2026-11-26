"""Rank fusion helpers.

``rrf`` is Reciprocal Rank Fusion (Cormack et al., 2009). It is robust, but it can bury a strong
hit that only ONE retriever finds: rank 1 in a single list scores 1/61 = 0.0164, less than rank 10
in both lists (2/70 = 0.0286). The default pipeline therefore takes the *union* of the candidate
lists and lets a reranker order them; RRF stays as the LLM-free baseline.
"""
from __future__ import annotations


def rrf(rank_lists: list[list[str]], k: int = 60, weights: list[float] | None = None) -> dict[str, float]:
    weights = weights or [1.0] * len(rank_lists)
    scores: dict[str, float] = {}
    for ids, w in zip(rank_lists, weights):
        for rank, item in enumerate(ids, 1):
            scores[item] = scores.get(item, 0.0) + w / (k + rank)
    return scores


def union(*lists: list[str]) -> list[str]:
    """Concatenate lists keeping the first occurrence of every id."""
    seen: set[str] = set()
    out: list[str] = []
    for ids in lists:
        for item in ids:
            if item not in seen:
                seen.add(item)
                out.append(item)
    return out


def interleave(*lists: list[str]) -> list[str]:
    """Round-robin union: rank 1 of every list, then rank 2 of every list, ... (first occurrence wins).

    Truncating this order at a cap never starves a retriever, unlike plain concatenation where the
    first list could fill the whole budget.
    """
    seen: set[str] = set()
    out: list[str] = []
    for rank in range(max((len(ids) for ids in lists), default=0)):
        for ids in lists:
            if rank < len(ids) and ids[rank] not in seen:
                seen.add(ids[rank])
                out.append(ids[rank])
    return out

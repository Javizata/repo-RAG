"""Connector contract.

A connector turns an external system into ``SourceDocument`` objects (Markdown + provenance).
Adding a new source means writing one class with ``documents()`` and ``describe()``; nothing
downstream (chunking, indexing, retrieval, generation) knows where the text came from.
"""
from __future__ import annotations

from typing import Protocol

from ..models import SourceDocument


class ConnectorError(RuntimeError):
    """The source could not be read (bad arguments, missing permissions, rate limit...)."""


class Connector(Protocol):
    kind: str

    def documents(self, progress=None) -> list[SourceDocument]: ...
    def describe(self) -> dict: ...

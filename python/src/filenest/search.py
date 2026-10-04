"""Search use case: text query to ranked CIDs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from filenest.sdk import Float32Array
from filenest.sdk.node import SearchResult


class QueryEmbedder(Protocol):
    """Port to the embedding service, query side."""

    def embed_query(self, text: str) -> Float32Array:
        """Return E(q), shape ``(dim,)``."""
        ...


class SearchNode(Protocol):
    """Port to the local peer, read side."""

    def search(
        self,
        embedding: Float32Array,
        *,
        threshold: float | None = None,
        limit: int = 0,
        shrink: Sequence[float] = (),
    ) -> SearchResult:
        """Return the indexed objects with similarity >= ``threshold`` (None:
        the network default cos(beta0)), at most ``limit`` (0: all), using
        per-depth shrink factors ``shrink`` (empty: the peer's defaults)."""
        ...


class Searcher:
    """Semantic search (paper Section 4.7): embed the query text on the
    query side of the model, then search the network with it."""

    def __init__(self, embedder: QueryEmbedder, node: SearchNode) -> None:
        self._embedder = embedder
        self._node = node

    def search(self, text: str, *, threshold: float | None = None, limit: int = 0) -> SearchResult:
        """Return the indexed objects matching ``text``, highest similarity
        first; ``threshold`` and ``limit`` as in ``SearchNode.search``."""
        if not text.strip():
            raise ValueError("empty query")
        embedding = self._embedder.embed_query(text)
        return self._node.search(embedding, threshold=threshold, limit=limit)

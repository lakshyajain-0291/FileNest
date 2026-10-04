"""Ingest use case: put a file into IPFS and index it in FileNest."""

from __future__ import annotations

import enum
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from filenest.extract import ExtractorRegistry
from filenest.sdk import Float32Array
from filenest.sdk.storage import ContentStore


class DocumentEmbedder(Protocol):
    """Port to the embedding service, document side."""

    def embed_documents(self, texts: Sequence[str]) -> Float32Array:
        """Return E(f) for each text, shape ``(len(texts), dim)``."""
        ...


class IndexingNode(Protocol):
    """Port to the local peer, write side."""

    def deduplicate(self, cid: str) -> bool:
        """Report whether ``cid`` is already indexed (and register this peer
        as an origin of it)."""
        ...

    def index(self, cid: str, embedding: Float32Array) -> bytes:
        """Index ``(cid, embedding)``; return the leaf key."""
        ...


class IngestStatus(enum.Enum):
    """Outcome of ingesting one file."""

    INDEXED = "indexed"
    """The content was new and has been embedded and indexed."""
    DUPLICATE = "duplicate"
    """The content was already indexed; this peer became an origin of it."""


@dataclass(frozen=True, slots=True)
class IngestResult:
    """What happened to one ingested file."""

    path: Path
    cid: str
    status: IngestStatus


class Ingestor:
    """Adds files to FileNest (paper Sections 4.5 and 5.2).

    The order is chosen so that each step happens only when it is needed:
    text is extracted first, so unsupported content fails before anything is
    uploaded; the content is then stored to obtain its CID; deduplication by
    CID comes before embedding, so content already in the network costs
    neither a model inference nor an index insertion.
    """

    def __init__(
        self,
        store: ContentStore,
        embedder: DocumentEmbedder,
        node: IndexingNode,
        extractor: ExtractorRegistry,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._node = node
        self._extractor = extractor

    def add(self, path: Path) -> IngestResult:
        """Ingest the file at ``path``: read, extract, store, deduplicate and,
        if the content is new, embed and index it."""
        data = path.read_bytes()
        text = self._extractor.extract(path, data)
        cid = self._store.add(data, path.name)
        if self._node.deduplicate(cid):
            return IngestResult(path=path, cid=cid, status=IngestStatus.DUPLICATE)
        embedding = self._embedder.embed_documents([text]).reshape(-1)
        self._node.index(cid, embedding)
        return IngestResult(path=path, cid=cid, status=IngestStatus.INDEXED)

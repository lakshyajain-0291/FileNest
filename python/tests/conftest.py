"""Shared test doubles for the client layer: in-memory fakes of the three
ports (node, embedder, content store) and an in-process gRPC server.

pytest runs with ``--import-mode=importlib``, so test modules cannot import
helper modules; the fakes are therefore provided as fixtures.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterator, Sequence
from concurrent import futures
from typing import Any

import grpc
import numpy as np
import pytest

from filenest.sdk.embedder import ModelInfo
from filenest.sdk.node import Match, NodeStatus, Parameters, SearchResult

MODEL = "test-model"
DIMENSION = 8


class _Closing:
    """Context-manager behaviour of the SDK clients, for the CLI's connectors."""

    closed = False

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.closed = True


class FakeStore(_Closing):
    """Content store keyed by a SHA-256 based pseudo-CID."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.added: list[str] = []

    def add(self, data: bytes, name: str) -> str:
        cid = "bafk" + hashlib.sha256(data).hexdigest()[:32]
        self.objects[cid] = data
        self.added.append(name)
        return cid

    def cat(self, cid: str) -> bytes:
        return self.objects[cid]


class FakeEmbedder(_Closing):
    """Deterministic embedder: a text maps to a pseudo-random unit vector
    seeded by its hash, on both sides, so a document's text finds it."""

    def __init__(self) -> None:
        self.model = MODEL
        self.dimension = DIMENSION
        self.documents: list[str] = []
        self.queries: list[str] = []

    def vector(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
        v = np.random.default_rng(seed).normal(size=self.dimension)
        return (v / np.linalg.norm(v)).astype(np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.documents.extend(texts)
        return np.stack([self.vector(t) for t in texts])

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        self.queries.extend(texts)
        return np.stack([self.vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_queries([text])[0]

    def model_info(self) -> ModelInfo:
        return ModelInfo(self.model, self.dimension, ("text",), 512)


class FakeNode(_Closing):
    """Brute-force index: answers are exact whatever the shrink factors."""

    def __init__(self, parameters: Parameters) -> None:
        self.parameters = parameters
        self.entries: dict[str, np.ndarray] = {}
        self.deduplicated: list[str] = []
        self.searches: list[dict[str, Any]] = []

    def deduplicate(self, cid: str) -> bool:
        self.deduplicated.append(cid)
        return cid in self.entries

    def index(self, cid: str, embedding: np.ndarray) -> bytes:
        self.entries[cid] = embedding
        return b"leaf:" + cid.encode()

    def search(
        self,
        embedding: np.ndarray,
        *,
        threshold: float | None = None,
        limit: int = 0,
        shrink: Sequence[float] = (),
    ) -> SearchResult:
        self.searches.append({"threshold": threshold, "limit": limit, "shrink": tuple(shrink)})
        theta = math.cos(self.parameters.beta0) if threshold is None else threshold
        scored = [(float(np.dot(embedding, e)), cid) for cid, e in self.entries.items()]
        matches = sorted(
            (Match(cid, sim, ("peer-1",)) for sim, cid in scored if sim >= theta),
            key=lambda m: (-m.similarity, m.cid),
        )
        return SearchResult(tuple(matches[:limit] if limit else matches), True, 0)

    def status(self) -> NodeStatus:
        return NodeStatus("peer-1", 2, self.parameters, 4, 3, len(self.entries))


@pytest.fixture
def network_parameters() -> Parameters:
    return Parameters(
        model=MODEL,
        dimension=DIMENSION,
        max_depth=2,
        alpha=(1.0, 0.5),
        beta0=0.5,
        replication=1,
        shrink=(1.0, 1.0),
    )


@pytest.fixture
def fake_store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def fake_node(network_parameters: Parameters) -> FakeNode:
    return FakeNode(network_parameters)


@pytest.fixture
def serve() -> Iterator[Callable[[Callable[[Any, grpc.Server], None], Any], str]]:
    """Start servicers on in-process gRPC servers at 127.0.0.1:0; returns
    ``start(add_servicer_to_server, servicer) -> address``."""
    servers: list[grpc.Server] = []

    def start(register: Callable[[Any, grpc.Server], None], servicer: Any) -> str:
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        register(servicer, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        servers.append(server)
        return f"127.0.0.1:{port}"

    yield start
    for server in servers:
        server.stop(None)

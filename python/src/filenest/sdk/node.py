"""Client for the local FileNest peer (filenestd, node.v1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from filenest.api.node.v1 import node_pb2, node_pb2_grpc
from filenest.sdk import Float32Array, GrpcClient


@dataclass(frozen=True, slots=True)
class Match:
    """One search result: an indexed object within the match radius."""

    cid: str
    similarity: float
    origins: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Answer of a search, highest similarity first.

    ``complete`` is False when some branch did not answer before the
    deadline; the matches are then a subset of the full answer.
    """

    matches: tuple[Match, ...]
    complete: bool
    failed_branches: int


@dataclass(frozen=True, slots=True)
class Parameters:
    """Network-wide parameters from the genesis file plus the peer's query
    defaults. Angles are radians; ``alpha`` and ``shrink`` hold depth d at
    index d-1."""

    model: str
    dimension: int
    max_depth: int
    alpha: tuple[float, ...]
    beta0: float
    replication: int
    shrink: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class NodeStatus:
    """Identity, parameters and hosted index state of a peer."""

    peer_id: str
    connected_peers: int
    parameters: Parameters
    root_vectors: int
    hosted_nodes: int
    hosted_entries: int


class NodeClient(GrpcClient):
    """gRPC client of the local peer's control API.

    Every call carries a deadline (``timeout`` seconds unless overridden per
    search): ``index`` waits for the leaf's confirmation and would otherwise
    block indefinitely on a partitioned network.
    """

    def __init__(self, address: str, *, timeout: float = 30.0) -> None:
        super().__init__("node", address, timeout)
        self._stub = node_pb2_grpc.NodeServiceStub(self._channel)  # type: ignore[no-untyped-call]

    def deduplicate(self, cid: str) -> bool:
        """Report whether ``cid`` is already indexed in the network; if so the
        peer has registered itself as an additional origin and the caller
        must not index it again (paper Section 5.2)."""
        response: node_pb2.DeduplicateResponse = self._call(
            self._stub.Deduplicate, node_pb2.DeduplicateRequest(cid=cid), None
        )
        return response.duplicate

    def index(self, cid: str, embedding: Float32Array) -> bytes:
        """Index ``(cid, embedding)`` with this peer as origin and return the
        key of the leaf tagging vector that stores it."""
        request = node_pb2.IndexRequest(cid=cid, embedding=embedding.tolist())
        response: node_pb2.IndexResponse = self._call(self._stub.Index, request, None)
        return response.leaf_key

    def search(
        self,
        embedding: Float32Array,
        *,
        threshold: float | None = None,
        limit: int = 0,
        shrink: Sequence[float] = (),
        timeout: float | None = None,
    ) -> SearchResult:
        """Return the objects with cosine similarity >= ``threshold``
        (default cos(beta0)) to ``embedding``, at most ``limit`` of them
        (0: all). ``shrink`` overrides the peer's per-depth shrink factors
        lambda_1..lambda_D; empty keeps them. The node ends the search
        shortly before the deadline so a late branch yields a partial
        (incomplete) answer rather than an error."""
        request = node_pb2.SearchRequest(embedding=embedding.tolist(), limit=limit, shrink=shrink)
        if threshold is not None:
            request.threshold = threshold
        response: node_pb2.SearchResponse = self._call(self._stub.Search, request, timeout)
        return SearchResult(
            matches=tuple(
                Match(cid=r.cid, similarity=r.similarity, origins=tuple(r.origins))
                for r in response.results
            ),
            complete=response.complete,
            failed_branches=response.failed_branches,
        )

    def status(self) -> NodeStatus:
        """Report the peer's identity, parameters and hosted state."""
        response: node_pb2.GetStatusResponse = self._call(
            self._stub.GetStatus, node_pb2.GetStatusRequest(), None
        )
        p = response.parameters
        return NodeStatus(
            peer_id=response.peer_id,
            connected_peers=response.connected_peers,
            parameters=Parameters(
                model=p.model,
                dimension=p.dimension,
                max_depth=p.max_depth,
                alpha=tuple(p.alpha),
                beta0=p.beta0,
                replication=p.replication,
                shrink=tuple(p.shrink),
            ),
            root_vectors=response.root_vectors,
            hosted_nodes=response.hosted_nodes,
            hosted_entries=response.hosted_entries,
        )

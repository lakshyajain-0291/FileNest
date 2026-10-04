"""NodeClient against an in-process fake node.v1 servicer."""

from __future__ import annotations

import grpc
import numpy as np
import pytest

from filenest.api.node.v1 import node_pb2, node_pb2_grpc
from filenest.sdk import ServiceError
from filenest.sdk.node import Match, NodeClient, NodeStatus, Parameters, SearchResult


class Servicer(node_pb2_grpc.NodeServiceServicer):
    """Records requests and their deadlines; answers with canned values."""

    def __init__(self) -> None:
        self.requests: list[object] = []
        self.remaining: list[float] = []

    def _record(self, request, context) -> None:
        self.requests.append(request)
        self.remaining.append(context.time_remaining())

    def Deduplicate(self, request, context):
        self._record(request, context)
        return node_pb2.DeduplicateResponse(duplicate=request.cid == "known")

    def Index(self, request, context):
        self._record(request, context)
        if len(request.embedding) != 3:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "dimension 2, want 3")
        return node_pb2.IndexResponse(leaf_key=b"\x01\x02")

    def Search(self, request, context):
        self._record(request, context)
        return node_pb2.SearchResponse(
            results=[
                node_pb2.SearchResult(cid="b", similarity=0.9, origins=["p1", "p2"]),
                node_pb2.SearchResult(cid="a", similarity=0.7, origins=["p3"]),
            ],
            complete=False,
            failed_branches=2,
        )

    def GetStatus(self, request, context):
        self._record(request, context)
        return node_pb2.GetStatusResponse(
            peer_id="12D3peer",
            connected_peers=5,
            parameters=node_pb2.Parameters(
                model="m",
                dimension=3,
                max_depth=2,
                alpha=[1.0, 0.5],
                beta0=0.5,
                replication=3,
                shrink=[0.25, 1.0],
            ),
            root_vectors=7,
            hosted_nodes=11,
            hosted_entries=13,
        )


@pytest.fixture
def servicer() -> Servicer:
    return Servicer()


@pytest.fixture
def client(serve, servicer):
    address = serve(node_pb2_grpc.add_NodeServiceServicer_to_server, servicer)
    with NodeClient(address, timeout=30.0) as node:
        yield node


def vector(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def test_deduplicate(client, servicer):
    assert client.deduplicate("known") is True
    assert client.deduplicate("new") is False
    assert [r.cid for r in servicer.requests] == ["known", "new"]


def test_index_sends_embedding_and_returns_leaf_key(client, servicer):
    assert client.index("cid", vector(0.5, -0.25, 1.0)) == b"\x01\x02"
    request = servicer.requests[0]
    assert request.cid == "cid"
    assert list(request.embedding) == [0.5, -0.25, 1.0]
    assert 0 < servicer.remaining[0] <= 31.0


def test_search_converts_request_and_response(client, servicer):
    result = client.search(vector(1, 0, 0), threshold=0.8, limit=5, shrink=[0.5, 1.0])
    assert result == SearchResult(
        matches=(Match("b", 0.9, ("p1", "p2")), Match("a", 0.7, ("p3",))),
        complete=False,
        failed_branches=2,
    )
    request = servicer.requests[0]
    assert request.HasField("threshold") and request.threshold == pytest.approx(0.8)
    assert request.limit == 5
    assert list(request.shrink) == [0.5, 1.0]


def test_search_defaults_leave_threshold_and_shrink_unset(client, servicer):
    client.search(vector(1, 0, 0))
    request = servicer.requests[0]
    assert not request.HasField("threshold")
    assert request.limit == 0
    assert list(request.shrink) == []


def test_search_timeout_overrides_client_default(client, servicer):
    client.search(vector(1, 0, 0), timeout=2.0)
    client.deduplicate("x")
    assert 0 < servicer.remaining[0] <= 2.5
    assert 2.5 < servicer.remaining[1] <= 31.0


def test_status(client):
    assert client.status() == NodeStatus(
        peer_id="12D3peer",
        connected_peers=5,
        parameters=Parameters(
            model="m",
            dimension=3,
            max_depth=2,
            alpha=(1.0, 0.5),
            beta0=0.5,
            replication=3,
            shrink=(0.25, 1.0),
        ),
        root_vectors=7,
        hosted_nodes=11,
        hosted_entries=13,
    )


def test_rpc_error_becomes_service_error(client):
    with pytest.raises(
        ServiceError, match=r"node at 127\.0\.0\.1:\d+: INVALID_ARGUMENT: dimension"
    ):
        client.index("cid", vector(1, 2))


def test_unreachable_node_is_service_error():
    with (
        NodeClient("127.0.0.1:1", timeout=5.0) as node,
        pytest.raises(ServiceError, match=r"node at 127\.0\.0\.1:1: "),
    ):
        node.status()

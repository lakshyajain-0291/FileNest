"""EmbedderClient against an in-process fake embedder.v1 servicer, and the
model compatibility guard."""

from __future__ import annotations

import grpc
import numpy as np
import pytest

from filenest.api.embedder.v1 import embedder_pb2, embedder_pb2_grpc
from filenest.sdk import ServiceError
from filenest.sdk.embedder import EmbedderClient, IncompatibleModelError, ModelInfo


def embedding(text: str) -> list[float]:
    """The fake model: (len(text), first code point, 1)."""
    return [float(len(text)), float(ord(text[0])), 1.0]


class Servicer(embedder_pb2_grpc.EmbedderServiceServicer):
    def __init__(self, drop_last: bool = False) -> None:
        self.requests: list[embedder_pb2.EmbedRequest] = []
        self.drop_last = drop_last

    def Embed(self, request, context):
        self.requests.append(request)
        if any(not content.text for content in request.inputs):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "empty input")
        vectors = [embedding(content.text) for content in request.inputs]
        if self.drop_last:
            vectors = vectors[:-1]
        return embedder_pb2.EmbedResponse(
            embeddings=[embedder_pb2.Embedding(values=v) for v in vectors]
        )

    def GetModelInfo(self, request, context):
        return embedder_pb2.GetModelInfoResponse(
            model="Qwen/Qwen3-Embedding-0.6B",
            dimension=3,
            modalities=["text"],
            max_input_tokens=8192,
        )


@pytest.fixture
def servicer() -> Servicer:
    return Servicer()


@pytest.fixture
def address(serve, servicer) -> str:
    return serve(embedder_pb2_grpc.add_EmbedderServiceServicer_to_server, servicer)


def test_model_info(address):
    with EmbedderClient(address) as client:
        assert client.model_info() == ModelInfo(
            model="Qwen/Qwen3-Embedding-0.6B",
            dimension=3,
            modalities=("text",),
            max_input_tokens=8192,
        )


def test_embed_documents_batches_in_order(address, servicer):
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    with EmbedderClient(address, batch_size=2) as client:
        matrix = client.embed_documents(texts)
    assert matrix.dtype == np.float32
    np.testing.assert_array_equal(matrix, np.array([embedding(t) for t in texts]))
    assert [len(r.inputs) for r in servicer.requests] == [2, 2, 1]
    assert {r.kind for r in servicer.requests} == {embedder_pb2.INPUT_KIND_DOCUMENT}


def test_embed_queries_use_query_side(address, servicer):
    with EmbedderClient(address) as client:
        matrix = client.embed_queries(["x", "yy"])
        vector = client.embed_query("zzz")
    assert matrix.shape == (2, 3)
    assert vector.shape == (3,)
    np.testing.assert_array_equal(vector, embedding("zzz"))
    assert {r.kind for r in servicer.requests} == {embedder_pb2.INPUT_KIND_QUERY}


def test_empty_input_is_rejected_locally(address, servicer):
    with EmbedderClient(address) as client, pytest.raises(ValueError, match="nothing to embed"):
        client.embed_documents([])
    assert servicer.requests == []


def test_response_with_missing_embedding_is_service_error(serve):
    address = serve(embedder_pb2_grpc.add_EmbedderServiceServicer_to_server, Servicer(True))
    with EmbedderClient(address) as client, pytest.raises(ServiceError, match="malformed"):
        client.embed_documents(["a", "b"])


def test_rpc_error_becomes_service_error(address):
    with (
        EmbedderClient(address) as client,
        pytest.raises(ServiceError, match=r"embedder at .*: INVALID_ARGUMENT: empty input"),
    ):
        client.embed_documents([""])


def test_invalid_batch_size():
    with pytest.raises(ValueError, match="batch size"):
        EmbedderClient("127.0.0.1:1", batch_size=0)


class TestCompatibilityGuard:
    info = ModelInfo("model-a", 384, ("text",), 512)

    def test_same_model_and_dimension_pass(self):
        self.info.require("model-a", 384)

    @pytest.mark.parametrize(("model", "dimension"), [("model-b", 384), ("model-a", 768)])
    def test_different_model_or_dimension_is_refused(self, model, dimension):
        with pytest.raises(IncompatibleModelError, match="network uses"):
            self.info.require(model, dimension)

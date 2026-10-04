"""EmbedderServicer over a live in-process gRPC server with a fake encoder."""

from typing import Any, cast

import grpc
import numpy as np
import pytest

from filenest.api.embedder.v1 import embedder_pb2 as pb
from filenest.embedder.encoder import InputKind
from filenest.embedder.service import MAX_BATCH


def _request(kind: pb.InputKind, *texts: str) -> pb.EmbedRequest:
    return pb.EmbedRequest(kind=kind, inputs=[pb.Content(text=t) for t in texts])


def _vectors(response: pb.EmbedResponse) -> np.ndarray:
    return np.array([list(e.values) for e in response.embeddings], dtype=np.float32)


def test_embed_returns_one_unit_vector_per_input_in_input_order(stub: Any, encoder: Any) -> None:
    texts = ["gamma", "alpha", "beta"]

    got = _vectors(stub.Embed(_request(pb.INPUT_KIND_DOCUMENT, *texts)))

    want = np.stack([encoder.vector(t, InputKind.DOCUMENT) for t in texts])
    np.testing.assert_array_equal(got, want)
    np.testing.assert_allclose(np.linalg.norm(got, axis=1), 1.0, rtol=1e-6)


@pytest.mark.parametrize(
    ("proto_kind", "kind"),
    [(pb.INPUT_KIND_DOCUMENT, InputKind.DOCUMENT), (pb.INPUT_KIND_QUERY, InputKind.QUERY)],
)
def test_embed_encodes_with_the_requested_kind(
    stub: Any, encoder: Any, proto_kind: pb.InputKind, kind: InputKind
) -> None:
    got = _vectors(stub.Embed(_request(proto_kind, "same text")))

    assert encoder.calls == [(["same text"], kind)]
    np.testing.assert_array_equal(got[0], encoder.vector("same text", kind))


def test_embed_passes_a_full_batch_to_the_encoder_in_one_call(stub: Any, encoder: Any) -> None:
    texts = [f"text {i}" for i in range(MAX_BATCH)]

    response = stub.Embed(_request(pb.INPUT_KIND_QUERY, *texts))

    assert encoder.calls == [(texts, InputKind.QUERY)]
    assert len(response.embeddings) == MAX_BATCH


@pytest.mark.parametrize(
    ("request_", "detail"),
    [
        (_request(pb.INPUT_KIND_UNSPECIFIED, "text"), "kind"),
        (_request(cast(pb.InputKind, 7), "text"), "kind"),
        (_request(pb.INPUT_KIND_DOCUMENT), "empty"),
        (_request(pb.INPUT_KIND_DOCUMENT, *["text"] * (MAX_BATCH + 1)), "limit"),
        (
            pb.EmbedRequest(kind=pb.INPUT_KIND_QUERY, inputs=[pb.Content(text="a"), pb.Content()]),
            "inputs[1] has no text",
        ),
        (_request(pb.INPUT_KIND_QUERY, "a", "b", ""), "inputs[2] has empty text"),
    ],
    ids=[
        "unspecified kind",
        "unknown kind",
        "empty batch",
        "batch above cap",
        "missing text",
        "empty text",
    ],
)
def test_embed_rejects_invalid_requests_before_encoding(
    stub: Any, encoder: Any, request_: pb.EmbedRequest, detail: str
) -> None:
    with pytest.raises(grpc.RpcError) as caught:
        stub.Embed(request_)

    assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert detail in caught.value.details()
    assert encoder.calls == []


def test_get_model_info_describes_the_encoder(stub: Any) -> None:
    info = stub.GetModelInfo(pb.GetModelInfoRequest())

    assert info.model == "fake/encoder"
    assert info.dimension == 8
    assert list(info.modalities) == ["text"]
    assert info.max_input_tokens == 128

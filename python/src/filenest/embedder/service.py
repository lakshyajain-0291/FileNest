"""gRPC adapter that serves an `Encoder` as `filenest.api.embedder.v1.EmbedderService`."""

import logging
import time
from collections.abc import Mapping
from typing import NoReturn, Protocol

import grpc

from filenest.api.embedder.v1 import embedder_pb2, embedder_pb2_grpc
from filenest.embedder.encoder import Encoder, InputKind

MAX_BATCH = 256
"""Most inputs accepted in one Embed request.

It bounds the time and memory one request can claim on the shared GPU;
clients split larger workloads into several requests.
"""

_KINDS: Mapping[int, InputKind] = {
    embedder_pb2.INPUT_KIND_DOCUMENT: InputKind.DOCUMENT,
    embedder_pb2.INPUT_KIND_QUERY: InputKind.QUERY,
}

_log = logging.getLogger(__name__)


class ServicerContext(Protocol):
    """The part of `grpc.ServicerContext` the servicer uses."""

    def abort(self, code: grpc.StatusCode, details: str) -> NoReturn:
        """Ends the RPC with status `code`; gRPC does so by raising."""


class EmbedderServicer(embedder_pb2_grpc.EmbedderServiceServicer):
    """Validates requests, maps them onto an `Encoder` and returns its vectors.

    Invalid requests end with INVALID_ARGUMENT before the encoder is called:
    an unspecified or unknown kind, an empty batch, more than `MAX_BATCH`
    inputs, or an input without text or with empty text.
    """

    def __init__(self, encoder: Encoder) -> None:
        """Serves `encoder`."""
        self._encoder = encoder

    def Embed(
        self, request: embedder_pb2.EmbedRequest, context: ServicerContext
    ) -> embedder_pb2.EmbedResponse:
        """Returns one embedding per input, in input order, encoded as `request.kind`."""
        kind = _KINDS.get(request.kind)
        if kind is None:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "kind must be INPUT_KIND_DOCUMENT or INPUT_KIND_QUERY",
            )
        count = len(request.inputs)
        if count == 0:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "inputs must not be empty")
        if count > MAX_BATCH:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"{count} inputs exceed the limit of {MAX_BATCH} per request",
            )
        texts: list[str] = []
        for i, content in enumerate(request.inputs):
            if not content.HasField("text"):
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"inputs[{i}] has no text")
            if not content.text:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"inputs[{i}] has empty text")
            texts.append(content.text)

        start = time.perf_counter()
        vectors = self._encoder.encode_texts(texts, kind)
        _log.info("embedded %d %s inputs in %.3f s", count, kind.value, time.perf_counter() - start)
        return embedder_pb2.EmbedResponse(
            embeddings=[embedder_pb2.Embedding(values=row.tolist()) for row in vectors]
        )

    def GetModelInfo(
        self, request: embedder_pb2.GetModelInfoRequest, context: ServicerContext
    ) -> embedder_pb2.GetModelInfoResponse:
        """Describes the encoder's model so clients can check it against genesis."""
        return embedder_pb2.GetModelInfoResponse(
            model=self._encoder.model_name,
            dimension=self._encoder.dimension,
            modalities=self._encoder.modalities,
            max_input_tokens=self._encoder.max_input_tokens,
        )

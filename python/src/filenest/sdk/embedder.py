"""Client for the embedding service E (embedder.v1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from filenest.api.embedder.v1 import embedder_pb2, embedder_pb2_grpc
from filenest.sdk import Float32Array, GrpcClient, ServiceError


class IncompatibleModelError(ValueError):
    """The embedding service serves a different model than the network uses."""


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """Description of the model served by the embedding service."""

    model: str
    dimension: int
    modalities: tuple[str, ...]
    max_input_tokens: int

    def require(self, model: str, dimension: int) -> None:
        """Raise ``IncompatibleModelError`` unless this is ``model`` with
        ``dimension``.

        Every network is bound to one model by its genesis file. Embeddings
        of another model live in a different vector space, so indexing or
        searching with them would silently file content in the wrong regions
        and return meaningless matches; refusing is the only safe outcome.
        """
        if (self.model, self.dimension) != (model, dimension):
            raise IncompatibleModelError(
                f"the embedding service serves {self.model!r} ({self.dimension} dimensions) "
                f"but the network uses {model!r} ({dimension} dimensions); "
                "point --embedder at a service running the network's model"
            )


class EmbedderClient(GrpcClient):
    """gRPC client of the embedding service.

    Inputs are sent in batches of at most ``batch_size`` so a large corpus
    stays below the service's per-request cap (256 inputs for
    ``filenest-embedder``) and message size limit; results are returned in
    input order as one float32 matrix.
    """

    def __init__(self, address: str, *, batch_size: int = 32, timeout: float = 120.0) -> None:
        if batch_size < 1:
            raise ValueError(f"batch size {batch_size}, want >= 1")
        super().__init__("embedder", address, timeout)
        self._batch_size = batch_size
        self._stub = embedder_pb2_grpc.EmbedderServiceStub(self._channel)  # type: ignore[no-untyped-call]

    def model_info(self) -> ModelInfo:
        """Describe the served model."""
        response: embedder_pb2.GetModelInfoResponse = self._call(
            self._stub.GetModelInfo, embedder_pb2.GetModelInfoRequest(), None
        )
        return ModelInfo(
            model=response.model,
            dimension=response.dimension,
            modalities=tuple(response.modalities),
            max_input_tokens=response.max_input_tokens,
        )

    def embed_documents(self, texts: Sequence[str]) -> Float32Array:
        """Embed content being indexed, E(f); returns shape ``(len(texts), dim)``."""
        return self._embed(texts, embedder_pb2.INPUT_KIND_DOCUMENT)

    def embed_queries(self, texts: Sequence[str]) -> Float32Array:
        """Embed search queries, E(q); returns shape ``(len(texts), dim)``."""
        return self._embed(texts, embedder_pb2.INPUT_KIND_QUERY)

    def embed_query(self, text: str) -> Float32Array:
        """Embed one search query; returns shape ``(dim,)``."""
        return self.embed_queries([text]).reshape(-1)

    def _embed(self, texts: Sequence[str], kind: embedder_pb2.InputKind) -> Float32Array:
        if not texts:
            raise ValueError("nothing to embed: no input texts")
        batches = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            request = embedder_pb2.EmbedRequest(
                kind=kind, inputs=[embedder_pb2.Content(text=text) for text in batch]
            )
            response: embedder_pb2.EmbedResponse = self._call(self._stub.Embed, request, None)
            batches.append(self._matrix(response, len(batch)))
        if len({batch.shape[1] for batch in batches}) != 1:
            raise ServiceError(f"embedder at {self._address}: batches differ in dimension")
        return np.concatenate(batches)

    def _matrix(self, response: embedder_pb2.EmbedResponse, count: int) -> Float32Array:
        """Convert a response to a ``(count, dim)`` matrix, rejecting a
        response that does not hold one equally sized embedding per input."""
        rows = [list(embedding.values) for embedding in response.embeddings]
        if len(rows) != count or len({len(row) for row in rows}) != 1 or not rows[0]:
            raise ServiceError(
                f"embedder at {self._address}: malformed response, "
                f"{len(rows)} embeddings of sizes {sorted({len(row) for row in rows})} "
                f"for {count} inputs"
            )
        return np.asarray(rows, dtype=np.float32)

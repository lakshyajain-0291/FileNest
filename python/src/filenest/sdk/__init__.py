"""Typed clients for the services FileNest's application layer talks to.

Modules:
    node      -- ``NodeClient`` for the local peer (filenestd, node.v1 gRPC)
    embedder  -- ``EmbedderClient`` for the embedding service (embedder.v1 gRPC)
    storage   -- the ``ContentStore`` port and ``KuboStore`` (IPFS Kubo RPC)

Clients return frozen dataclasses and numpy arrays, never protobuf messages,
and report every remote failure as ``ServiceError`` so callers depend on
neither gRPC nor HTTP.
"""

from __future__ import annotations

from collections.abc import Callable
from types import TracebackType
from typing import Any, TypeAlias, TypeVar

import grpc
import numpy as np
import numpy.typing as npt

Float32Array: TypeAlias = npt.NDArray[np.float32]
"""Embeddings as exchanged with the services: one vector ``(dim,)`` or a
batch ``(n, dim)`` of float32, the precision of the wire format."""

_Client = TypeVar("_Client", bound="GrpcClient")

MAX_MESSAGE_BYTES = 64 * 1024 * 1024
"""gRPC message size limit in both directions, as on the embedding server:
gRPC's default receive limit of 4 MiB is too small for a full embedding
batch from a high-dimensional model or for an unlimited search answer."""


class ServiceError(Exception):
    """A request to a FileNest service (node, embedder or content store)
    failed. The message names the service, its address and the cause."""


class GrpcClient:
    """Base of the SDK's gRPC clients.

    A client owns one insecure channel to ``address`` (the node API listens on
    loopback and the embedder on the lab network, neither uses TLS) with
    messages up to ``MAX_MESSAGE_BYTES``, applies a per-call deadline so a
    stalled service cannot block a caller forever, and translates
    ``grpc.RpcError`` into ``ServiceError``. Clients are context managers
    that close the channel on exit.
    """

    def __init__(self, service: str, address: str, timeout: float) -> None:
        self._service = service
        self._address = address
        self._timeout = timeout
        self._channel: Any = grpc.insecure_channel(
            address,
            options=[
                ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
                ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
            ],
        )

    def close(self) -> None:
        """Close the channel; the client cannot be used afterwards."""
        self._channel.close()

    def __enter__(self: _Client) -> _Client:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _call(self, method: Callable[..., Any], request: object, timeout: float | None) -> Any:
        """Invoke a unary stub method with ``timeout`` seconds (the client
        default when None) and map gRPC failures to ``ServiceError``."""
        try:
            return method(request, timeout=self._timeout if timeout is None else timeout)
        except grpc.RpcError as err:
            raise ServiceError(
                f"{self._service} at {self._address}: {err.code().name}: {err.details()}"
            ) from err

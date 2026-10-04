"""Fixtures for the embedding service: a deterministic fake encoder and a live server."""

import hashlib
import socket
from collections.abc import Iterator, Sequence
from typing import Any

import grpc
import numpy as np
import numpy.typing as npt
import pytest

from filenest.api.embedder.v1 import embedder_pb2_grpc
from filenest.embedder.encoder import Encoder, InputKind
from filenest.embedder.server import serve


class FakeEncoder(Encoder):
    """Hashes (kind, text) into a unit vector and records every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], InputKind]] = []

    @property
    def model_name(self) -> str:
        return "fake/encoder"

    @property
    def dimension(self) -> int:
        return 8

    @property
    def max_input_tokens(self) -> int:
        return 128

    def vector(self, text: str, kind: InputKind) -> npt.NDArray[np.float32]:
        """The embedding of `text` as `kind`: distinct per kind, never zero."""
        digest = hashlib.sha256(f"{kind.value}\0{text}".encode()).digest()
        raw = np.frombuffer(digest[: self.dimension], dtype=np.uint8).astype(np.float32) - 127.5
        unit: npt.NDArray[np.float32] = raw / np.linalg.norm(raw)
        return unit

    def encode_texts(self, texts: Sequence[str], kind: InputKind) -> npt.NDArray[np.float32]:
        self.calls.append((list(texts), kind))
        return np.stack([self.vector(text, kind) for text in texts])


@pytest.fixture
def encoder() -> FakeEncoder:
    return FakeEncoder()


@pytest.fixture
def address() -> str:
    """A loopback address on a port the OS reports free.

    The server takes an address rather than a bound socket, so the port is
    reserved by binding 127.0.0.1:0 and released just before the server binds it.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{probe.getsockname()[1]}"


@pytest.fixture
def stub(encoder: FakeEncoder, address: str) -> Iterator[Any]:
    """An EmbedderService client connected to `serve(encoder, address)`."""
    server = serve(encoder, address)
    channel = grpc.insecure_channel(address)
    try:
        grpc.channel_ready_future(channel).result(timeout=10)
        yield embedder_pb2_grpc.EmbedderServiceStub(channel)  # type: ignore[no-untyped-call]
    finally:
        channel.close()
        server.stop(None).wait()

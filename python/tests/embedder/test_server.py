"""serve() and the filenest-embedder command."""

import signal
import sys
import threading
import time
import types
from collections.abc import Callable
from typing import Any

import grpc
import numpy as np
import pytest

from filenest.api.embedder.v1 import embedder_pb2 as pb
from filenest.api.embedder.v1 import embedder_pb2_grpc
from filenest.embedder.server import (
    DEFAULT_ADDRESS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_SEQ_LENGTH,
    DEFAULT_MODEL,
    MODEL_ENV,
    main,
    parse_args,
)


def test_serve_accepts_requests_beyond_the_grpc_default_message_size(
    stub: Any, encoder: Any
) -> None:
    long_text = "x" * (5 * 1024 * 1024)  # gRPC rejects messages over 4 MiB by default

    response = stub.Embed(
        pb.EmbedRequest(kind=pb.INPUT_KIND_DOCUMENT, inputs=[{"text": long_text}])
    )

    assert len(response.embeddings) == 1
    assert encoder.calls[0][0] == [long_text]


def test_parse_args_defaults() -> None:
    args = parse_args([], {})

    assert args.address == DEFAULT_ADDRESS == "0.0.0.0:50051"
    assert args.model == DEFAULT_MODEL == "Qwen/Qwen3-Embedding-0.6B"
    assert args.device is None
    assert args.max_seq_length == DEFAULT_MAX_SEQ_LENGTH == 8192
    assert args.batch_size == DEFAULT_BATCH_SIZE


def test_parse_args_takes_the_model_from_the_environment() -> None:
    assert parse_args([], {MODEL_ENV: "BAAI/bge-small-en-v1.5"}).model == "BAAI/bge-small-en-v1.5"
    assert parse_args([], {MODEL_ENV: ""}).model == DEFAULT_MODEL


def test_parse_args_flags_override_defaults_and_environment() -> None:
    args = parse_args(
        [
            "--address=127.0.0.1:6000",
            "--model=local/model",
            "--device=cuda:1",
            "--max-seq-length=512",
            "--batch-size=4",
        ],
        {MODEL_ENV: "env/model"},
    )

    assert (args.address, args.model, args.device) == ("127.0.0.1:6000", "local/model", "cuda:1")
    assert (args.max_seq_length, args.batch_size) == (512, 4)


@pytest.mark.parametrize("flag", ["--max-seq-length", "--batch-size"])
@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_parse_args_rejects_non_positive_sizes(flag: str, value: str) -> None:
    with pytest.raises(SystemExit):
        parse_args([f"{flag}={value}"], {})


def test_main_serves_the_named_model_until_sigterm(
    monkeypatch: pytest.MonkeyPatch, address: str
) -> None:
    class FakeSentenceTransformer:
        def __init__(self, name: str, device: str | None = None) -> None:
            self.prompts: dict[str, str] = {}
            self.max_seq_length = 512

        def get_sentence_embedding_dimension(self) -> int:
            return 2

        def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
            return np.ones((len(sentences), 2))

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    handlers: dict[int, Callable[[int, Any], None]] = {}
    monkeypatch.setattr(signal, "signal", handlers.__setitem__)
    infos: list[pb.GetModelInfoResponse] = []

    def client() -> None:
        try:
            with grpc.insecure_channel(address) as channel:
                grpc.channel_ready_future(channel).result(timeout=10)
                stub = embedder_pb2_grpc.EmbedderServiceStub(channel)  # type: ignore[no-untyped-call]
                infos.append(stub.GetModelInfo(pb.GetModelInfoRequest()))
        finally:  # deliver SIGTERM even if the call failed, so main() returns
            deadline = time.monotonic() + 10
            while signal.SIGTERM not in handlers and time.monotonic() < deadline:
                time.sleep(0.01)
            handlers[signal.SIGTERM](signal.SIGTERM, None)

    thread = threading.Thread(target=client, daemon=True)
    thread.start()
    main(["--address", address, "--model", "fake/model", "--max-seq-length", "128"])
    thread.join(timeout=10)

    assert set(handlers) == {signal.SIGTERM, signal.SIGINT}
    [info] = infos
    assert (info.model, info.dimension, info.max_input_tokens) == ("fake/model", 2, 128)

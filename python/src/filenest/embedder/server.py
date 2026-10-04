"""`serve()` and the `filenest-embedder` command, which serves the configured model."""

import argparse
import logging
import os
import signal
from collections.abc import Mapping, Sequence
from concurrent import futures
from types import FrameType

import grpc

from filenest.api.embedder.v1 import embedder_pb2_grpc
from filenest.embedder.encoder import Encoder, SentenceTransformerEncoder
from filenest.embedder.service import EmbedderServicer

MODEL_ENV = "FILENEST_EMBEDDER_MODEL"
"""Environment variable naming the model when `--model` is not given."""

DEFAULT_ADDRESS = "0.0.0.0:50051"
DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_MAX_SEQ_LENGTH = 8192
DEFAULT_BATCH_SIZE = 16
"""Inputs per forward pass; small enough for 8192-token inputs on a modest GPU."""

MAX_MESSAGE_BYTES = 64 * 1024 * 1024
"""gRPC message size limit in both directions.

gRPC's default of 4 MiB is too small for a full batch of long documents, or
for the response to a full batch from a high-dimensional model.
"""

_WORKERS = 8
"""Server threads. The encoder runs one batch at a time; the other threads
keep GetModelInfo responsive and queue Embed calls."""

_SHUTDOWN_GRACE_SECONDS = 10.0

_log = logging.getLogger(__name__)


def serve(encoder: Encoder, address: str) -> grpc.Server:
    """Starts a gRPC server for `encoder` on `address` (host:port) and returns it.

    The server is plaintext: it is meant for a trusted network, and access to
    the port is controlled by the host's firewall. Raises RuntimeError if the
    address cannot be bound.
    """
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=_WORKERS),
        options=[
            ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
            ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
        ],
    )
    servicer = EmbedderServicer(encoder)
    # The generated gRPC module has no type annotations.
    embedder_pb2_grpc.add_EmbedderServiceServicer_to_server(servicer, server)  # type: ignore[no-untyped-call]
    server.add_insecure_port(address)
    server.start()
    return server


def parse_args(argv: Sequence[str] | None, environ: Mapping[str, str]) -> argparse.Namespace:
    """Parses the `filenest-embedder` command line; `environ` supplies the model default."""
    parser = argparse.ArgumentParser(
        prog="filenest-embedder",
        description="Serve the FileNest embedding service (filenest.api.embedder.v1) over gRPC.",
    )
    parser.add_argument(
        "--address", default=DEFAULT_ADDRESS, help="host:port to listen on (default: %(default)s)"
    )
    parser.add_argument(
        "--model",
        default=environ.get(MODEL_ENV) or DEFAULT_MODEL,
        help=f"sentence-transformers model id or local path (default: ${MODEL_ENV}, "
        f"else {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--device",
        help="torch device such as cuda, cuda:1 or cpu (default: CUDA when available)",
    )
    parser.add_argument(
        "--max-seq-length",
        type=_positive_int,
        default=DEFAULT_MAX_SEQ_LENGTH,
        help="truncate inputs to this many tokens, or to the model's limit if lower "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=DEFAULT_BATCH_SIZE,
        help="inputs per forward pass; lower it if the GPU runs out of memory "
        "(default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point of `filenest-embedder`: loads the model and serves it until SIGTERM/SIGINT.

    On either signal the server stops accepting calls and gives running ones
    a grace period to finish before exiting.
    """
    args = parse_args(argv, os.environ)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    _log.info("loading %s", args.model)
    encoder = SentenceTransformerEncoder.from_pretrained(
        args.model,
        device=args.device,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
    )
    server = serve(encoder, args.address)
    _log.info(
        "serving %s (dimension %d, up to %d input tokens) on %s",
        encoder.model_name,
        encoder.dimension,
        encoder.max_input_tokens,
        args.address,
    )

    def shut_down(signum: int, _frame: FrameType | None) -> None:
        _log.info("%s received, shutting down", signal.Signals(signum).name)
        server.stop(_SHUTDOWN_GRACE_SECONDS)

    signal.signal(signal.SIGTERM, shut_down)
    signal.signal(signal.SIGINT, shut_down)
    server.wait_for_termination()
    _log.info("stopped")


def _positive_int(value: str) -> int:
    """argparse type for flags that must be at least 1."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {number}")
    return number

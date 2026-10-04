"""The ``filenest`` command line.

Thin by design: it parses arguments, opens the SDK clients, calls the use
cases (ingest, search, bootstrap, calibrate) and prints their results.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from filenest.bootstrap import build_genesis, genesis_json, read_corpus
from filenest.calibrate import calibrate
from filenest.extract import default_registry
from filenest.ingest import DocumentEmbedder, IndexingNode, Ingestor
from filenest.sdk import Float32Array, ServiceError
from filenest.sdk.embedder import EmbedderClient, ModelInfo
from filenest.sdk.node import NodeClient, NodeStatus, Parameters
from filenest.sdk.storage import ContentStore, KuboStore
from filenest.search import QueryEmbedder, Searcher, SearchNode

DEFAULT_NODE = "127.0.0.1:7070"
DEFAULT_EMBEDDER = "192.0.2.10:50051"
DEFAULT_IPFS_API = "http://127.0.0.1:5001"

_ERRORS = (ServiceError, ValueError, OSError, ImportError)
"""Failures reported as a one-line message and exit status 1: unreachable or
failing services, invalid input or parameters, file system errors, and a
missing optional dependency."""


class Node(IndexingNode, SearchNode, Protocol):
    """Everything the CLI uses of the local peer."""

    def status(self) -> NodeStatus:
        """Report identity, parameters and hosted state."""
        ...


class Embedder(DocumentEmbedder, QueryEmbedder, Protocol):
    """Everything the CLI uses of the embedding service."""

    def embed_queries(self, texts: Sequence[str]) -> Float32Array:
        """Return E(q) for each text, shape ``(len(texts), dim)``."""
        ...

    def model_info(self) -> ModelInfo:
        """Describe the served model."""
        ...


@dataclass(frozen=True)
class Connectors:
    """How the CLI opens its clients: each callable takes an address from the
    command line and returns a client as a context manager that closes it.
    The defaults are the SDK clients; tests substitute fakes."""

    node: Callable[[str], AbstractContextManager[Node]] = NodeClient
    embedder: Callable[[str], AbstractContextManager[Embedder]] = EmbedderClient
    store: Callable[[str], AbstractContextManager[ContentStore]] = KuboStore


def main(argv: Sequence[str] | None = None, connectors: Connectors | None = None) -> int:
    """Run the CLI with ``argv`` (default ``sys.argv[1:]``); return the exit
    status: 0 on success, 1 on a reported error, 2 on a usage error."""
    args = build_parser().parse_args(argv)
    command: Callable[[argparse.Namespace, Connectors], int] = args.command
    try:
        return command(args, connectors or Connectors())
    except _ERRORS as err:
        _error(str(err))
        return 1


def build_parser() -> argparse.ArgumentParser:
    """The argument parser; service addresses default to the environment."""
    parser = argparse.ArgumentParser(
        prog="filenest", description="Peer-to-peer semantic search over IPFS content."
    )
    parser.add_argument(
        "--node",
        default=os.environ.get("FILENEST_NODE", DEFAULT_NODE),
        help="filenestd API address (env FILENEST_NODE; default %(default)s)",
    )
    parser.add_argument(
        "--embedder",
        default=os.environ.get("FILENEST_EMBEDDER", DEFAULT_EMBEDDER),
        help="embedding service address (env FILENEST_EMBEDDER; default %(default)s)",
    )
    parser.add_argument(
        "--ipfs-api",
        default=os.environ.get("FILENEST_IPFS_API", DEFAULT_IPFS_API),
        help="IPFS Kubo RPC API URL (env FILENEST_IPFS_API; default %(default)s)",
    )
    commands = parser.add_subparsers(title="commands", metavar="COMMAND", required=True)

    add = commands.add_parser("add", help="store files in IPFS and index them")
    add.add_argument("paths", nargs="+", type=Path, metavar="PATH", help=".txt or .md file")
    add.set_defaults(command=_add)

    search = commands.add_parser("search", help="search the network")
    search.add_argument("text", help="query text")
    search.add_argument(
        "--threshold", type=float, help="cosine similarity threshold (default: cos(beta0))"
    )
    search.add_argument(
        "--limit", type=_non_negative_int, default=0, help="maximum results; 0 for all"
    )
    search.set_defaults(command=_search)

    get = commands.add_parser("get", help="fetch a search result's content from IPFS")
    get.add_argument("cid", help="content identifier, as printed by search")
    get.add_argument("--out", type=Path, help="file to write (default: standard output)")
    get.set_defaults(command=_get)

    status = commands.add_parser("status", help="show the local peer's status")
    status.set_defaults(command=_status)

    bootstrap = commands.add_parser("bootstrap", help="create a genesis file from a corpus")
    bootstrap.add_argument(
        "--corpus", type=Path, required=True, help="directory of .txt/.md files (C_0)"
    )
    bootstrap.add_argument("--k", type=int, required=True, help="number of depth-1 roots K")
    bootstrap.add_argument(
        "--eta", type=float, default=0.95, help="quantile for alpha_1 (default %(default)s)"
    )
    bootstrap.add_argument(
        "--beta0-deg", type=float, required=True, help="provisioned query radius in degrees"
    )
    bootstrap.add_argument("--depth", type=int, default=3, help="max depth D (default %(default)s)")
    bootstrap.add_argument(
        "--replication", type=int, default=3, help="replication factor k_r (default %(default)s)"
    )
    bootstrap.add_argument(
        "--out", type=Path, default=Path("genesis.json"), help="output file (default %(default)s)"
    )
    bootstrap.set_defaults(command=_bootstrap)

    calibration = commands.add_parser("calibrate", help="calibrate per-depth shrink factors")
    calibration.add_argument(
        "--queries", type=Path, required=True, help="validation queries, one per line"
    )
    calibration.add_argument(
        "--target-recall", type=float, required=True, help="end-to-end recall target rho"
    )
    calibration.add_argument(
        "--threshold", type=float, help="cosine similarity threshold (default: cos(beta0))"
    )
    calibration.set_defaults(command=_calibrate)
    return parser


def _add(args: argparse.Namespace, connectors: Connectors) -> int:
    failed = 0
    with (
        connectors.node(args.node) as node,
        connectors.embedder(args.embedder) as embedder,
        connectors.store(args.ipfs_api) as store,
    ):
        _network_parameters(node, embedder)
        ingestor = Ingestor(store, embedder, node, default_registry())
        for path in args.paths:
            try:
                result = ingestor.add(path)
            except _ERRORS as err:
                _error(f"{path}: {err}")
                failed += 1
                continue
            print(f"{result.status.value}\t{result.cid}\t{result.path}")
    return 1 if failed else 0


def _search(args: argparse.Namespace, connectors: Connectors) -> int:
    with connectors.node(args.node) as node, connectors.embedder(args.embedder) as embedder:
        _network_parameters(node, embedder)
        result = Searcher(embedder, node).search(
            args.text, threshold=args.threshold, limit=args.limit
        )
    for match in result.matches:
        print(f"{match.similarity:.4f}\t{match.cid}\t{','.join(match.origins)}")
    if not result.complete:
        print(
            f"filenest: warning: partial answer, {result.failed_branches} branches unreachable",
            file=sys.stderr,
        )
    return 0


def _get(args: argparse.Namespace, connectors: Connectors) -> int:
    """Fetch the bytes of a result from the storage layer (paper Figure 1b,
    step 6); FileNest itself never holds content."""
    with connectors.store(args.ipfs_api) as store:
        data = store.cat(args.cid)
    if args.out is None:
        sys.stdout.buffer.write(data)
    else:
        args.out.write_bytes(data)
    return 0


def _status(args: argparse.Namespace, connectors: Connectors) -> int:
    with connectors.node(args.node) as node:
        status = node.status()
    p = status.parameters
    print(f"peer:            {status.peer_id}")
    print(f"connected peers: {status.connected_peers}")
    print(f"model:           {p.model} ({p.dimension} dimensions)")
    print(f"max depth:       {p.max_depth}")
    print(f"alpha (deg):     {', '.join(f'{math.degrees(a):.2f}' for a in p.alpha)}")
    print(f"beta0 (deg):     {math.degrees(p.beta0):.2f}")
    print(f"replication:     {p.replication}")
    print(f"shrink:          {', '.join(f'{factor:g}' for factor in p.shrink)}")
    print(f"root vectors:    {status.root_vectors}")
    print(f"hosted nodes:    {status.hosted_nodes}")
    print(f"hosted entries:  {status.hosted_entries}")
    return 0


def _bootstrap(args: argparse.Namespace, connectors: Connectors) -> int:
    texts = read_corpus(args.corpus, default_registry())
    with connectors.embedder(args.embedder) as embedder:
        model = embedder.model_info()
        embeddings = embedder.embed_documents(texts)
    genesis = build_genesis(
        embeddings,
        k=args.k,
        eta=args.eta,
        beta0=math.radians(args.beta0_deg),
        max_depth=args.depth,
        replication=args.replication,
        model=model.model,
    )
    args.out.write_text(genesis_json(genesis), encoding="utf-8")
    print(
        f"wrote {args.out}: {len(genesis.roots)} roots from {len(texts)} documents, "
        f"model {model.model}, alpha1 = {math.degrees(genesis.hierarchy.alpha1):.2f} deg"
    )
    return 0


def _calibrate(args: argparse.Namespace, connectors: Connectors) -> int:
    lines = args.queries.read_text(encoding="utf-8").splitlines()
    queries = [line.strip() for line in lines if line.strip()]
    if not queries:
        raise ValueError(f"{args.queries} contains no queries")
    with connectors.node(args.node) as node, connectors.embedder(args.embedder) as embedder:
        parameters = _network_parameters(node, embedder)
        result = calibrate(
            node,
            embedder.embed_queries(queries),
            max_depth=parameters.max_depth,
            target_recall=args.target_recall,
            threshold=args.threshold,
        )
    print(f"queries: {result.queries} used, {result.skipped} skipped (no exact match)")
    print(f"per-depth target recall: {result.depth_target:.4f}")
    for depth, (factor, recall) in enumerate(zip(result.shrink, result.recall, strict=True), 1):
        print(f"depth {depth}: lambda = {factor:.4f}, recall = {recall:.4f}")
    print(f"filenestd flag: -shrink {','.join(str(factor) for factor in result.shrink)}")
    return 0


def _network_parameters(node: Node, embedder: Embedder) -> Parameters:
    """Return the network's parameters after checking that the embedding
    service serves the network's model (the compatibility guard)."""
    parameters = node.status().parameters
    embedder.model_info().require(parameters.model, parameters.dimension)
    return parameters


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{value} is negative")
    return value


def _error(message: str) -> None:
    print(f"filenest: error: {message}", file=sys.stderr)

#!/usr/bin/env python3
"""End-to-end check of FileNest on one machine.

Builds filenestd, writes a genesis file bootstrapped from synthetic
clustered embeddings, starts several peers on loopback that form a real
libp2p network, indexes embeddings from every peer through the local gRPC
API, and checks that

  * every search answer equals the brute-force answer (paper Lemma 1: with
    every shrink factor 1 pruning never loses a match) and is complete, and
  * deduplication registers a second origin for an already-indexed CID.

The embedding model and IPFS are not involved: CIDs are synthetic and the
embeddings are generated here, so the check isolates the Go peer, the
network layer and the Python SDK.

Usage (from the repository root, with the venv that has filenest[bootstrap]):
    .venv/Scripts/python scripts/e2e_local.py [--peers 5] [--docs 250]
Exit status 0 when every check passes.
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
from filenest.bootstrap import build_genesis, genesis_json
from filenest.sdk import ServiceError
from filenest.sdk.node import NodeClient

REPO = Path(__file__).resolve().parents[1]
DIMENSION = 64
CLUSTERS = 10
NOISE = 0.04  # per-component noise: members lie ~18 degrees from their center
BETA0 = math.radians(20)
# Answers are compared away from the threshold: a similarity within this
# distance of it may legitimately round either way on the two sides.
BOUNDARY = 1e-6


@dataclass
class Peer:
    """A running filenestd process."""

    name: str
    process: subprocess.Popen[bytes]
    log: Path
    api: str = ""
    p2p: list[str] = field(default_factory=list)

    def read_addresses(self) -> bool:
        """Parse the addresses filenestd prints once it serves; True when found."""
        for line in self.log.read_text(errors="replace").splitlines():
            if line.startswith("p2p address: "):
                addr = line.removeprefix("p2p address: ")
                if addr not in self.p2p:
                    self.p2p.append(addr)
            elif line.startswith("api address: "):
                self.api = line.removeprefix("api address: ")
        return bool(self.api)

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()


def wait_for(what: str, predicate: Callable[[], bool], timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out waiting for {what}")
        time.sleep(0.1)


def build_daemon(directory: Path) -> Path:
    binary = directory / ("filenestd.exe" if sys.platform == "win32" else "filenestd")
    subprocess.run(
        ["go", "build", "-o", str(binary), "./cmd/filenestd"], cwd=REPO / "node", check=True
    )
    return binary


def unit(rows: npt.NDArray[np.float64]) -> npt.NDArray[np.float32]:
    return (rows / np.linalg.norm(rows, axis=-1, keepdims=True)).astype(np.float32)


def clustered(
    rng: np.random.Generator, centers: npt.NDArray[np.float64], n: int, noise: float = NOISE
) -> npt.NDArray[np.float32]:
    picks = centers[rng.integers(len(centers), size=n)]
    return unit(picks + noise * rng.standard_normal(picks.shape))


def start_peer(binary: Path, workdir: Path, name: str, genesis: Path, bootstrap: list[str]) -> Peer:
    log = workdir / f"{name}.log"
    args = [
        str(binary),
        "-genesis", str(genesis),
        "-identity", str(workdir / f"{name}.key"),
        "-listen", "/ip4/127.0.0.1/tcp/0",
        "-api", "127.0.0.1:0",
        "-ack-timeout", "1s",
        "-root-publish-interval", "200ms",
    ]  # fmt: skip
    for addr in bootstrap:
        args += ["-bootstrap", addr]
    with log.open("wb") as out:
        process = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT)
    peer = Peer(name, process, log)
    wait_for(f"{name} to serve", lambda: peer.read_addresses() or process.poll() is not None)
    if process.poll() is not None:
        raise RuntimeError(f"{name} exited:\n{log.read_text(errors='replace')}")
    return peer


def run(peers_wanted: int, docs: int, queries: int, seed: int, workdir: Path) -> list[str]:
    """Run the scenario; return the list of failed checks."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((CLUSTERS, DIMENSION))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    genesis = build_genesis(
        clustered(rng, centers, 300),
        k=CLUSTERS // 2,
        eta=0.95,
        beta0=BETA0,
        max_depth=3,
        replication=2,
        model="synthetic-e2e",
    )
    genesis_path = workdir / "genesis.json"
    genesis_path.write_text(genesis_json(genesis))
    print(f"genesis: alpha1 = {math.degrees(genesis.hierarchy.alpha1):.1f} deg, "
          f"beta0 = {math.degrees(BETA0):.1f} deg, {len(genesis.roots)} roots")  # fmt: skip

    binary = build_daemon(workdir)
    peers: list[Peer] = []
    try:
        peers.append(start_peer(binary, workdir, "peer0", genesis_path, []))
        for i in range(1, peers_wanted):
            peers.append(start_peer(binary, workdir, f"peer{i}", genesis_path, peers[0].p2p[:1]))
        clients = [NodeClient(p.api) for p in peers]
        wait_for(
            "every peer to see the others",
            lambda: all(c.status().connected_peers >= peers_wanted - 1 for c in clients),
        )
        print(f"{peers_wanted} peers connected")

        corpus = clustered(rng, centers, docs)
        for i, embedding in enumerate(corpus):
            clients[i % len(clients)].index(f"cid-{i}", embedding)
        print(f"indexed {docs} embeddings from {len(clients)} origins")
        return check(rng, centers, corpus, clients, queries)
    finally:
        for peer in peers:
            peer.stop()


def check(
    rng: np.random.Generator,
    centers: npt.NDArray[np.float64],
    corpus: npt.NDArray[np.float32],
    clients: list[NodeClient],
    queries: int,
) -> list[str]:
    failures: list[str] = []
    threshold = math.cos(BETA0)
    unit_corpus = corpus.astype(np.float64)
    unit_corpus /= np.linalg.norm(unit_corpus, axis=1, keepdims=True)

    def exact_answers() -> tuple[int, int]:
        nonempty = mismatched = 0
        # Queries lie nearer their centers than content does, so most have
        # matches within beta0 while the hierarchy still prunes.
        for q in clustered(rng, centers, queries, NOISE / 2):
            q64 = q.astype(np.float64) / np.linalg.norm(q)
            sims = unit_corpus @ q64
            certain = np.abs(sims - threshold) > BOUNDARY
            want = {f"cid-{i}" for i in np.flatnonzero((sims >= threshold) & certain)}
            ambiguous = {f"cid-{i}" for i in np.flatnonzero(~certain)}
            got = random.choice(clients).search(q)
            got_cids = {m.cid for m in got.matches}
            nonempty += bool(want)
            if not got.complete or (got_cids - ambiguous) != want:
                mismatched += 1
                failures.append(
                    f"query answer differs from brute force: complete={got.complete} "
                    f"missing={sorted(want - got_cids)[:5]} extra={sorted(got_cids - want)[:5]}"
                )
        return nonempty, mismatched

    # Depth-1 state reaches every peer by gossip; give it a few publish
    # intervals before the exactness check.
    time.sleep(1.5)
    nonempty, mismatched = exact_answers()
    print(f"search: {queries - mismatched}/{queries} answers exact, {nonempty} non-empty")
    if nonempty < queries // 2:
        failures.append(f"only {nonempty} of {queries} queries had matches; check the data")

    if not clients[1].deduplicate("cid-0"):
        failures.append("deduplicate of an indexed CID returned False")
    if clients[1].deduplicate("cid-never-indexed"):
        failures.append("deduplicate of an unknown CID returned True")
    origins = {
        o
        for m in clients[2].search(corpus[0], threshold=0.999).matches
        if m.cid == "cid-0"
        for o in m.origins
    }
    want_origins = {clients[0].status().peer_id, clients[1].status().peer_id}
    if origins != want_origins:
        failures.append(f"cid-0 origins {origins}, want {want_origins}")
    else:
        print("dedup: second origin registered")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--peers", type=int, default=5)
    parser.add_argument("--docs", type=int, default=250)
    parser.add_argument("--queries", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--keep", action="store_true", help="keep logs and keys")
    args = parser.parse_args()
    if args.peers < 3:
        parser.error("--peers must be at least 3")
    random.seed(args.seed)

    workdir = Path(tempfile.mkdtemp(prefix="filenest-e2e-"))
    try:
        failures = run(args.peers, args.docs, args.queries, args.seed, workdir)
    except (ServiceError, RuntimeError, TimeoutError) as err:
        failures = [str(err)]
    finally:
        if args.keep or "failures" not in locals() or failures:
            print(f"logs: {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)
    for failure in failures:
        print("FAIL:", failure)
    print("e2e:", "FAILED" if failures else "passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

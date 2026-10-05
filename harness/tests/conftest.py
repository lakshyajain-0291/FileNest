"""Shared test doubles for the experiment logic (workload, faults, metrics,
scenarios, run): a fake cluster, an in-memory FileNest network with
liveness-aware peer clients, a fake embedder and a fake IPFS, a virtual
clock, a small topology and a small corpus.

pytest runs with ``--import-mode=importlib``, so test modules cannot import
helper modules; the fakes are provided through fixtures.
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import grpc
import numpy as np
import pytest
from filenest.sdk import ServiceError
from filenest.sdk.node import Match, NodeStatus, Parameters, SearchResult

from fnharness.cluster import PeerInfo
from fnharness.records import RunWriter
from fnharness.topology import DaemonOptions, Machine, MachineSpec, PeerSpec, Topology
from fnharness.workload import Connectors

DIMENSION = 8
TOPICS = ("sci.space", "rec.autos", "sci.med")
"""Newsgroups of the small test corpus."""
PARAMETERS = Parameters(
    model="test-model",
    dimension=DIMENSION,
    max_depth=3,
    alpha=(1.0, 0.6, 0.3),
    beta0=0.9,
    replication=3,
    shrink=(1.0, 1.0, 1.0),
)


class FakeRpcError(grpc.RpcError):
    """A gRPC failure as the SDK wraps it in ServiceError."""

    def __init__(self, code: grpc.StatusCode, details: str) -> None:
        super().__init__(details)
        self._code = code
        self._details = details

    def code(self) -> grpc.StatusCode:
        return self._code

    def details(self) -> str:
        return self._details


def rpc_failure(address: str, code: grpc.StatusCode, details: str) -> ServiceError:
    """The ServiceError a NodeClient raises for a failed call."""
    error = ServiceError(f"node at {address}: {code.name}: {details}")
    error.__cause__ = FakeRpcError(code, details)
    return error


class FakeClock:
    """Virtual time for a single time consumer: every reading advances it by
    ``tick``; ``sleep`` advances it by the requested time at once."""

    def __init__(self, start: float = 1_800_000_000.0, tick: float = 0.001) -> None:
        self.t = start
        self.tick = tick
        self._lock = threading.Lock()

    def now(self) -> float:
        with self._lock:
            self.t += self.tick
            return self.t

    def sleep(self, seconds: float, stop: threading.Event) -> bool:
        if stop.is_set():
            return True
        with self._lock:
            self.t += max(0.0, seconds)
        return stop.is_set()


class FakeCluster:
    """Cluster protocol over a set of names that are up; records actions."""

    def __init__(self, topology: Topology) -> None:
        self.topology = topology
        self.up: set[str] = set()
        self.actions: list[tuple[str, str]] = []
        self.failing_restarts: set[str] = set()
        self.started = False
        self.stopped = False
        self.collected: Path | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            self.up = {p.name for p in self.topology.peers}
            self.started = True
            self.actions.append(("start", ""))

    def stop(self) -> None:
        with self._lock:
            self.up.clear()
            self.stopped = True
            self.actions.append(("stop", ""))

    def crash(self, name: str) -> None:
        with self._lock:
            self.up.discard(name)
            self.actions.append(("crash", name))

    def restart(self, name: str) -> None:
        with self._lock:
            if name in self.failing_restarts:
                raise RuntimeError(f"{name} did not come up")
            self.up.add(name)
            self.actions.append(("restart", name))

    def alive(self, name: str) -> bool:
        with self._lock:
            return name in self.up

    def info(self, name: str) -> PeerInfo:
        peer = self.topology.peer(name)
        return PeerInfo(name, peer.machine, f"id-{name}", f"api-{name}", ())

    def clock_offsets(self) -> dict[Machine, float]:
        return {machine: 0.25 for machine in self.topology.machines}

    def collect(self, dest: Path) -> None:
        self.collected = dest
        for kind, suffix in (("logs", "log"), ("traces", "jsonl")):
            (dest / kind).mkdir(parents=True, exist_ok=True)
            for p in self.topology.peers:
                (dest / kind / f"{p.name}.{suffix}").write_text("", encoding="utf-8")


class FakeNetwork:
    """One brute-force FileNest index shared by all peers. A peer's client
    fails with UNAVAILABLE while the cluster reports the peer down; index and
    search calls at peers in ``failing`` fail with DEADLINE_EXCEEDED; CIDs in
    ``hidden`` are never returned."""

    def __init__(self, cluster: FakeCluster) -> None:
        self.cluster = cluster
        self.entries: dict[str, np.ndarray] = {}
        self.origins: dict[str, list[str]] = {}
        self.hidden: set[str] = set()
        self.failing: set[str] = set()
        self.searches: list[dict[str, Any]] = []
        self.clients: list[FakeNode] = []
        self.lock = threading.Lock()

    def node(self, address: str) -> FakeNode:
        client = FakeNode(self, address)
        self.clients.append(client)
        return client


class FakeNode:
    """Peer API client of the fake network."""

    def __init__(self, network: FakeNetwork, address: str) -> None:
        self.network = network
        self.address = address
        self.name = address.removeprefix("api-")
        self.closed = False

    def _check(self) -> None:
        if not self.network.cluster.alive(self.name):
            raise rpc_failure(self.address, grpc.StatusCode.UNAVAILABLE, "connection refused")

    def deduplicate(self, cid: str) -> bool:
        self._check()
        with self.network.lock:
            if cid in self.network.entries:
                self.network.origins[cid].append(self.name)
                return True
            return False

    def index(self, cid: str, embedding: np.ndarray) -> bytes:
        self._check()
        if self.name in self.network.failing:
            raise rpc_failure(self.address, grpc.StatusCode.DEADLINE_EXCEEDED, "no leaf notice")
        with self.network.lock:
            self.network.entries[cid] = np.asarray(embedding, dtype=np.float32)
            self.network.origins[cid] = [self.name]
        return b"leaf"

    def search(
        self,
        embedding: np.ndarray,
        *,
        threshold: float | None = None,
        limit: int = 0,
        shrink: Sequence[float] = (),
        timeout: float | None = None,
    ) -> SearchResult:
        self._check()
        if self.name in self.network.failing:
            raise rpc_failure(self.address, grpc.StatusCode.DEADLINE_EXCEEDED, "deadline")
        theta = math.cos(PARAMETERS.beta0) if threshold is None else threshold
        q = embedding / np.linalg.norm(embedding)
        with self.network.lock:
            self.network.searches.append(
                {"peer": self.name, "threshold": threshold, "shrink": tuple(shrink)}
            )
            scored = [
                (float(np.dot(q, e / np.linalg.norm(e))), cid)
                for cid, e in self.network.entries.items()
                if cid not in self.network.hidden
            ]
            origins = {cid: tuple(o) for cid, o in self.network.origins.items()}
        matches = sorted(
            (Match(cid, s, origins[cid]) for s, cid in scored if s >= theta),
            key=lambda m: (-m.similarity, m.cid),
        )
        return SearchResult(tuple(matches[:limit] if limit else matches), True, 0)

    def status(self) -> NodeStatus:
        self._check()
        with self.network.lock:
            entries = len(self.network.entries)
        return NodeStatus(f"id-{self.name}", 5, PARAMETERS, 4, 2, entries)

    def close(self) -> None:
        self.closed = True


def vector(text: str) -> np.ndarray:
    """Deterministic unit vector of ``text``: hash-seeded noise plus a strong
    component per newsgroup of ``TOPICS`` the text mentions, so texts about
    the same topic are similar (cosine around 0.65) as with a real model."""
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
    v = np.random.default_rng(seed).normal(size=DIMENSION)
    for i, topic in enumerate(TOPICS):
        if topic in text:
            v[i] += 4.0
    return (v / np.linalg.norm(v)).astype(np.float32)


class FakeEmbedder:
    """Hash-seeded embeddings; remembers what was embedded on which side."""

    def __init__(self) -> None:
        self.documents: list[str] = []
        self.queries: list[str] = []
        self.closed = False

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.documents.extend(texts)
        return np.stack([vector("doc:" + t) for t in texts])

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        self.queries.extend(texts)
        return np.stack([vector("query:" + t) for t in texts])

    def close(self) -> None:
        self.closed = True


def fake_cid(data: bytes) -> str:
    return "bafk" + hashlib.sha256(data).hexdigest()[:32]


class FakeIpfs:
    """One private IPFS swarm: every machine's store sees every object.
    ``corrupt`` CIDs are served with altered bytes."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.adds: list[str] = []
        self.cats: list[tuple[str, str]] = []
        self.corrupt: set[str] = set()
        self.lock = threading.Lock()

    def store(self, url: str) -> FakeStore:
        return FakeStore(self, url)


class FakeStore:
    """The Kubo of one machine, by RPC URL."""

    def __init__(self, ipfs: FakeIpfs, url: str) -> None:
        self.ipfs = ipfs
        self.url = url
        self.closed = False

    def add(self, data: bytes, name: str) -> str:
        cid = fake_cid(data)
        with self.ipfs.lock:
            self.ipfs.objects[cid] = data
            self.ipfs.adds.append(self.url)
        return cid

    def cat(self, cid: str) -> bytes:
        with self.ipfs.lock:
            self.ipfs.cats.append((self.url, cid))
            if cid not in self.ipfs.objects:
                raise ServiceError(f"IPFS API at {self.url}: /api/v0/cat: HTTP 500: not found")
            data = self.ipfs.objects[cid]
        return data + b"!" if cid in self.ipfs.corrupt else data

    def close(self) -> None:
        self.closed = True


@dataclass
class Fakes:
    """Everything a run needs, wired together."""

    topology: Topology
    cluster: FakeCluster
    network: FakeNetwork
    embedder: FakeEmbedder
    ipfs: FakeIpfs
    connectors: Connectors


def make_topology(path: Path) -> Topology:
    """Three firewalled laptop peers and five server peers, S0 and S1 being
    the bootstrap and relay peers, as in the lab topology."""
    machines = {
        Machine.LAPTOP: MachineSpec(
            Machine.LAPTOP, None, "127.0.0.1", "var", "filenestd", "http://127.0.0.1:5001", None
        ),
        Machine.SERVER: MachineSpec(
            Machine.SERVER,
            "user@server",
            "10.0.0.2",
            "/srv",
            "/srv/filenestd",
            "http://127.0.0.1:5001",
            10000,
        ),
    }
    peers = [
        PeerSpec(f"L{i}", Machine.LAPTOP, 4101 + i, 7101 + i, False, False, True) for i in range(3)
    ] + [
        PeerSpec(f"S{i}", Machine.SERVER, 4201 + i, 7201 + i, i < 2, i < 2, False) for i in range(5)
    ]
    return Topology(
        path=path / "lab.toml",
        genesis=path / "genesis.json",
        embedder="embedder:50051",
        daemon=DaemonOptions("2s", "1s", "info", True),
        machines=machines,
        peers=peers,
    )


def make_fakes(topology: Topology) -> Fakes:
    cluster = FakeCluster(topology)
    network = FakeNetwork(cluster)
    embedder = FakeEmbedder()
    ipfs = FakeIpfs()
    connectors = Connectors(
        node=network.node,
        status=network.node,
        embedder=lambda address: embedder,
        store=ipfs.store,
    )
    return Fakes(topology, cluster, network, embedder, ipfs, connectors)


def write_corpus(root: Path, docs: int = 12, probes: int = 6) -> Path:
    """A small corpus in the layout of ``data/``: posts cycle through
    ``TOPICS``; every post has a few sentences."""
    for name, count in (("docs", docs), ("corpus-c0", probes)):
        (root / name).mkdir(parents=True)
        lines = ["file,topic"]
        for i in range(count):
            topic = TOPICS[i % len(TOPICS)]
            file = f"{name}-{i:04d}.txt"
            sentences = " ".join(
                f"Sentence {j} of post {i} in {name} talks about {topic} at some length."
                for j in range(8)
            )
            (root / name / file).write_text(sentences + "\n", encoding="utf-8")
            lines.append(f"{file},{topic}")
        (root / f"{name}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def write_topic_queries(path: Path) -> Path:
    path.write_text(
        "".join(
            f"{topic}\tnews about {topic}\n{topic}\tquestions on {topic}\n" for topic in TOPICS
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def topology(tmp_path: Path) -> Topology:
    return make_topology(tmp_path)


@pytest.fixture
def fakes(topology: Topology) -> Fakes:
    fakes = make_fakes(topology)
    fakes.cluster.start()
    return fakes


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def writer(tmp_path: Path) -> RunWriter:
    return RunWriter(tmp_path / "run")


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    return write_corpus(tmp_path / "data")


@pytest.fixture
def topic_queries(tmp_path: Path) -> Path:
    return write_topic_queries(tmp_path / "topics.tsv")


@pytest.fixture
def make() -> Any:
    """Access to the fake classes and helpers for tests that build their own."""

    class Make:
        clock = FakeClock
        cluster = FakeCluster
        fakes = staticmethod(make_fakes)
        topology = staticmethod(make_topology)
        rpc_failure = staticmethod(rpc_failure)
        vector = staticmethod(vector)
        fake_cid = staticmethod(fake_cid)
        corpus = staticmethod(write_corpus)
        topic_queries = staticmethod(write_topic_queries)

    return Make

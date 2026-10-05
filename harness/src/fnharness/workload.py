"""Workloads: the corpus, the queries, and the drivers that index, search
and fetch through FileNest's public surfaces while recording every call.

Indexing goes through the real ingest use case (``filenest.ingest.Ingestor``:
IPFS add, deduplication, embedding, index) with a ``RecordingEmbedder`` that
remembers each embedded text's vector, so the harness knows the exact vector
behind every acknowledged CID. That record is the ground truth: a brute-force
search over it is the exact answer a search must return (paper Lemma 1), and
every search is scored against it as it completes.

Every random choice (which live peer serves a call, which CIDs are fetched)
comes from a ``random.Random`` the caller seeds; draws happen in a fixed
order independent of thread timing, so a run without faults is reproducible
call for call. All clients are opened through ``Connectors``, which tests
replace with in-memory fakes.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import random
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
from filenest.extract import ExtractorRegistry
from filenest.ingest import DocumentEmbedder, Ingestor, IngestStatus
from filenest.sdk import Float32Array, ServiceError
from filenest.sdk.embedder import EmbedderClient
from filenest.sdk.node import NodeClient, NodeStatus, SearchResult
from filenest.sdk.storage import ContentStore, KuboStore

from fnharness.cluster import Cluster
from fnharness.metrics import Clock, StatusClient
from fnharness.records import OpRecord, RunWriter
from fnharness.topology import Machine, Topology

HARNESS_DIR = Path(__file__).resolve().parents[2]
"""The ``harness/`` directory of the source checkout (the harness is
installed editable and run from the repository)."""
DATA_DIR = HARNESS_DIR.parent / "data"
"""Default corpus directory: ``docs/``, ``corpus-c0/`` and their CSV labels."""
TOPIC_QUERIES = HARNESS_DIR / "queries" / "topics.tsv"
"""Hand-written topical queries, ``topic<TAB>query`` per line."""

PROBE_CHARS = 300
"""Target length of a document probe: about what a user pastes as a query."""
BOUNDARY = 1e-6
"""Similarities this close to the threshold may be rounded either way by the
peer (float32 wire format) and the harness, so such a CID is neither missing
when absent nor extra when present."""
LISTED = 20
"""At most this many missing and extra CIDs are recorded per search."""
TOPIC_TOP = 10
"""Topic precision is measured over this many top results."""
STATUS_TIMEOUT_S = 2.0
"""Deadline of a status sample: one sampling interval."""

_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")


@dataclass(frozen=True, slots=True)
class Document:
    """A post to index, with its newsgroup."""

    path: Path
    topic: str


QueryKind = Literal["topic", "probe"]
"""``topic``: a hand-written query, embedded on the query side of the model.
``probe``: the opening of a held-out post used as a query ("more like
this"), embedded on the document side. The two kinds have very different
similarity distributions, hence separate thresholds."""


@dataclass(frozen=True, slots=True)
class Query:
    """A search the harness runs."""

    label: str
    """Stable name: ``topic:<newsgroup>:<n>`` or ``probe:<post>``."""
    text: str
    topic: str
    """Newsgroup the query is about; topic precision counts results from it."""
    kind: QueryKind


@dataclass(frozen=True, slots=True)
class Dataset:
    """What a run indexes and asks."""

    documents: tuple[Document, ...]
    queries: tuple[Query, ...]
    """Topical queries first, then document probes."""


def load_documents(data_dir: Path, count: int) -> list[Document]:
    """The first ``count`` posts of ``data_dir/docs.csv`` (``file,topic``),
    in file order: the same posts in every run, whatever the seed."""
    rows = _labels(data_dir / "docs.csv", count)
    return [Document(data_dir / "docs" / file, topic) for file, topic in rows]


def load_topic_queries(path: Path) -> list[Query]:
    """Topical queries from ``path``: one ``topic<TAB>query`` per non-blank
    line, labelled ``topic:<topic>:<n>`` with n counting from 1 per topic."""
    queries: list[Query] = []
    per_topic: Counter[str] = Counter()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        topic, tab, text = line.partition("\t")
        if not tab or not topic.strip() or not text.strip():
            raise ValueError(f"{path}:{number}: want topic<TAB>query")
        topic = topic.strip()
        per_topic[topic] += 1
        queries.append(Query(f"topic:{topic}:{per_topic[topic]}", text.strip(), topic, "topic"))
    return queries


def load_probes(data_dir: Path, count: int) -> list[Query]:
    """Document-as-query probes: the opening of each of the first ``count``
    posts of the bootstrap corpus ``data_dir/corpus-c0`` (never indexed, so
    held out), labelled with its newsgroup."""
    return [
        Query(
            f"probe:{Path(file).stem}",
            probe_text((data_dir / "corpus-c0" / file).read_text(encoding="utf-8")),
            topic,
            "probe",
        )
        for file, topic in _labels(data_dir / "corpus-c0.csv", count)
    ]


def load_dataset(data_dir: Path, queries_file: Path, *, docs: int, probes: int) -> Dataset:
    """``docs`` posts to index, every topical query and ``probes`` probes."""
    return Dataset(
        documents=tuple(load_documents(data_dir, docs)),
        queries=tuple(load_topic_queries(queries_file) + load_probes(data_dir, probes)),
    )


def probe_text(text: str, target: int = PROBE_CHARS) -> str:
    """About ``target`` characters from the start of ``text``, whitespace
    collapsed, ending at a sentence end: the last one within ``target`` if it
    keeps at least half of it, else the first one after (up to twice the
    target), else the last word boundary within ``target``."""
    words = " ".join(text.split())
    if len(words) <= target:
        return words
    ends = [m.end() for m in _SENTENCE_END.finditer(words)]
    before = [end for end in ends if end <= target]
    if before and before[-1] >= target // 2:
        return words[: before[-1]]
    after = [end for end in ends if target < end <= 2 * target]
    if after:
        return words[: after[0]]
    cut = words.rfind(" ", 0, target)
    return words[: cut if cut > 0 else target]


def _labels(path: Path, count: int) -> list[tuple[str, str]]:
    """The first ``count`` ``(file, topic)`` rows of a label CSV."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = [(row["file"], row["topic"]) for row in csv.DictReader(f)]
    if not 0 <= count <= len(rows):
        raise ValueError(f"{path} lists {len(rows)} posts, {count} requested")
    return rows[:count]


class PeerClient(Protocol):
    """What the harness uses of a peer's API (``NodeClient``)."""

    def deduplicate(self, cid: str) -> bool:
        """Whether ``cid`` is indexed; registers the peer as an origin if so."""
        ...

    def index(self, cid: str, embedding: Float32Array) -> bytes:
        """Index ``(cid, embedding)``; return the leaf key."""
        ...

    def search(
        self,
        embedding: Float32Array,
        *,
        threshold: float | None = None,
        limit: int = 0,
        shrink: Sequence[float] = (),
        timeout: float | None = None,
    ) -> SearchResult:
        """Search with a per-call deadline."""
        ...

    def status(self) -> NodeStatus:
        """Identity, parameters and hosted state."""
        ...

    def close(self) -> None:
        """Release the connection."""
        ...


class Embedder(DocumentEmbedder, Protocol):
    """What the harness uses of the embedding service (``EmbedderClient``)."""

    def embed_queries(self, texts: Sequence[str]) -> Float32Array:
        """E(q) for each text, shape ``(len(texts), dim)``."""
        ...

    def close(self) -> None:
        """Release the connection."""
        ...


class Store(ContentStore, Protocol):
    """A content store the harness can close (``KuboStore``)."""

    def close(self) -> None:
        """Release the connection pool."""
        ...


def status_client(address: str) -> NodeClient:
    """A peer client for status sampling, whose deadline is one interval."""
    return NodeClient(address, timeout=STATUS_TIMEOUT_S)


@dataclass(frozen=True)
class Connectors:
    """How the harness opens clients, each from an address: a peer's API
    (``host:port``), the embedding service, or a Kubo RPC URL. The defaults
    are the SDK clients; tests substitute fakes."""

    node: Callable[[str], PeerClient] = NodeClient
    status: Callable[[str], StatusClient] = status_client
    embedder: Callable[[str], Embedder] = EmbedderClient
    store: Callable[[str], Store] = KuboStore


class Clients:
    """The clients of one run, opened on first use and closed together: one
    per peer API address (a restarted peer keeps its address and the gRPC
    channel reconnects), one Kubo store per machine, one embedder. The SDK
    clients are safe for concurrent calls, so drivers share them."""

    def __init__(self, connectors: Connectors, topology: Topology) -> None:
        self._connectors = connectors
        self._topology = topology
        self._nodes: dict[str, PeerClient] = {}
        self._stores: dict[Machine, Store] = {}
        self._embedder: Embedder | None = None
        self._lock = threading.Lock()

    def node(self, address: str) -> PeerClient:
        """The client of the peer API at ``address``."""
        with self._lock:
            client = self._nodes.get(address)
            if client is None:
                client = self._nodes[address] = self._connectors.node(address)
            return client

    def store(self, machine: Machine) -> Store:
        """The Kubo of ``machine``, reached from the orchestrator."""
        with self._lock:
            store = self._stores.get(machine)
            if store is None:
                url = self._topology.machines[machine].kubo_api_from_orchestrator
                store = self._stores[machine] = self._connectors.store(url)
            return store

    def embedder(self) -> Embedder:
        """The embedding service of the topology."""
        with self._lock:
            if self._embedder is None:
                self._embedder = self._connectors.embedder(self._topology.embedder)
            return self._embedder

    def close(self) -> None:
        """Close every client opened so far."""
        with self._lock:
            closing: list[PeerClient | Store | Embedder] = [
                *self._nodes.values(),
                *self._stores.values(),
            ]
            if self._embedder is not None:
                closing.append(self._embedder)
            self._nodes, self._stores, self._embedder = {}, {}, None
        for client in closing:
            client.close()


def pick_live(cluster: Cluster, u: float, candidates: Sequence[str]) -> str:
    """The live peer at fraction ``u`` in ``[0, 1)`` of the live
    ``candidates``. Drawing ``u`` ahead keeps the random stream independent of
    which peers happen to be down."""
    live = [name for name in candidates if cluster.alive(name)]
    if not live:
        raise RuntimeError(f"no live peer among {', '.join(candidates)}")
    return live[int(u * len(live))]


@runtime_checkable
class _RpcStatus(Protocol):
    """The status interface of ``grpc.RpcError``, the cause of a gRPC
    ``ServiceError``."""

    def code(self) -> Any: ...

    def details(self) -> str | None: ...


def describe_error(err: ServiceError) -> str:
    """``CODE: details`` of a failed gRPC call (the form ``OpRecord.error``
    takes); the SDK's message for other failures, e.g. of Kubo."""
    cause = err.__cause__
    if isinstance(cause, _RpcStatus):
        return f"{cause.code().name}: {cause.details()}"
    return str(err)


class RecordingEmbedder:
    """The ``DocumentEmbedder`` port of ``filenest.ingest`` around the real
    embedder, remembering the vector of every text it embeds, so the harness
    can recover the exact vector the Ingestor indexed: re-extract the text
    with the same registry and look it up. Identical texts have identical
    embeddings, so keying by text is exact."""

    def __init__(self, inner: DocumentEmbedder) -> None:
        self._inner = inner
        self._vectors: dict[str, Float32Array] = {}
        self._lock = threading.Lock()

    def embed_documents(self, texts: Sequence[str]) -> Float32Array:
        vectors = self._inner.embed_documents(texts)
        with self._lock:
            for text, vector in zip(texts, vectors, strict=True):
                self._vectors[text] = vector.copy()
        return vectors

    def vector(self, text: str) -> Float32Array:
        """The vector ``text`` was embedded to; KeyError if it never was."""
        with self._lock:
            return self._vectors[text]


@dataclass(frozen=True, slots=True)
class IndexedObject:
    """An object whose index call succeeded."""

    cid: str
    document: Document
    vector: Float32Array
    origin: str
    """Peer that indexed it first."""
    machine: Machine
    """Machine whose Kubo stored its bytes first."""
    sha256: str
    """Hex digest of the original file bytes."""


@dataclass(frozen=True, slots=True)
class Evaluation:
    """A search answer scored against the brute-force answer."""

    expected: int
    recall: float
    precision: float
    missing: tuple[str, ...]
    """Expected CIDs not returned, most similar first."""
    extra: tuple[str, ...]
    """Returned CIDs not expected, in answer order."""


class GroundTruth:
    """The acknowledged index: every object whose index call succeeded, with
    the vector it was indexed with. Thread-safe; the first acknowledgement of
    a CID wins (a later one carries the same content, hence vector)."""

    def __init__(self) -> None:
        self._objects: dict[str, IndexedObject] = {}
        self._cids: list[str] = []
        self._matrix: npt.NDArray[np.float64] = np.zeros((0, 0))
        self._lock = threading.Lock()

    def add(self, obj: IndexedObject) -> None:
        """Record an acknowledged object unless its CID is known."""
        with self._lock:
            self._objects.setdefault(obj.cid, obj)

    def get(self, cid: str) -> IndexedObject | None:
        """The object with ``cid``, if acknowledged."""
        with self._lock:
            return self._objects.get(cid)

    def __contains__(self, cid: object) -> bool:
        with self._lock:
            return cid in self._objects

    def __len__(self) -> int:
        with self._lock:
            return len(self._objects)

    def objects(self) -> list[IndexedObject]:
        """Every acknowledged object, ordered by document path (independent
        of the order in which concurrent calls completed)."""
        with self._lock:
            objects = list(self._objects.values())
        return sorted(objects, key=lambda obj: str(obj.document.path))

    def evaluate(self, query: Float32Array, threshold: float, answer: Sequence[str]) -> Evaluation:
        """Score ``answer`` (CIDs in answer order) for a search with embedding
        ``query`` and similarity ``threshold`` against brute force over the
        acknowledged objects. Similarities within ``BOUNDARY`` of the
        threshold count as matches when returned and are not missed when
        absent; recall is 1 for an empty expected set and precision 1 for an
        empty answer."""
        cids, matrix = self._snapshot()
        similarity = matrix @ _unit(query) if cids else np.zeros(0)
        order = np.argsort(-similarity, kind="stable")
        required = [cids[i] for i in order if similarity[i] - threshold > BOUNDARY]
        borderline = {cids[i] for i in np.flatnonzero(np.abs(similarity - threshold) <= BOUNDARY)}
        returned = list(dict.fromkeys(answer))
        returned_set = set(returned)
        expected = set(required) | (borderline & returned_set)
        hits = len(returned_set & expected)
        return Evaluation(
            expected=len(expected),
            recall=hits / len(expected) if expected else 1.0,
            precision=hits / len(returned) if returned else 1.0,
            missing=tuple(cid for cid in required if cid not in returned_set),
            extra=tuple(cid for cid in returned if cid not in expected),
        )

    def topic_precision(self, answer: Sequence[str], topic: str) -> float | None:
        """Fraction of the top ``TOPIC_TOP`` CIDs of ``answer`` whose post is
        from ``topic``; None for an empty answer. CIDs the harness never saw
        acknowledged have no known topic and count as off-topic."""
        top = answer[:TOPIC_TOP]
        if not top:
            return None
        with self._lock:
            on_topic = sum(
                1
                for cid in top
                if (obj := self._objects.get(cid)) is not None and obj.document.topic == topic
            )
        return on_topic / len(top)

    def _snapshot(self) -> tuple[list[str], npt.NDArray[np.float64]]:
        """The CIDs and their unit vectors as rows, rebuilt only after
        objects were added."""
        with self._lock:
            if len(self._cids) != len(self._objects):
                self._cids = list(self._objects)
                self._matrix = np.stack([_unit(obj.vector) for obj in self._objects.values()])
            return self._cids, self._matrix


@dataclass(frozen=True)
class RunContext:
    """What every driver shares: the peers, the run's clients, the run being
    written, the clock, the acknowledged index, and the fault injector's view
    of crashed peers (``OpRecord.peers_down``)."""

    cluster: Cluster
    clients: Clients
    writer: RunWriter
    clock: Clock
    truth: GroundTruth
    down: Callable[[], frozenset[str]]

    def record(self, record: OpRecord) -> OpRecord:
        """Append ``record`` to the run and return it."""
        self.writer.append(record)
        return record


@dataclass(frozen=True, slots=True)
class IngestJob:
    """A document to add, from any live peer except ``avoid``."""

    document: Document
    avoid: str | None = None


class IngestRunner:
    """Adds documents through the full ingest pipeline from seeded-random live
    origins, ``workers`` at a time, one OpRecord per call.

    The origin's own API and its machine's Kubo serve the call, as for a user
    of that peer. A successful call records ``indexed`` or ``duplicate``; an
    ``indexed`` object enters the ground truth with the vector the Ingestor
    sent. A failing service call is recorded with its gRPC status; any other
    exception (an unreadable corpus file) aborts the run.
    """

    def __init__(
        self,
        ctx: RunContext,
        embedder: RecordingEmbedder,
        extractor: ExtractorRegistry,
        *,
        workers: int,
    ) -> None:
        self._ctx = ctx
        self._embedder = embedder
        self._extractor = extractor
        self._workers = workers
        self._peers = [p.name for p in ctx.cluster.topology.peers]

    def run(
        self,
        jobs: Sequence[IngestJob],
        rng: random.Random,
        *,
        op: Literal["index", "dedup"] = "index",
    ) -> list[OpRecord]:
        """Run ``jobs``; return their records in job order. ``op`` labels the
        records: ``dedup`` for re-adds of content already indexed."""
        draws = [rng.random() for _ in jobs]
        with ThreadPoolExecutor(max_workers=self._workers) as pool:
            return list(pool.map(partial(self._ingest, op=op), jobs, draws))

    def _ingest(self, job: IngestJob, u: float, *, op: Literal["index", "dedup"]) -> OpRecord:
        ctx = self._ctx
        peer = pick_live(ctx.cluster, u, [name for name in self._peers if name != job.avoid])
        info = ctx.cluster.info(peer)
        ingestor = Ingestor(
            ctx.clients.store(info.machine),
            self._embedder,
            ctx.clients.node(info.api),
            self._extractor,
        )
        t, peers_down, began = ctx.clock.now(), len(ctx.down()), time.perf_counter()
        try:
            result = ingestor.add(job.document.path)
        except ServiceError as err:
            return ctx.record(
                OpRecord(
                    t=t,
                    op=op,
                    peer=peer,
                    ok=False,
                    latency_ms=_ms_since(began),
                    error=describe_error(err),
                    peers_down=peers_down,
                )
            )
        latency = _ms_since(began)
        if result.status is IngestStatus.INDEXED:
            data = job.document.path.read_bytes()
            vector = self._embedder.vector(self._extractor.extract(job.document.path, data))
            ctx.truth.add(
                IndexedObject(
                    cid=result.cid,
                    document=job.document,
                    vector=vector,
                    origin=peer,
                    machine=info.machine,
                    sha256=hashlib.sha256(data).hexdigest(),
                )
            )
        return ctx.record(
            OpRecord(
                t=t,
                op=op,
                peer=peer,
                ok=True,
                latency_ms=latency,
                cid=result.cid,
                status=result.status.value,
                peers_down=peers_down,
            )
        )


@dataclass(frozen=True, slots=True)
class EmbeddedQuery:
    """A query with its embedding and the similarity threshold it is
    searched (and scored) with."""

    query: Query
    vector: Float32Array
    threshold: float


def embed_queries(
    embedder: Embedder, queries: Sequence[Query], thresholds: Mapping[QueryKind, float]
) -> list[EmbeddedQuery]:
    """Embed every query once - topical queries on the query side, probes on
    the document side, one batched call per kind - and attach its kind's
    threshold; the vectors are reused by every search of the run."""
    embed: dict[QueryKind, Callable[[Sequence[str]], Float32Array]] = {
        "topic": embedder.embed_queries,
        "probe": embedder.embed_documents,
    }
    vectors: dict[int, Float32Array] = {}
    for kind, side in embed.items():
        positions = [i for i, q in enumerate(queries) if q.kind == kind]
        if positions:
            batch = side([queries[i].text for i in positions])
            vectors.update(zip(positions, batch, strict=True))
    return [EmbeddedQuery(q, vectors[i], thresholds[q.kind]) for i, q in enumerate(queries)]


class QueryRunner:
    """Runs searches at seeded-random live peers, ``workers`` at a time, and
    scores each answer against the ground truth at the query's threshold as
    it arrives: one OpRecord per search with completeness, recall,
    precision, missing and extra CIDs, peers down and topic precision.

    Searches pass the numeric threshold explicitly so the peer and the brute
    force use the same one, and ask for every match (no limit). ``timeout_s``
    is the client deadline; the peer answers shortly before it with whatever
    branches have replied (``complete = false``).
    """

    def __init__(self, ctx: RunContext, *, workers: int, timeout_s: float) -> None:
        self._ctx = ctx
        self._workers = workers
        self._timeout = timeout_s
        self._peers = [p.name for p in ctx.cluster.topology.peers]
        self._returned: set[str] = set()
        self._lock = threading.Lock()

    @property
    def returned(self) -> frozenset[str]:
        """Every CID returned by a search of this runner so far."""
        with self._lock:
            return frozenset(self._returned)

    def run(
        self,
        queries: Sequence[EmbeddedQuery],
        rng: random.Random,
        *,
        peers: Sequence[str] | None = None,
        shrink: Sequence[float] = (),
        label_prefix: str = "",
        duration_s: float | None = None,
    ) -> list[OpRecord]:
        """Search ``queries`` at live peers among ``peers`` (default: all)
        with shrink factors ``shrink`` (empty: the peers' defaults), labelling
        records ``label_prefix + query.label``. With ``duration_s`` the
        queries are cycled until that many seconds have passed (load during a
        fault window); otherwise each runs once. Returns the records in start
        order."""
        jobs = self._jobs(queries, rng, duration_s)
        lock = threading.Lock()
        candidates = list(self._peers if peers is None else peers)

        def work() -> list[OpRecord]:
            records: list[OpRecord] = []
            while True:
                with lock:
                    job = next(jobs, None)
                if job is None:
                    return records
                records.append(self._search(*job, candidates, shrink, label_prefix))

        with ThreadPoolExecutor(max_workers=self._workers) as pool:
            futures = [pool.submit(work) for _ in range(self._workers)]
            records = [record for future in futures for record in future.result()]
        return sorted(records, key=lambda record: record.t)

    def _jobs(
        self, queries: Sequence[EmbeddedQuery], rng: random.Random, duration_s: float | None
    ) -> Iterator[tuple[EmbeddedQuery, float]]:
        """The (query, peer draw) sequence, drawn in a fixed order whatever
        the timing of the workers that consume it."""
        if duration_s is None:
            for item in queries:
                yield item, rng.random()
            return
        deadline = self._ctx.clock.now() + duration_s
        for item in itertools.cycle(queries):
            if self._ctx.clock.now() >= deadline:
                return
            yield item, rng.random()

    def _search(
        self,
        item: EmbeddedQuery,
        u: float,
        candidates: Sequence[str],
        shrink: Sequence[float],
        label_prefix: str,
    ) -> OpRecord:
        ctx = self._ctx
        peer = pick_live(ctx.cluster, u, candidates)
        client = ctx.clients.node(ctx.cluster.info(peer).api)
        label = label_prefix + item.query.label
        t, peers_down, began = ctx.clock.now(), len(ctx.down()), time.perf_counter()
        try:
            result = client.search(
                item.vector, threshold=item.threshold, shrink=shrink, timeout=self._timeout
            )
        except ServiceError as err:
            return ctx.record(
                OpRecord(
                    t=t,
                    op="search",
                    peer=peer,
                    ok=False,
                    latency_ms=_ms_since(began),
                    error=describe_error(err),
                    query=label,
                    peers_down=peers_down,
                )
            )
        latency = _ms_since(began)
        answer = [match.cid for match in result.matches]
        with self._lock:
            self._returned.update(answer)
        score = ctx.truth.evaluate(item.vector, item.threshold, answer)
        return ctx.record(
            OpRecord(
                t=t,
                op="search",
                peer=peer,
                ok=True,
                latency_ms=latency,
                query=label,
                complete=result.complete,
                failed_branches=result.failed_branches,
                results=len(answer),
                expected=score.expected,
                recall=score.recall,
                precision=score.precision,
                missing=list(score.missing[:LISTED]),
                extra=list(score.extra[:LISTED]),
                peers_down=peers_down,
                topic_precision=ctx.truth.topic_precision(answer, item.query.topic),
            )
        )


class GetRunner:
    """Fetches search results from IPFS the way a user does after a search
    (paper Figure 1b, step 6), across machines: each sampled CID is read
    through the Kubo of a machine other than the one that stored it (the same
    machine only in a one-machine topology) and its SHA-256 is compared with
    the original file's. The record's peer is a seeded-random peer of the
    fetching machine, standing for the user who fetches."""

    def __init__(self, ctx: RunContext) -> None:
        self._ctx = ctx

    def run(self, cids: Iterable[str], count: int, rng: random.Random) -> list[OpRecord]:
        """Fetch a seeded sample of ``count`` acknowledged CIDs among ``cids``
        (fewer if there are fewer); return the records."""
        known = sorted(cid for cid in set(cids) if cid in self._ctx.truth)
        return [self._get(cid, rng) for cid in rng.sample(known, min(count, len(known)))]

    def _get(self, cid: str, rng: random.Random) -> OpRecord:
        ctx = self._ctx
        obj = ctx.truth.get(cid)
        if obj is None:
            raise KeyError(cid)
        topology = ctx.cluster.topology
        machines = sorted(m for m in topology.machines if topology.on(m))
        others = [m for m in machines if m is not obj.machine] or [obj.machine]
        machine = rng.choice(others)
        peer = rng.choice([p.name for p in topology.on(machine)])
        t, peers_down, began = ctx.clock.now(), len(ctx.down()), time.perf_counter()
        try:
            data = ctx.clients.store(machine).cat(cid)
        except ServiceError as err:
            return ctx.record(
                OpRecord(
                    t=t,
                    op="get",
                    peer=peer,
                    ok=False,
                    latency_ms=_ms_since(began),
                    error=describe_error(err),
                    cid=cid,
                    peers_down=peers_down,
                )
            )
        latency = _ms_since(began)
        digest = hashlib.sha256(data).hexdigest()
        ok = digest == obj.sha256
        return ctx.record(
            OpRecord(
                t=t,
                op="get",
                peer=peer,
                ok=ok,
                latency_ms=latency,
                error=None if ok else f"content mismatch: sha256 {digest}, want {obj.sha256}",
                cid=cid,
                peers_down=peers_down,
            )
        )


def _unit(vector: Float32Array) -> npt.NDArray[np.float64]:
    """``vector`` scaled to unit length in float64, as the peers compute
    cosine similarity (float64 arithmetic on float32 components)."""
    v = np.asarray(vector, dtype=np.float64)
    return v / np.linalg.norm(v)


def _ms_since(began: float) -> float:
    """Milliseconds since the ``time.perf_counter`` reading ``began``."""
    return (time.perf_counter() - began) * 1000

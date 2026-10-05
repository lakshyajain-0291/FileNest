"""The experiment's scenarios (S0-S7 of docs/EXPERIMENT_PLAN.md) and the run
lifecycle around them.

``run_scenario`` owns a run from start to end: it starts the cluster fresh,
samples peer status throughout, reads the network's genesis parameters from
a peer, hands the scenario a ``Session``, and always - also when the scenario
fails or is interrupted - writes the manifest, collects every peer's log and
trace, and stops the cluster. A scenario only composes the session's steps
(ingest, settle, search, get, faults) into phases.

Scenario parameters are chosen for the 45-peer lab network (``k_r = 3``):
random fault plans keep at most ``k_r - 1 = 2`` peers down, the bound under
which replication should keep every answer exact, and spare the bootstrap
and relay peers, whose loss is the separate correlated-failure scenario S5.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import random
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any, Literal, Protocol

import numpy as np
from filenest.calibrate import calibrate
from filenest.extract import default_registry
from filenest.sdk.node import NodeStatus, Parameters

from fnharness.cluster import Cluster
from fnharness.faults import FaultInjector, FaultPlan, infrastructure, peers_on
from fnharness.metrics import Clock, StatusPoller, SystemClock, phase
from fnharness.records import OpRecord, PeerRecord, RunManifest, RunWriter
from fnharness.topology import Machine, Topology
from fnharness.workload import (
    Clients,
    Connectors,
    Dataset,
    EmbeddedQuery,
    GetRunner,
    GroundTruth,
    IngestJob,
    IngestRunner,
    QueryKind,
    QueryRunner,
    RecordingEmbedder,
    RunContext,
    embed_queries,
    pick_live,
)

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Workload:
    """Parameters every scenario shares (the corpus sizes are the dataset's)."""

    workers: int = 8
    """Concurrent ingest and search calls."""
    topic_threshold: float = 0.40
    """Similarity threshold of topical queries. Query-document similarities
    of the model (Qwen3-Embedding-0.6B on 20 Newsgroups) are low: at 0.40 a
    topical query matches about 2-40 of the 1,000 posts with top-10 topic
    precision 0.7-1.0, while the genesis default cos(beta0) = cos(50 deg)
    = 0.64 matches almost nothing."""
    probe_threshold: float = 0.60
    """Similarity threshold of document probes (document-side embeddings,
    hence document-document similarities, which run higher)."""
    settle_s: float = 5.0
    """Pause after ingestion and recoveries, so depth-1 root gossip (every
    root publish interval, 1 s on the lab network) reaches every peer before
    queries are scored."""
    gets: int = 50
    """Search results fetched from IPFS across machines (S0)."""
    search_timeout_s: float = 10.0
    """Client deadline of a search; a peer answers partially just before."""
    status_interval_s: float = 2.0
    """Period of the GetStatus samples of every peer."""


class Session:
    """A scenario's handle on the running experiment: the steps it composes,
    each recorded, with random streams derived from the run's seed by name
    so that one phase's draws never depend on another's."""

    def __init__(
        self,
        ctx: RunContext,
        *,
        dataset: Dataset,
        workload: Workload,
        seed: int,
        genesis: Parameters,
        injector: FaultInjector,
    ) -> None:
        self.ctx = ctx
        self.dataset = dataset
        self.workload = workload
        self.seed = seed
        self.genesis = genesis
        self.injector = injector
        self.thresholds: dict[QueryKind, float] = {
            "topic": workload.topic_threshold,
            "probe": workload.probe_threshold,
        }
        self.parameters: dict[str, Any] = {}
        """Parameters the scenario derives while running (e.g. calibrated
        shrink factors); they join the manifest's parameters."""
        self.embedder = RecordingEmbedder(ctx.clients.embedder())
        self._ingest = IngestRunner(
            ctx, self.embedder, default_registry(), workers=workload.workers
        )
        self._search = QueryRunner(
            ctx, workers=workload.workers, timeout_s=workload.search_timeout_s
        )
        self._get = GetRunner(ctx)
        self._queries: list[EmbeddedQuery] | None = None

    @property
    def topology(self) -> Topology:
        """The topology the cluster runs."""
        return self.ctx.cluster.topology

    def rng(self, stream: str) -> random.Random:
        """The random stream ``stream`` of this run."""
        return random.Random(f"{self.seed}:{stream}")

    def phase(self, name: str) -> AbstractContextManager[None]:
        """Bracket a phase in the run's timeline."""
        return phase(self.ctx.writer, self.ctx.clock, name)

    @contextmanager
    def faults(self) -> Iterator[None]:
        """Run the scenario's fault plan for the duration of the block (phase
        ``faults``); events not yet due when the block ends are cancelled."""
        with self.phase("faults"), self.injector:
            yield

    def ingest(
        self,
        jobs: Sequence[IngestJob] | None = None,
        *,
        name: str = "ingest",
        op: Literal["index", "dedup"] = "index",
    ) -> list[OpRecord]:
        """Phase ``name``: add ``jobs`` (default: every document) through the
        ingest pipeline."""
        if jobs is None:
            jobs = [IngestJob(document) for document in self.dataset.documents]
        with self.phase(name):
            records = self._ingest.run(jobs, self.rng(name), op=op)
        statuses = Counter(record.status or "failed" for record in records)
        _log.info("%s: %s; %d objects acknowledged", name, dict(statuses), len(self.ctx.truth))
        return records

    def settle(self) -> None:
        """Phase ``settle``: wait ``settle_s`` for gossip to spread."""
        with self.phase("settle"):
            self.ctx.clock.sleep(self.workload.settle_s, threading.Event())

    def queries(self) -> list[EmbeddedQuery]:
        """Every query of the dataset, embedded once per run, with its kind's
        threshold."""
        if self._queries is None:
            self._queries = embed_queries(
                self.ctx.clients.embedder(), self.dataset.queries, self.thresholds
            )
        return self._queries

    def search(
        self,
        name: str,
        queries: Sequence[EmbeddedQuery] | None = None,
        *,
        peers: Sequence[str] | None = None,
        shrink: Sequence[float] = (),
        label_prefix: str = "",
        duration_s: float | None = None,
    ) -> list[OpRecord]:
        """Phase ``name``: run ``queries`` (default: all) as in
        ``QueryRunner.run``."""
        chosen = self.queries() if queries is None else queries
        with self.phase(name):
            records = self._search.run(
                chosen,
                self.rng(name),
                peers=peers,
                shrink=shrink,
                label_prefix=label_prefix,
                duration_s=duration_s,
            )
        answered = [r for r in records if r.ok]
        _log.info(
            "%s: %d searches, %d failed, %d incomplete, mean recall %.4f",
            name,
            len(records),
            len(records) - len(answered),
            sum(1 for r in answered if not r.complete),
            fmean(r.recall for r in answered if r.recall is not None) if answered else math.nan,
        )
        return records

    def get(self, name: str = "get") -> list[OpRecord]:
        """Phase ``name``: fetch ``gets`` search results across machines."""
        with self.phase(name):
            records = self._get.run(self._search.returned, self.workload.gets, self.rng(name))
        _log.info("%s: %d of %d verified", name, sum(r.ok for r in records), len(records))
        return records


class Scenario(Protocol):
    """One experiment: what it runs on a fresh cluster."""

    @property
    def name(self) -> str:
        """``S0`` ... ``S7``."""
        ...

    @property
    def faults(self) -> FaultPlan | None:
        """The random fault plan the session's injector executes, if any."""
        ...

    def parameters(self) -> dict[str, Any]:
        """The scenario's own parameters, for the manifest."""
        ...

    def run(self, session: Session) -> None:
        """Drive the experiment."""
        ...


DESCRIPTIONS: Mapping[str, str] = {
    "S0": "Baseline: ingest every post from random origins, then queries and "
    "cross-machine gets; no faults",
    "S1": "Deduplication: re-add posts from peers other than their first origin",
    "S2": "Crash-stop during queries: random kills, at most 2 down, no restart",
    "S3": "Crash during ingestion: random kills while indexing, then queries",
    "S4": "Crash-restart churn during queries: restart after 10-60 s, same identity",
    "S5": "Correlated failure: lose every laptop peer, then both bootstrap peers",
    "S6": "Recall-calibrated pruning: exact versus calibrated shrink factors",
    "S7": "Replication A/B: S2's fault plan; run once with --genesis "
    "data/genesis-kr1.json (k_r = 1) and once with data/genesis.json (k_r = 3)",
}
"""Every scenario by name, as ``fnharness list`` shows them."""


@dataclass(frozen=True)
class Baseline:
    """S0: the whole pipeline without faults. Answers must equal brute force
    (Lemma 1); gives latency, load per peer and cross-machine fetches."""

    name: str = "S0"
    faults: None = None

    def parameters(self) -> dict[str, Any]:
        return {}

    def run(self, session: Session) -> None:
        session.ingest()
        session.settle()
        session.search("queries")
        session.get()


@dataclass(frozen=True)
class Deduplication:
    """S1: after indexing everything, re-add ``readds`` acknowledged posts,
    each from a live peer other than its first origin. Every re-add should
    come back ``duplicate`` (op ``dedup``): the peer joins the origin list
    (trace ``dedup.origin``) and nothing is embedded or indexed again. The
    final queries check that answers stay exact, without duplicate entries."""

    readds: int = 200
    name: str = "S1"
    faults: None = None

    def parameters(self) -> dict[str, Any]:
        return {"readds": self.readds}

    def run(self, session: Session) -> None:
        session.ingest()
        session.settle()
        acknowledged = session.ctx.truth.objects()
        chosen = session.rng("readd").sample(acknowledged, min(self.readds, len(acknowledged)))
        jobs = [IngestJob(obj.document, avoid=obj.origin) for obj in chosen]
        session.ingest(jobs, name="dedup", op="dedup")
        session.search("queries")


@dataclass(frozen=True)
class QueryFaults:
    """S2, S4 and S7: index without faults, then search continuously while
    the fault plan runs, from the start of the plan until ``tail_s`` after
    its window (so the last crashes and restarts are observed too)."""

    name: str
    plan: FaultPlan
    tail_s: float

    @property
    def faults(self) -> FaultPlan:
        return self.plan

    def parameters(self) -> dict[str, Any]:
        return {"faults": self.plan.describe(), "tail_s": self.tail_s}

    def run(self, session: Session) -> None:
        session.ingest()
        session.settle()
        duration = self.plan.start_after_s + self.plan.duration_s + self.tail_s
        with session.faults():
            session.search("queries", duration_s=duration)


@dataclass(frozen=True)
class IngestFaults:
    """S3: index while the fault plan runs, then query the survivors. Failed
    inserts are the failed ``index`` ops; every acknowledged object must still
    be found (recall 1) with at most ``k_r - 1`` peers down."""

    plan: FaultPlan
    name: str = "S3"

    @property
    def faults(self) -> FaultPlan:
        return self.plan

    def parameters(self) -> dict[str, Any]:
        return {"faults": self.plan.describe()}

    def run(self, session: Session) -> None:
        with session.faults():
            session.ingest()
        session.settle()
        session.search("queries")


@dataclass(frozen=True)
class CorrelatedFailure:
    """S5: correlated failures, one query pass per state.

    1. Every peer on ``machine`` crashes at once (machine loss); queries run
       at the other machine's peers, showing which answers lose completeness.
    2. Those peers restart (empty, as after any crash) and the network
       settles; queries show what the restart recovered.
    3. Both bootstrap peers crash; queries run at the remaining peers. A
       seeded-random ordinary peer (neither bootstrap, relay nor firewalled)
       is then crashed and restarted, so it must join without any bootstrap
       peer, and queries run at it alone if it came up.
    4. The bootstrap peers restart; a last pass shows the end state.
    """

    machine: Machine = Machine.LAPTOP
    name: str = "S5"
    faults: None = None

    def parameters(self) -> dict[str, Any]:
        return {"machine": self.machine.value}

    def run(self, session: Session) -> None:
        topology = session.topology
        lost = peers_on(topology, self.machine)
        survivors = [p.name for p in topology.peers if p.machine is not self.machine]
        bootstrap = [p.name for p in topology.peers if p.bootstrap]
        ordinary = [
            p.name
            for p in topology.peers
            if not (p.bootstrap or p.relay_service or p.behind_firewall)
        ]
        if not lost or not survivors:
            raise ValueError(f"S5 needs peers on {self.machine} and on another machine")
        if not ordinary:
            raise ValueError("S5 needs a peer that is neither bootstrap, relay nor firewalled")
        joiner = session.rng("joiner").choice(ordinary)
        session.parameters["joiner"] = joiner

        session.ingest()
        session.settle()
        session.search("queries-before")
        with session.phase(f"{self.machine}-down"):
            session.injector.crash_group(lost)
            session.search(f"queries-{self.machine}-down", peers=survivors)
            session.injector.restart_group(lost)
        session.settle()
        session.search(f"queries-{self.machine}-restarted")
        with session.phase("bootstrap-down"):
            session.injector.crash_group(bootstrap)
            session.search(
                "queries-bootstrap-down",
                peers=[p.name for p in topology.peers if not p.bootstrap],
            )
            session.injector.crash_group([joiner])
            session.injector.restart_group([joiner])
            if session.ctx.cluster.alive(joiner):
                session.search("queries-joiner", peers=[joiner])
            else:
                _log.warning("%s did not come back without bootstrap peers", joiner)
            session.injector.restart_group(bootstrap)
        session.settle()
        session.search("queries-after")


@dataclass(frozen=True)
class Calibration:
    """S6: recall-calibrated pruning (paper Section 5.3) without faults.

    Topical queries and document probes are searched at different
    thresholds, and lambda* depends on the threshold, so each kind is
    calibrated on its own: a seeded split puts ``validation_fraction`` of the
    kind's queries aside, and ``filenest.calibrate`` finds lambda* for every
    end-to-end recall target in ``targets`` from exact searches at one live
    peer (to within ``tolerance``). The remaining queries then run once exact
    (every lambda = 1, labels ``exact:``) and once per target with their
    kind's lambda* (labels ``rho=<target>:``); traces give the fan-out of
    each. The calibration results join the manifest."""

    targets: tuple[float, ...] = (0.9, 0.95, 0.99)
    validation_fraction: float = 0.25
    tolerance: float = 0.01
    name: str = "S6"
    faults: None = None

    def parameters(self) -> dict[str, Any]:
        return {
            "targets": list(self.targets),
            "validation_fraction": self.validation_fraction,
            "tolerance": self.tolerance,
        }

    def run(self, session: Session) -> None:
        if not 0 < self.validation_fraction < 1:
            raise ValueError(f"validation fraction {self.validation_fraction}, want (0, 1)")
        kinds = Counter(q.kind for q in session.dataset.queries)
        if any(count < 2 for count in kinds.values()):
            raise ValueError(f"S6 needs at least 2 queries of each kind, has {dict(kinds)}")
        session.ingest()
        session.settle()
        rng = session.rng("calibration")
        peer = pick_live(
            session.ctx.cluster, rng.random(), [p.name for p in session.topology.peers]
        )
        node = session.ctx.clients.node(session.ctx.cluster.info(peer).api)
        depth = session.genesis.max_depth
        tests: dict[QueryKind, list[EmbeddedQuery]] = {}
        shrinks: dict[QueryKind, list[tuple[float, ...]]] = {}
        reports: list[dict[str, Any]] = []
        calibration: dict[str, Any] = {"peer": peer, "results": reports}
        session.parameters["calibration"] = calibration
        with session.phase("calibrate"):
            for kind in kinds:
                queries = [q for q in session.queries() if q.query.kind == kind]
                size = min(len(queries) - 1, max(1, round(self.validation_fraction * len(queries))))
                held = set(rng.sample(range(len(queries)), size))
                validation = [q for i, q in enumerate(queries) if i in held]
                tests[kind] = [q for i, q in enumerate(queries) if i not in held]
                embeddings = np.stack([q.vector for q in validation])
                shrinks[kind] = []
                for target in self.targets:
                    result = calibrate(
                        node,
                        embeddings,
                        max_depth=depth,
                        target_recall=target,
                        threshold=session.thresholds[kind],
                        tolerance=self.tolerance,
                    )
                    shrinks[kind].append(result.shrink)
                    reports.append(
                        {
                            "kind": kind,
                            "target": target,
                            "shrink": list(result.shrink),
                            "recall": list(result.recall),
                            "depth_target": result.depth_target,
                            "queries": result.queries,
                            "skipped": result.skipped,
                        }
                    )
                calibration[f"validation_{kind}"] = [q.query.label for q in validation]
        everything = [q for kind in tests for q in tests[kind]]
        session.search("queries-exact", everything, shrink=(1.0,) * depth, label_prefix="exact:")
        for i, target in enumerate(self.targets):
            for kind, test in tests.items():
                session.search(
                    f"queries-rho={target:g}-{kind}",
                    test,
                    shrink=shrinks[kind][i],
                    label_prefix=f"rho={target:g}:",
                )


def build(name: str, topology: Topology, seed: int) -> Scenario:
    """Scenario ``name`` with the experiment's parameters; its fault plan is
    seeded with ``seed`` (same seed, same faults)."""
    targets = peers_on(topology)
    protected = infrastructure(topology)
    crash_stop = FaultPlan(
        seed=seed,
        start_after_s=30.0,
        duration_s=300.0,
        rate_per_min=1.0,
        max_down=2,
        downtime_s=None,
        targets=targets,
        protected=protected,
    )
    factories: dict[str, Callable[[], Scenario]] = {
        "S0": Baseline,
        "S1": Deduplication,
        "S2": lambda: QueryFaults("S2", crash_stop, tail_s=30.0),
        "S3": lambda: IngestFaults(
            dataclasses.replace(crash_stop, start_after_s=10.0, duration_s=60.0, rate_per_min=4.0)
        ),
        "S4": lambda: QueryFaults(
            "S4",
            dataclasses.replace(crash_stop, rate_per_min=2.0, downtime_s=(10.0, 60.0)),
            tail_s=90.0,
        ),
        "S5": CorrelatedFailure,
        "S6": Calibration,
        "S7": lambda: QueryFaults("S7", crash_stop, tail_s=30.0),
    }
    if name not in factories:
        raise ValueError(f"unknown scenario {name!r}; known: {', '.join(factories)}")
    return factories[name]()


def run_scenario(
    scenario: Scenario,
    *,
    cluster: Cluster,
    directory: Path,
    run_id: str,
    seed: int,
    dataset: Dataset,
    workload: Workload,
    connectors: Connectors,
    clock: Clock | None = None,
) -> RunManifest:
    """Run ``scenario`` on a freshly started ``cluster`` and record it in
    ``directory``; return the manifest written to ``run.json``.

    Whatever happens after the first step - including a failing scenario or
    Ctrl-C - the fault injector and status poller stop, the manifest is
    written (with ``parameters["error"]`` naming the failure), logs and
    traces are collected, the cluster is stopped and the clients are closed;
    then the failure propagates.
    """
    clock = clock or SystemClock()
    writer = RunWriter(directory)
    topology = cluster.topology
    clients = Clients(connectors, topology)
    injector = FaultInjector(cluster, scenario.faults, writer, clock)
    poller = StatusPoller(
        cluster, writer, workload.status_interval_s, connectors.status, clock=clock
    )
    ctx = RunContext(cluster, clients, writer, clock, GroundTruth(), injector.down)
    parameters: dict[str, Any] = {
        "topology": str(topology.path),
        "bootstrap": [p.name for p in topology.peers if p.bootstrap],
        "relays": [p.name for p in topology.peers if p.relay_service],
        "genesis_file": str(topology.genesis),
        "documents": len(dataset.documents),
        "queries": len(dataset.queries),
        **dataclasses.asdict(workload),
        **scenario.parameters(),
    }
    started = clock.now()
    running = False
    session: Session | None = None
    try:
        with phase(writer, clock, "startup"):
            cluster.start()
        running = True
        poller.start()
        status = clients.node(cluster.info(_reference_peer(topology)).api).status()
        parameters.update(genesis_parameters(status))
        session = Session(
            ctx,
            dataset=dataset,
            workload=workload,
            seed=seed,
            genesis=status.parameters,
            injector=injector,
        )
        scenario.run(session)
    except BaseException as err:
        parameters["error"] = f"{type(err).__name__}: {err}"
        raise
    finally:
        try:
            injector.stop()
            poller.stop()
            if session is not None:
                parameters.update(session.parameters)
            manifest = RunManifest(
                run_id=run_id,
                scenario=scenario.name,
                description=DESCRIPTIONS[scenario.name],
                seed=seed,
                started=started,
                finished=clock.now(),
                peers=_peer_records(cluster, running),
                clock_offsets=(
                    {m.value: offset for m, offset in cluster.clock_offsets().items()}
                    if running
                    else {}
                ),
                parameters=parameters,
            )
            writer.write_manifest(manifest)
            cluster.collect(directory)
        finally:
            cluster.stop()
            clients.close()
    return manifest


def _peer_records(cluster: Cluster, running: bool) -> list[PeerRecord]:
    """Every peer of the topology with its peer ID; IDs are known only once
    the cluster has started (empty otherwise)."""
    return [
        PeerRecord(
            name=p.name,
            machine=p.machine.value,
            peer_id=cluster.info(p.name).peer_id if running else "",
        )
        for p in cluster.topology.peers
    ]


def genesis_parameters(status: NodeStatus) -> dict[str, Any]:
    """The network parameters a peer reports, as manifest parameters: model,
    dimension, D, alpha, beta0, k_r, the peer's default shrink factors and
    the number of depth-1 roots in its view."""
    p = status.parameters
    return {
        "model": p.model,
        "dimension": p.dimension,
        "D": p.max_depth,
        "alpha": list(p.alpha),
        "beta0": p.beta0,
        "k_r": p.replication,
        "shrink": list(p.shrink),
        "roots": status.root_vectors,
    }


def _reference_peer(topology: Topology) -> str:
    """The peer the genesis parameters are read from: the first bootstrap
    peer, which every topology has."""
    return next(p.name for p in topology.peers if p.bootstrap)

"""The run directory: everything an experiment records, as plain files.

A run writes ``runs/<run_id>/``:

    run.json        RunManifest
    phases.jsonl    PhaseRecord   scenario phases, for timeline annotation
    ops.jsonl       OpRecord      one per index / dedup / search / get call
    faults.jsonl    FaultRecord   one per crash or restart
    status.jsonl    StatusRecord  periodic GetStatus samples per peer
    logs/<peer>.log               filenestd stdout (slog text), all incarnations
    traces/<peer>.jsonl           filenestd -trace output (docs/TRACING.md)

Times are Unix seconds (float) on the orchestrator's clock. Peers are named
as in the topology (``L3``, ``S17``); ``run.json`` maps names to peer IDs and
machines, and gives each machine's clock offset for logs and traces. The
report (``fnharness.report``) reads only this directory.
"""

from __future__ import annotations

import dataclasses
import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

OpKind = Literal["index", "dedup", "search", "get"]
FaultAction = Literal["crash", "restart"]


@dataclass(frozen=True, slots=True)
class PeerRecord:
    name: str
    machine: str
    peer_id: str


@dataclass(frozen=True, slots=True)
class RunManifest:
    run_id: str
    scenario: str
    description: str
    seed: int
    started: float
    finished: float
    peers: list[PeerRecord]
    clock_offsets: dict[str, float]
    """Machine name -> seconds to add to its log/trace timestamps."""
    parameters: dict[str, Any]
    """Genesis parameters (D, alpha, beta0, k_r, model, roots) and the
    scenario's own parameters (fault plan, workload sizes)."""


@dataclass(frozen=True, slots=True)
class PhaseRecord:
    t: float
    phase: str
    """e.g. ``ingest``, ``queries``, ``faults``."""
    event: Literal["start", "end"]


@dataclass(frozen=True, slots=True)
class OpRecord:
    t: float
    """Start of the call."""
    op: OpKind
    peer: str
    """Peer whose API served the call (the origin or the querying client)."""
    ok: bool
    latency_ms: float
    error: str | None = None
    """gRPC status code name and message when ``ok`` is false."""
    cid: str | None = None
    status: str | None = None
    """Ingest outcome: ``indexed`` or ``duplicate``."""
    query: str | None = None
    """Harness label of the query (stable across runs of a scenario)."""
    complete: bool | None = None
    failed_branches: int | None = None
    results: int | None = None
    expected: int | None = None
    """Size of the brute-force answer over everything acknowledged so far."""
    recall: float | None = None
    """|answer & expected| / |expected|; 1.0 when expected is empty."""
    precision: float | None = None
    """|answer & expected| / |answer|; 1.0 when the answer is empty."""
    missing: list[str] = field(default_factory=list)
    """Expected CIDs not returned (at most 20)."""
    extra: list[str] = field(default_factory=list)
    """Returned CIDs not expected (at most 20)."""
    peers_down: int | None = None
    """Number of crashed peers when the call started."""
    topic_precision: float | None = None
    """Fraction of the top 10 results from the query's newsgroup, when the
    query has a topic label."""


@dataclass(frozen=True, slots=True)
class FaultRecord:
    t: float
    peer: str
    action: FaultAction
    downtime_s: float | None = None
    """Planned downtime before the restart (crash with restart only)."""


@dataclass(frozen=True, slots=True)
class StatusRecord:
    t: float
    peer: str
    alive: bool
    connected_peers: int | None = None
    root_vectors: int | None = None
    hosted_nodes: int | None = None
    hosted_entries: int | None = None


_Record = TypeVar("_Record", PhaseRecord, OpRecord, FaultRecord, StatusRecord)

_FILES: dict[type[Any], str] = {
    PhaseRecord: "phases.jsonl",
    OpRecord: "ops.jsonl",
    FaultRecord: "faults.jsonl",
    StatusRecord: "status.jsonl",
}


class RunWriter:
    """Appends records to a run directory; safe for concurrent writers."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, record: PhaseRecord | OpRecord | FaultRecord | StatusRecord) -> None:
        line = json.dumps(dataclasses.asdict(record), separators=(",", ":"))
        with self._lock, (self.directory / _FILES[type(record)]).open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def write_manifest(self, manifest: RunManifest) -> None:
        text = json.dumps(dataclasses.asdict(manifest), indent=2)
        (self.directory / "run.json").write_text(text + "\n", encoding="utf-8")


class RunReader:
    """Reads a run directory written by RunWriter."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def manifest(self) -> RunManifest:
        raw = json.loads((self.directory / "run.json").read_text(encoding="utf-8"))
        raw["peers"] = [PeerRecord(**p) for p in raw["peers"]]
        return RunManifest(**raw)

    def records(self, kind: type[_Record]) -> Iterator[_Record]:
        """Every record of ``kind`` in file order; nothing if the file is absent."""
        path = self.directory / _FILES[kind]
        if not path.exists():
            return
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield kind(**json.loads(line))

    def log_path(self, peer: str) -> Path:
        return self.directory / "logs" / f"{peer}.log"

    def trace_path(self, peer: str) -> Path:
        return self.directory / "traces" / f"{peer}.jsonl"

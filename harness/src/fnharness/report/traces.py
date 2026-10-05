"""Protocol traces (docs/TRACING.md) on the orchestrator's clock, by peer name.

Each peer's ``traces/<name>.jsonl`` holds slog JSON records, one per
protocol step. This module turns them into ``TraceEvent`` values whose
times are orchestrator Unix seconds (machine clock + the machine's offset
from ``run.json``) and whose peer-valued attributes carry peer names
(``L3``, ``S17``) instead of peer IDs.

``TraceIndex.collect`` reads every trace of a run in one pass and keeps only
what the report needs: query and insertion events by query ID and CID,
failovers, delivered messages per (kind, sender, receiver) and event counts.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fnharness.records import RunManifest, RunReader
from fnharness.report.logs import parse_time

PEER_ATTRS = ("from", "to", "client", "origin")
"""Attributes whose values are peer IDs."""

MESSAGE_KINDS = ("QUERY", "RESULT", "INDEX", "INDEXED", "SYNC", "ROOT", "ORIGIN")
"""Delivered message kinds counted between peers (see ``TraceIndex.add``)."""


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """One trace record."""

    t: float
    """Orchestrator Unix seconds."""
    peer: str
    """Name of the emitting peer."""
    msg: str
    """Event name, e.g. ``query.eval``."""
    attrs: dict[str, Any]
    """Every other attribute; peer IDs in ``PEER_ATTRS`` replaced by names."""


def parse_record(
    line: str, names: Mapping[str, str], offset: float, fallback_peer: str
) -> TraceEvent | None:
    """Decode one JSON line; None if it is not a well-formed record.

    ``names`` maps peer IDs to names (unknown IDs are kept as they are);
    ``fallback_peer`` names the emitter when the record has no ``peer``.
    """
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(record, dict):
        return None
    attrs: dict[str, Any] = record
    emitter = attrs.pop("peer", None)
    time, msg = attrs.pop("time", None), attrs.pop("msg", None)
    attrs.pop("level", None)
    if not isinstance(time, str) or not isinstance(msg, str):
        return None
    try:
        t = parse_time(time) + offset
    except ValueError:
        return None
    for key in PEER_ATTRS:
        value = attrs.get(key)
        if isinstance(value, str) and value:
            attrs[key] = names.get(value, value)
    peer = names.get(emitter, emitter) if isinstance(emitter, str) and emitter else fallback_peer
    return TraceEvent(t=t, peer=peer, msg=msg, attrs=attrs)


def read_trace(
    path: Path, names: Mapping[str, str], offset: float, peer: str
) -> Iterator[TraceEvent]:
    """Every well-formed record of one trace file, in file order. A missing
    file yields nothing."""
    if not path.exists():
        return
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                event = parse_record(line, names, offset, peer)
                if event is not None:
                    yield event


def message_edge(event: TraceEvent) -> tuple[str, str, str] | None:
    """The delivered message an event proves, as (kind, sender, receiver).

    Each message kind is counted from exactly one event so that nothing is
    counted twice: QUERY from an acknowledged ``query.forward``; RESULT,
    INDEX, SYNC and ROOT from the receiver's ``query.result``,
    ``index.apply``, ``sync.apply`` and ``root.merge``; ORIGIN from the
    leaf's ``dedup.origin``. INDEXED (leaf to origin) needs two events and
    is added by ``TraceIndex.indexed_edges``.
    """
    a = event.attrs
    match event.msg:
        case "query.forward" if a.get("ok") and a.get("to"):
            return ("QUERY", event.peer, str(a["to"]))
        case "query.result" if a.get("from"):
            return ("RESULT", str(a["from"]), event.peer)
        case "index.apply" if a.get("from"):
            return ("INDEX", str(a["from"]), event.peer)
        case "sync.apply" if a.get("from"):
            return ("SYNC", str(a["from"]), event.peer)
        case "root.merge" if a.get("from"):
            return ("ROOT", str(a["from"]), event.peer)
        case "dedup.origin" if a.get("origin"):
            return ("ORIGIN", str(a["origin"]), event.peer)
    return None


@dataclass
class TraceIndex:
    """What the report keeps from all traces of a run."""

    queries: dict[str, list[TraceEvent]] = field(default_factory=lambda: defaultdict(list))
    """``query.*`` events by query ID."""
    inserts: dict[str, list[TraceEvent]] = field(default_factory=lambda: defaultdict(list))
    """``index.*`` events by CID."""
    failovers: list[TraceEvent] = field(default_factory=list)
    edges: Counter[tuple[str, str, str]] = field(default_factory=Counter)
    """Delivered messages by (kind, sender name, receiver name)."""
    counts: Counter[str] = field(default_factory=Counter)
    """Records by event name."""

    def add(self, event: TraceEvent) -> None:
        """File one event."""
        self.counts[event.msg] += 1
        if event.msg.startswith("query.") and "query" in event.attrs:
            self.queries[str(event.attrs["query"])].append(event)
        elif event.msg.startswith("index.") and "cid" in event.attrs:
            self.inserts[str(event.attrs["cid"])].append(event)
        elif event.msg == "replica.failover":
            self.failovers.append(event)
        edge = message_edge(event)
        if edge is not None:
            self.edges[edge] += 1

    def finish(self) -> TraceIndex:
        """Sort every event list by time (files are read one peer at a
        time) and add the INDEXED edges; returns self."""
        for events in (*self.queries.values(), *self.inserts.values()):
            events.sort(key=lambda e: e.t)
        self.failovers.sort(key=lambda e: e.t)
        self.edges.update(self.indexed_edges())
        return self

    def indexed_edges(self) -> Counter[tuple[str, str, str]]:
        """INDEXED notices that arrived: the leaf peer of ``index.stored``
        to the origin, for every CID whose origin logged ``index.done``."""
        out: Counter[tuple[str, str, str]] = Counter()
        for events in self.inserts.values():
            if not any(e.msg == "index.done" for e in events):
                continue
            for e in events:
                if e.msg == "index.stored" and e.attrs.get("origin"):
                    out[("INDEXED", e.peer, str(e.attrs["origin"]))] += 1
                    break
        return out

    @classmethod
    def collect(cls, events: Iterable[TraceEvent]) -> TraceIndex:
        """Index ``events`` (any order)."""
        index = cls()
        for event in events:
            index.add(event)
        return index.finish()


def run_events(reader: RunReader, manifest: RunManifest) -> Iterator[TraceEvent]:
    """Every trace event of a run, peer by peer, on the orchestrator's clock."""
    names = {p.peer_id: p.name for p in manifest.peers}
    for p in manifest.peers:
        offset = manifest.clock_offsets.get(p.machine, 0.0)
        yield from read_trace(reader.trace_path(p.name), names, offset, p.name)

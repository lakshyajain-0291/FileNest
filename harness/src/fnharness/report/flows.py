"""Message flows reconstructed from traces: queries, insertions, failovers.

``fanout_tree`` links each ``query.forward`` to the evaluation it came from
by the forward's ``parent`` attribute. Traces written before that attribute
existed are linked by inference instead: a forward at depth d from peer P
goes to P's ``query.eval`` at depth d-1 for the same query, preferring the
latest evaluation that has not yet forwarded all the children it explored;
that is exact unless one peer evaluates two parents of the same query at the
same moment (the shape of the tree and every count stay right).

Trees and paths are plain dicts with short keys, as embedded in the page.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from fnharness.records import OpRecord
from fnharness.report.traces import MESSAGE_KINDS, TraceEvent

KEY_CHARS = 8
"""Hex characters of a tagging-vector key shown in the page."""


def short_key(key: object) -> str:
    """The first ``KEY_CHARS`` hex digits of a key (empty for no key)."""
    return str(key or "")[:KEY_CHARS]


def proto_label(proto: str) -> str:
    """Short protocol name: ``/filenest/query/1`` -> ``query``."""
    parts = [p for p in proto.split("/") if p]
    if len(parts) >= 2 and parts[0] == "filenest":
        return parts[1]
    return parts[0] if parts else proto


def failed_replica(event: TraceEvent) -> str:
    """The replica a ``replica.failover`` gave up on (its ``to``)."""
    return str(event.attrs.get("to") or "")


def failovers_for(
    failovers: Sequence[TraceEvent], proto: str, peer: str, key: str, start: float, end: float
) -> list[TraceEvent]:
    """Failovers by ``peer`` for ``key`` on protocol ``proto`` (short name)
    between ``start`` and ``end``."""
    return [
        f
        for f in failovers
        if start <= f.t <= end
        and f.peer == peer
        and f.attrs.get("key") == key
        and proto_label(str(f.attrs.get("proto", ""))) == proto
    ]


@dataclass(frozen=True, slots=True)
class QueryCost:
    """Protocol work of one query, from its trace events."""

    evals: int
    """Nodes evaluated (``query.eval``)."""
    sends: int
    """QUERY messages sent, retries included (sum of ``attempts``)."""
    unreachable: int
    """Children or roots no replica acknowledged."""
    results: int
    """RESULT messages the client received."""
    depths: dict[int, int]
    """Nodes evaluated per depth."""

    @property
    def messages(self) -> int:
        """QUERY sends plus RESULTs: the query's network messages."""
        return self.sends + self.results


def query_cost(events: Sequence[TraceEvent]) -> QueryCost:
    """Count one query's protocol work."""
    forwards = [e for e in events if e.msg == "query.forward"]
    return QueryCost(
        evals=sum(1 for e in events if e.msg == "query.eval"),
        sends=sum(int(e.attrs.get("attempts", 1)) for e in forwards),
        unreachable=sum(1 for e in forwards if not e.attrs.get("ok")),
        results=sum(1 for e in events if e.msg == "query.result"),
        depths=dict(Counter(int(e.attrs.get("depth", 0)) for e in events if e.msg == "query.eval")),
    )


def hierarchy_size(
    inserts: Mapping[str, Sequence[TraceEvent]], queries: Mapping[str, Sequence[TraceEvent]]
) -> dict[int, int]:
    """Tagging vectors per depth: distinct nodes that applied an INDEX, and
    at depth 1 at least the largest root view a query began with (genesis
    roots that never received an insertion count there). This is the size
    at the end of the run; queries made during ingestion saw fewer."""
    keys: dict[int, set[str]] = defaultdict(set)
    for events in inserts.values():
        for e in events:
            if e.msg == "index.apply" and e.attrs.get("node"):
                keys[int(e.attrs.get("depth", 0))].add(str(e.attrs["node"]))
    sizes = {d: len(k) for d, k in keys.items()}
    roots = max(
        (
            int(e.attrs.get("total", 0))
            for ev in queries.values()
            for e in ev
            if e.msg == "query.begin"
        ),
        default=0,
    )
    if roots or 1 in sizes:
        sizes[1] = max(sizes.get(1, 0), roots)
    return dict(sorted(sizes.items()))


def visit_table(costs: Sequence[QueryCost], sizes: Mapping[int, int]) -> list[dict[str, Any]]:
    """Nodes visited per query against the hierarchy, per depth and in all
    (``depth`` 0): tagging vectors, median and 90th-percentile nodes
    evaluated per query, and the median share of the depth's vectors."""
    if not costs:
        return []
    depths = sorted(set(sizes) | {d for c in costs for d in c.depths})
    rows = []
    for d in [*depths, 0]:
        size = sum(sizes.values()) if d == 0 else sizes.get(d, 0)
        visited = [c.evals if d == 0 else c.depths.get(d, 0) for c in costs]
        median = float(np.median(visited))
        rows.append(
            {
                "depth": d,
                "size": size,
                "median": median,
                "p90": float(np.percentile(visited, 90)),
                "share": median / size if size else None,
            }
        )
    return rows


def _first(events: Sequence[TraceEvent], msg: str) -> TraceEvent | None:
    return next((e for e in events if e.msg == msg), None)


def query_client(events: Sequence[TraceEvent]) -> str | None:
    """The client of a query: who began it, else who forwarded to roots."""
    begin = _first(events, "query.begin")
    if begin is not None:
        return begin.peer
    roots = [e for e in events if e.msg == "query.forward" and e.attrs.get("depth") == 1]
    return roots[0].peer if roots else None


def fanout_tree(
    events: Sequence[TraceEvent], failovers: Sequence[TraceEvent]
) -> dict[str, Any] | None:
    """The fan-out tree of one query (its events in time order).

    The root is the client (``d`` 0); each child is a node sent to, with
    ``k`` key, ``d`` depth, ``p`` peer that evaluated it, ``x``/``n``
    explored and total children (roots at the client), ``r`` matches at a
    leaf, ``t`` ms after the query began, ``a`` attempts when more than
    one, ``f`` replicas failed over from, ``h`` 0 when the peer held no
    state for the node, ``ok`` 0 when no replica acknowledged, ``c``
    children. Returns None for a query with no client in the trace.
    """
    client = query_client(events)
    if client is None:
        return None
    begin = _first(events, "query.begin")
    done = _first(events, "query.done")
    t0 = begin.t if begin else events[0].t
    t_end = done.t if done else events[-1].t

    def ms(t: float) -> float:
        return round((t - t0) * 1000, 1)

    root: dict[str, Any] = {"d": 0, "p": client, "t": 0.0, "c": []}
    if begin is not None:
        root["x"], root["n"] = begin.attrs.get("explored", 0), begin.attrs.get("total", 0)
    nodes: dict[tuple[str, int, str], dict[str, Any]] = {}
    slots: dict[tuple[str, int], list[list[Any]]] = defaultdict(list)
    for e in events:
        if e.msg != "query.eval":
            continue
        a = e.attrs
        node: dict[str, Any] = {"k": short_key(a.get("node")), "d": a.get("depth"), "p": e.peer}
        node.update(t=ms(e.t), x=a.get("explored", 0), n=a.get("total", 0), c=[])
        if a.get("matches"):
            node["r"] = a["matches"]
        if a.get("hosted") is False:
            node["h"] = 0
        nodes[(str(a.get("node")), int(a.get("depth", 0)), e.peer)] = node
        slots[(e.peer, int(a.get("depth", 0)))].append([e.t, int(a.get("explored", 0)), node])

    linked: set[int] = set()
    for f in (e for e in events if e.msg == "query.forward"):
        a, depth = f.attrs, int(f.attrs.get("depth", 0))
        if depth == 1 and f.peer == client:
            parent: dict[str, Any] | None = root
        elif a.get("parent"):
            parent = nodes.get((str(a["parent"]), depth - 1, f.peer))
        else:
            parent = _parent(slots[(f.peer, depth - 1)], f.t)
        if parent is None:
            continue
        to = str(a.get("to") or "")
        child = nodes.get((str(a.get("node")), depth, to)) if a.get("ok") and to else None
        if child is None:
            child = {"k": short_key(a.get("node")), "d": depth, "p": to, "t": ms(f.t), "c": []}
            if not a.get("ok"):
                child["ok"] = 0
        if int(a.get("attempts", 1)) > 1:
            child["a"] = int(a["attempts"])
        failed = failovers_for(failovers, "query", f.peer, str(a.get("node")), t0, f.t)
        if failed:
            child["f"] = [failed_replica(x) for x in failed]
        linked.add(id(child))
        parent["c"].append(child)
    root["unlinked"] = sum(1 for n in nodes.values() if id(n) not in linked)
    if done is not None:
        root["complete"] = bool(done.attrs.get("complete"))
        root["ms"] = done.attrs.get("ms")
    root["t_end"] = ms(t_end)
    return root


def _parent(slots: list[list[Any]], t: float) -> dict[str, Any] | None:
    """The evaluation a forward at time ``t`` came from: the latest one at or
    before ``t`` with explored children left to forward, else the latest at
    or before ``t``; each slot is [time, children left, node]."""
    before = [s for s in slots if s[0] <= t]
    if not before:
        return None
    open_slots = [s for s in before if s[1] > 0]
    slot = open_slots[-1] if open_slots else before[-1]
    slot[1] -= 1
    node: dict[str, Any] = slot[2]
    return node


def tree_stats(tree: Mapping[str, Any]) -> dict[str, int]:
    """Totals over a fan-out tree: nodes evaluated, leaves reached, matches,
    children pruned (total - explored), unreachable sends, failovers."""
    stats: Counter[str] = Counter()
    stack = list(tree["c"])
    stats["pruned"] += int(tree.get("n", 0)) - int(tree.get("x", 0))
    while stack:
        node = stack.pop()
        stack.extend(node["c"])
        stats["nodes"] += 1
        stats["matches"] += int(node.get("r", 0))
        stats["unreachable"] += 1 - int(node.get("ok", 1))
        stats["failovers"] += len(node.get("f", []))
        if "x" in node and node.get("h", 1) and int(node.get("n", 0)) == 0:
            stats["leaves"] += 1
        stats["pruned"] += int(node.get("n", 0)) - int(node.get("x", 0))
    return {
        k: stats[k] for k in ("nodes", "leaves", "matches", "pruned", "unreachable", "failovers")
    }


def insertion_path(events: Sequence[TraceEvent], failovers: Sequence[TraceEvent]) -> dict[str, Any]:
    """The path of one insertion (its ``index.*`` events in time order) with
    the failovers it caused, as steps ``{"t": ms after the first event,
    "e": begin|apply|forward|stored|done|fail|failover, "p": peer, ...}``.
    """
    t0 = events[0].t
    keys = {str(e.attrs[k]) for e in events for k in ("node", "root", "leaf") if e.attrs.get(k)}
    steps: list[tuple[float, dict[str, Any]]] = []
    for e in events:
        a = e.attrs
        step: dict[str, Any] = {"e": e.msg.removeprefix("index."), "p": e.peer}
        if "depth" in a:
            step["d"] = a["depth"]
        if a.get("node") or a.get("root"):
            step["k"] = short_key(a.get("node") or a.get("root"))
        for attr in ("from", "to", "origin", "err"):
            if a.get(attr):
                step[attr] = a[attr]
        for flag in ("create", "adopted"):
            if a.get(flag):
                step[flag] = 1
        if int(a.get("attempts", 1)) > 1:
            step["a"] = int(a["attempts"])
        if "ms" in a:
            step["ms"] = a["ms"]
        steps.append((e.t, step))
    t_end = events[-1].t
    for f in failovers:
        key = str(f.attrs.get("key"))
        if t0 <= f.t <= t_end and key in keys and proto_label(str(f.attrs.get("proto"))) == "index":
            step = {"e": "failover", "p": f.peer, "k": short_key(key), "to": failed_replica(f)}
            step.update(attempt=f.attrs.get("attempt"), err=f.attrs.get("err", ""))
            steps.append((f.t, step))
    steps.sort(key=lambda s: s[0])
    out = []
    for t, step in steps:
        step["t"] = round((t - t0) * 1000, 1)
        out.append(step)
    return {
        "steps": out,
        "hops": sum(1 for e in events if e.msg == "index.apply"),
        "failovers": sum(1 for _, s in steps if s["e"] == "failover"),
        "ok": any(e.msg == "index.done" for e in events),
    }


def match_searches(
    searches: Sequence[OpRecord],
    queries: Mapping[str, Sequence[TraceEvent]],
    slack: float = 1.0,
) -> dict[str, int]:
    """Link traced queries to search operations: query ID -> index in
    ``searches``. A query matches a search served by its client whose call
    window (start - ``slack`` to start + latency + ``slack``, in seconds)
    contains its ``query.begin``; searches are matched in time order, each
    to the earliest unmatched query."""
    begins: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for qid, events in queries.items():
        begin = _first(events, "query.begin")
        if begin is not None:
            begins[begin.peer].append((begin.t, qid))
    for lst in begins.values():
        lst.sort()
    used: set[str] = set()
    out: dict[str, int] = {}
    for i in sorted(range(len(searches)), key=lambda i: searches[i].t):
        op = searches[i]
        lo, hi = op.t - slack, op.t + op.latency_ms / 1000 + slack
        for t, qid in begins.get(op.peer, ()):
            if lo <= t <= hi and qid not in used:
                used.add(qid)
                out[qid] = i
                break
    return out


def machine_matrix(
    edges: Mapping[tuple[str, str, str], int], machine_of: Mapping[str, str]
) -> dict[str, Any]:
    """Delivered messages by kind and direction between machines.

    Returns ``{"kinds": [...], "cols": [...], "cells": [[count, ...], ...]}``
    with one column per ordered machine pair (``laptop→server``) and a last
    column ``same peer`` for messages a peer delivered to itself (it is in
    its own replica sets). Messages from or to peers outside the manifest
    are left out.
    """
    machines = sorted(set(machine_of.values()))
    cols = [f"{a}→{b}" for a in machines for b in machines] + ["same peer"]
    kinds = sorted({k for k, _, _ in edges}, key=_kind_order)
    cells = [[0] * len(cols) for _ in kinds]
    for (kind, src, dst), n in edges.items():
        col = f"{machine_of.get(src)}→{machine_of.get(dst)}" if src != dst else "same peer"
        if col in cols:
            cells[kinds.index(kind)][cols.index(col)] += n
    return {"kinds": kinds, "cols": cols, "cells": cells}


def _kind_order(kind: str) -> tuple[int, str]:
    return (MESSAGE_KINDS.index(kind) if kind in MESSAGE_KINDS else len(MESSAGE_KINDS), kind)


def sample(ordered: Sequence[str], priority: set[str], limit: int) -> list[str]:
    """At most ``limit`` items of ``ordered`` (kept in order): priority items
    first, up to two thirds of ``limit``, then evenly spaced others."""
    first = [x for x in ordered if x in priority][: max(1, limit * 2 // 3)]
    taken = set(first)
    rest = [x for x in ordered if x not in taken]
    room = min(limit - len(first), len(rest))
    if room > 0:
        step = len(rest) / room
        first += [rest[int(i * step)] for i in range(room)]
    chosen = set(first)
    return [x for x in ordered if x in chosen]

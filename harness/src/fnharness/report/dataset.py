"""One run directory -> everything the page shows about it.

``load_run`` reads the directory once (records, logs, traces), computes the
summaries and findings the page prints, and the compact JSON its charts
draw. Times in the JSON are seconds since the run's start, latencies ms.
Per-query fan-out trees and per-insertion paths are sampled (queries and
insertions that went wrong first) to keep the page small.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fnharness.records import (
    FaultRecord,
    OpRecord,
    PhaseRecord,
    RunManifest,
    RunReader,
    StatusRecord,
)
from fnharness.report.analysis import (
    OUTCOMES,
    DownInterval,
    LogType,
    RecallBucket,
    RunSummary,
    bucket_counts,
    cdf_points,
    connected_series,
    down_intervals,
    down_steps,
    int_histogram,
    label_group,
    latest_load,
    log_times,
    log_types,
    nice_bucket,
    peers_down,
    percentile,
    recall_by_down,
    search_outcome,
    summarize,
)
from fnharness.report.findings import Finding, findings
from fnharness.report.flows import (
    QueryCost,
    fanout_tree,
    hierarchy_size,
    insertion_path,
    machine_matrix,
    match_searches,
    proto_label,
    query_client,
    query_cost,
    sample,
    tree_stats,
    visit_table,
)
from fnharness.report.logs import PeerLog, read_log
from fnharness.report.traces import TraceIndex, run_events

OP_KINDS = ("index", "search", "dedup", "get")
"""Operation kinds in their fixed color order."""

_TOKEN_CHARS = re.compile(r"[^A-Za-z0-9._~-]+")


@dataclass(frozen=True, slots=True)
class Limits:
    """How much per-query and per-insertion detail a run embeds."""

    trees: int = 24
    """Fan-out trees (queries) per run."""
    tree_nodes: int = 12_000
    """Total tree nodes per run; later trees are dropped beyond it."""
    paths: int = 24
    """Insertion paths per run."""


@dataclass(frozen=True, slots=True)
class RunReport:
    """A run, analysed."""

    directory: Path
    manifest: RunManifest
    token: str
    """Bare ``#token`` of the run's tab (unique within the page)."""
    duration: float
    summary: RunSummary
    findings: list[Finding]
    recall: list[RecallBucket]
    latency: dict[str, dict[str, float]]
    """Op kind -> n, p50, p95, p99, max (ms) over successful calls."""
    log_types: list[LogType]
    starts: dict[str, int]
    failovers: dict[str, int]
    """Trace failovers per protocol, most frequent first."""
    matrix: dict[str, Any]
    traced: bool
    """Whether any trace record was found."""
    query_cost: dict[str, float]
    """Medians (and max) of per-query protocol work, when traced."""
    visits: list[dict[str, Any]]
    """``flows.visit_table``: nodes visited per query against the hierarchy."""
    groups: list[dict[str, Any]]
    """``search_groups``: searches by label prefix (e.g. ``exact`` vs
    ``rho=0.9`` in S6), with their quality and cost."""
    chart: dict[str, Any]
    """The run's JSON for the page's charts."""


def token_for(run_id: str, taken: set[str]) -> str:
    """A fragment token for ``run_id``: letters, digits, ``.``, ``_``, ``~``,
    ``-`` only, not in ``taken`` (which it is added to)."""
    base = _TOKEN_CHARS.sub("-", run_id).strip("-").lower() or "run"
    token, i = base, 2
    while token in taken or token in ("overview", "compare"):
        token, i = f"{base}-{i}", i + 1
    taken.add(token)
    return token


def phase_spans(phases: Sequence[PhaseRecord], start: float, end: float) -> list[list[Any]]:
    """[name, start, end] per phase (s since start); a phase that never
    ended lasts to the run's end."""
    open_at: dict[str, float] = {}
    out: list[list[Any]] = []
    for p in sorted(phases, key=lambda p: p.t):
        if p.event == "start":
            open_at[p.phase] = p.t
        elif p.phase in open_at:
            out.append([p.phase, _s(open_at.pop(p.phase) - start), _s(p.t - start)])
    out.extend([name, _s(t - start), _s(end - start)] for name, t in open_at.items())
    return sorted(out, key=lambda x: x[1])


def latency_table(ops: Sequence[OpRecord]) -> dict[str, dict[str, float]]:
    """Latency percentiles of successful calls per op kind."""
    out: dict[str, dict[str, float]] = {}
    for kind in OP_KINDS:
        values = [op.latency_ms for op in ops if op.op == kind and op.ok]
        if values:
            out[kind] = {"n": len(values), "max": max(values)}
            out[kind].update({f"p{q}": percentile(values, q) or 0.0 for q in (50, 95, 99)})
    return out


def fold_series(series: dict[str, list[int]], keep: Sequence[str]) -> dict[str, list[int]]:
    """Keep the series named in ``keep`` and sum all others into ``Other``."""
    out = {k: v for k, v in series.items() if k in keep}
    rest = [v for k, v in series.items() if k not in keep]
    if rest:
        out["Other"] = [sum(col) for col in zip(*rest, strict=True)]
    return out


def load_run(directory: Path, token: str, limits: Limits | None = None) -> RunReport:
    """Read and analyse one run directory."""
    limits = limits or Limits()
    reader = RunReader(directory)
    manifest = reader.manifest()
    ops = list(reader.records(OpRecord))
    faults = list(reader.records(FaultRecord))
    status = list(reader.records(StatusRecord))
    phases = list(reader.records(PhaseRecord))
    start = manifest.started
    end = max(
        [manifest.finished, *(op.t + op.latency_ms / 1000 for op in ops), *(f.t for f in faults)]
    )
    machine_of = {p.name: p.machine for p in manifest.peers}
    names = {p.peer_id: p.name for p in manifest.peers}
    intervals = down_intervals(faults)
    summary = summarize(ops, faults, intervals)
    searches = sorted((op for op in ops if op.op == "search"), key=lambda op: op.t)

    logs: dict[str, PeerLog] = {
        p.name: read_log(reader.log_path(p.name), manifest.clock_offsets.get(p.machine, 0.0))
        for p in manifest.peers
    }
    types = log_types(logs, names)
    starts = {name: log.starts for name, log in logs.items() if log.lines}
    trace = TraceIndex.collect(run_events(reader, manifest))
    traced = sum(trace.counts.values()) > 0
    failovers = dict(
        Counter(proto_label(str(f.attrs.get("proto", ""))) for f in trace.failovers).most_common()
    )
    matrix = machine_matrix(trace.edges, machine_of)
    load = latest_load(status)
    bucket = nice_bucket(end - start)
    qid_to_search = match_searches(searches, trace.queries)
    costs = {qid: query_cost(events) for qid, events in trace.queries.items()}
    sizes = hierarchy_size(trace.inserts, trace.queries)
    visits = visit_table(list(costs.values()), sizes)
    search_costs = {i: costs[qid] for qid, i in qid_to_search.items()}
    visited = [search_costs[i].evals if i in search_costs else None for i in range(len(searches))]
    groups = list(dict.fromkeys(label_group(op.query) for op in searches))

    chart: dict[str, Any] = {
        "token": token,
        "duration": _s(end - start),
        "peers": [[p.name, p.machine] for p in manifest.peers],
        "phases": phase_spans(phases, start, end),
        "down": [
            [d.peer, _s(d.start - start), None if d.end is None else _s(d.end - start)]
            for d in intervals
        ],
        "downSteps": [[_s(t), n] for t, n in down_steps(intervals, start, end)],
        "faults": [[_s(f.t - start), f.peer, f.action] for f in sorted(faults, key=lambda f: f.t)],
        "searches": _search_columns(searches, intervals, start, visited, groups),
        "queryGroups": groups,
        "ops": _op_columns(ops, start),
        "cdf": {
            kind: [[round(v, 1), round(p, 4)] for v, p in cdf_points(values)]
            for kind in OP_KINDS
            if (values := [op.latency_ms for op in ops if op.op == kind and op.ok])
        },
        "recallByDown": [
            [b.down, b.searches, _r(b.mean_recall), _r(b.complete), _r(b.exact)]
            for b in recall_by_down(searches, intervals)
        ],
        "load": [
            [p.name, v.hosted_nodes, v.hosted_entries, v.root_vectors, v.connected_peers]
            for p in manifest.peers
            if (v := load.get(p.name)) is not None
        ],
        "connected": {
            m: [[_s(t), lo, round(med, 1), hi] for t, lo, med, hi in series]
            for m, series in connected_series(status, machine_of, start).items()
        },
        "bucket": bucket,
        "logs": bucket_counts(log_times(logs), start, end, bucket),
        "failovers": bucket_counts(
            _group_times(trace.failovers, lambda f: proto_label(str(f.attrs.get("proto", "")))),
            start,
            end,
            bucket,
        ),
        "visited": [list(row) for row in int_histogram([c.evals for c in costs.values()])],
        "hierarchy": visits[-1]["size"] if visits else 0,
        "hops": [],
        "trees": [],
        "paths": [],
    }
    _add_trees(chart, trace, searches, qid_to_search, costs, start, limits)
    _add_paths(chart, trace, start, limits)
    query_summary: dict[str, float] = {}
    if costs:
        cost_list = list(costs.values())
        query_summary = {
            "queries": len(cost_list),
            "evals": float(np.median([c.evals for c in cost_list])),
            "sends": float(np.median([c.sends for c in cost_list])),
            "results": float(np.median([c.results for c in cost_list])),
            "messages": float(np.median([c.messages for c in cost_list])),
            "max": float(max(c.messages for c in cost_list)),
        }
        if visits and visits[-1]["share"] is not None:
            query_summary["share"] = visits[-1]["share"]
    return RunReport(
        directory=directory,
        manifest=manifest,
        token=token,
        duration=end - start,
        summary=summary,
        findings=findings(
            summary=summary,
            searches=searches,
            intervals=intervals,
            log_types=types,
            starts=starts,
            failovers=failovers,
            traced=traced,
            load=load,
            matrix=matrix,
        ),
        recall=recall_by_down(searches, intervals),
        latency=latency_table(ops),
        log_types=types,
        starts=starts,
        failovers=failovers,
        matrix=matrix,
        traced=traced,
        query_cost=query_summary,
        visits=visits,
        groups=search_groups(searches, search_costs, sum(sizes.values())),
        chart=chart,
    )


def _s(t: float) -> float:
    return round(t, 2)


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def _group_times(events: Sequence[Any], key: Any) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for e in events:
        out[key(e)].append(e.t)
    return dict(out)


def _search_columns(
    searches: Sequence[OpRecord],
    intervals: Sequence[DownInterval],
    start: float,
    visited: Sequence[int | None],
    groups: Sequence[str],
) -> dict[str, list[Any]]:
    """Searches as columns: start, latency, outcome (index into OUTCOMES),
    recall, client, peers down, query label, label group (index into
    ``groups``) and nodes visited (None when no trace matched)."""
    return {
        "g": [groups.index(label_group(op.query)) for op in searches],
        "v": list(visited),
        "t": [_s(op.t - start) for op in searches],
        "ms": [round(op.latency_ms, 1) for op in searches],
        "o": [OUTCOMES.index(search_outcome(op)) for op in searches],
        "recall": [_r(op.recall) for op in searches],
        "peer": [op.peer for op in searches],
        "down": [peers_down(op, intervals) for op in searches],
        "q": [op.query or "" for op in searches],
    }


def _op_columns(ops: Sequence[OpRecord], start: float) -> dict[str, dict[str, list[Any]]]:
    """Non-search calls as columns per kind: start, latency, ok (0/1)."""
    out: dict[str, dict[str, list[Any]]] = {}
    for kind in OP_KINDS:
        if kind == "search":
            continue
        rows = sorted((op for op in ops if op.op == kind), key=lambda op: op.t)
        if rows:
            out[kind] = {
                "t": [_s(op.t - start) for op in rows],
                "ms": [round(op.latency_ms, 1) for op in rows],
                "ok": [int(op.ok) for op in rows],
            }
    return out


def search_groups(
    searches: Sequence[OpRecord], costs: dict[int, QueryCost], hierarchy: int
) -> list[dict[str, Any]]:
    """Searches grouped by label prefix (``label_group``), in first-seen
    order: count, exact and complete fractions, mean recall, median latency,
    and over the searches matched to a trace the median nodes visited, their
    share of the ``hierarchy`` (tagging vectors) and median messages."""
    by_group: dict[str, list[int]] = {}
    for i, op in enumerate(searches):
        by_group.setdefault(label_group(op.query), []).append(i)
    rows = []
    for name, idx in by_group.items():
        ops = [searches[i] for i in idx]
        recalls = [op.recall for op in ops if op.ok and op.recall is not None]
        traced = [costs[i] for i in idx if i in costs]
        visited = float(np.median([c.evals for c in traced])) if traced else None
        rows.append(
            {
                "group": name,
                "searches": len(ops),
                "exact": sum(1 for op in ops if search_outcome(op) == "exact") / len(ops),
                "complete": sum(1 for op in ops if op.ok and op.complete) / len(ops),
                "recall": sum(recalls) / len(recalls) if recalls else None,
                "p50": percentile([op.latency_ms for op in ops if op.ok], 50),
                "visited": visited,
                "share": visited / hierarchy if visited is not None and hierarchy else None,
                "messages": float(np.median([c.messages for c in traced])) if traced else None,
            }
        )
    return rows


def _add_trees(
    chart: dict[str, Any],
    trace: TraceIndex,
    searches: Sequence[OpRecord],
    qid_to_search: dict[str, int],
    costs: dict[str, Any],
    start: float,
    limits: Limits,
) -> None:
    """Sampled fan-out trees: queries that were not exact, lost a branch or
    retried a send come first."""
    ordered = sorted(trace.queries, key=lambda q: trace.queries[q][0].t)

    def troubled(qid: str) -> bool:
        i = qid_to_search.get(qid)
        retried = any(
            int(e.attrs.get("attempts", 1)) > 1
            for e in trace.queries[qid]
            if e.msg == "query.forward"
        )
        not_exact = i is not None and search_outcome(searches[i]) != "exact"
        return not_exact or retried or costs[qid].unreachable > 0

    budget = limits.tree_nodes
    for qid in sample(ordered, {q for q in ordered if troubled(q)}, limits.trees):
        tree = fanout_tree(trace.queries[qid], trace.failovers)
        if tree is None:
            continue
        stats = tree_stats(tree)
        if stats["nodes"] > budget:
            continue
        budget -= stats["nodes"]
        i = qid_to_search.get(qid)
        op = searches[i] if i is not None else None
        chart["trees"].append(
            {
                "id": qid[:8],
                "t": _s(trace.queries[qid][0].t - start),
                "client": query_client(trace.queries[qid]),
                "label": op.query if op and op.query else "",
                "o": search_outcome(op) if op else "",
                "recall": _r(op.recall) if op else None,
                "stats": stats,
                "tree": tree,
            }
        )


def _add_paths(chart: dict[str, Any], trace: TraceIndex, start: float, limits: Limits) -> None:
    """INDEX hops per insertion (histogram rows [hops, without failover,
    with failover]) and sampled insertion paths, failed or failed-over
    insertions first."""
    index_failovers = [
        f for f in trace.failovers if proto_label(str(f.attrs.get("proto", ""))) == "index"
    ]
    paths = {cid: insertion_path(ev, index_failovers) for cid, ev in trace.inserts.items()}
    hist: Counter[tuple[int, bool]] = Counter(
        (p["hops"], p["failovers"] > 0) for p in paths.values()
    )
    chart["hops"] = [[h, hist[(h, False)], hist[(h, True)]] for h in sorted({h for h, _ in hist})]
    ordered = sorted(paths, key=lambda c: trace.inserts[c][0].t)
    trouble = {c for c, p in paths.items() if not p["ok"] or p["failovers"]}
    for cid in sample(ordered, trouble, limits.paths):
        events = trace.inserts[cid]
        begin = next((e for e in events if e.msg == "index.begin"), events[0])
        done = next((e for e in events if e.msg == "index.done"), None)
        chart["paths"].append(
            {
                "cid": cid,
                "origin": begin.peer,
                "t": _s(events[0].t - start),
                "ms": done.attrs.get("ms") if done else None,
                **paths[cid],
            }
        )


def run_labels(reports: Sequence[RunReport]) -> dict[str, str]:
    """Short names by token: ``S2 · seed 7``. When the runs come from several
    campaign directories (``runs/v1``, ``runs/v2``: before and after a fix)
    the directory leads the name, and a replication factor that differs
    between runs of one scenario is added (S7 compares k_r); the run ID is
    added only when two runs would still share a name."""
    campaigns = {r.directory.parent.name for r in reports}
    k_r: dict[str, set[Any]] = {}
    for r in reports:
        k_r.setdefault(r.manifest.scenario, set()).add(r.manifest.parameters.get("k_r"))

    def name(r: RunReport) -> str:
        parts = [r.directory.parent.name] if len(campaigns) > 1 else []
        parts += [r.manifest.scenario]
        if len(k_r[r.manifest.scenario]) > 1:
            parts.append(f"k_r={r.manifest.parameters.get('k_r')}")
        return " · ".join([*parts, f"seed {r.manifest.seed}"])

    names = {r.token: name(r) for r in reports}
    clashes = Counter(names.values())
    return {
        r.token: names[r.token] + (f" · {r.manifest.run_id}" if clashes[names[r.token]] > 1 else "")
        for r in reports
    }


def flatten(params: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested parameters as ``{"a.b": value}``."""
    out: dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def comparison_groups(reports: Sequence[RunReport]) -> list[dict[str, Any]]:
    """Runs of the same scenario, for side-by-side comparison: one group per
    scenario with at least two runs, in first-seen order, with the
    parameters whose values differ between its runs (``diff``: key ->
    value per run, in run order; the seed is always included)."""
    by_scenario: dict[str, list[RunReport]] = {}
    for r in reports:
        by_scenario.setdefault(r.manifest.scenario, []).append(r)
    groups = []
    for scenario, runs in by_scenario.items():
        if len(runs) < 2:
            continue
        flat = [{"seed": r.manifest.seed, **flatten(r.manifest.parameters)} for r in runs]
        keys = sorted({k for f in flat for k in f}, key=lambda k: (k != "seed", k))
        diff = {
            k: [f.get(k) for f in flat]
            for k in keys
            if k == "seed" or len({repr(f.get(k)) for f in flat}) > 1
        }
        groups.append({"scenario": scenario, "runs": [r.token for r in runs], "diff": diff})
    return groups


def page_data(reports: Sequence[RunReport], keep: int = 5) -> dict[str, Any]:
    """The JSON the page embeds: every run's chart data, names, comparison
    groups, and the category orders that fix series colors across runs.
    Log message types and failover protocols beyond the ``keep`` most
    frequent over all runs are summed into ``Other``."""
    log_totals: Counter[str] = Counter()
    proto_totals: Counter[str] = Counter()
    for r in reports:
        log_totals.update({lt.key: lt.count for lt in r.log_types})
        proto_totals.update(r.failovers)
    logs = [k for k, _ in sorted(log_totals.items(), key=lambda kv: (-kv[1], kv[0]))][:keep]
    protos = [k for k, _ in sorted(proto_totals.items(), key=lambda kv: (-kv[1], kv[0]))][:keep]
    runs = []
    for r in reports:
        chart = dict(r.chart)
        chart["logs"] = fold_series(chart["logs"], logs)
        chart["failovers"] = fold_series(chart["failovers"], protos)
        runs.append(chart)
    return {
        "runs": runs,
        "labels": run_labels(reports),
        "groups": [
            {"scenario": g["scenario"], "runs": g["runs"]} for g in comparison_groups(reports)
        ],
        "cats": {"ops": list(OP_KINDS), "logs": logs, "protos": protos},
    }

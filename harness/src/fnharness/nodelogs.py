"""The logs of several FileNest app nodes, merged: what worked and what did not.

``fnlogs`` reads what ``filenest start`` keeps in each node's home directory
-- ``logs/trace.jsonl``, the event log of docs/TRACING.md, and
``logs/filenest.log``, both with their rotated ``.1`` files -- for any number
of nodes: several homes on one machine, or copies fetched from other
machines. It follows every operation across the nodes it touched (an added
file by its CID, a search by its query ID, both found through the operation
ID ``op`` at the node that ran them) and writes one Markdown report, findings
first.

Each source is ``[NAME=]PATH``: a home directory, its ``logs`` directory, or
any directory holding the files. Nodes are named by NAME (default: the
directory's name); peers whose logs were not given keep a short form of
their peer ID. Times are each machine's own clock: correlation uses IDs,
never times, so clock skew between machines only shifts the timeline.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fnharness.report.logs import LogLine, parse_line, parse_time

Level = Literal["ok", "info", "warn", "critical"]
INPUT_STAGES = ("read", "extract")
"""Stages of app.add at which the node refused the file itself (too large,
unsupported type): the person's input, not the system, failed."""
MARK: dict[Level, str] = {"ok": "OK", "info": "info", "warn": "WARN", "critical": "FAIL"}


@dataclass(frozen=True, slots=True)
class Event:
    """One record of a node's event log."""

    t: float
    node: str
    """Name of the node whose log holds the record."""
    msg: str
    attrs: dict[str, Any]
    """Every attribute but time, level and msg."""

    def s(self, key: str) -> str:
        v = self.attrs.get(key)
        return v if isinstance(v, str) else ""

    def n(self, key: str) -> float:
        v = self.attrs.get(key)
        return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else 0.0

    def b(self, key: str) -> bool:
        return self.attrs.get(key) is True


@dataclass(slots=True)
class NodeLog:
    """Everything one node logged."""

    name: str
    peer: str
    """Its peer ID ("" if its log never says)."""
    events: list[Event]
    lines: list[LogLine]
    """Records of filenest.log, the log for people."""


def logs_dir(path: Path) -> Path:
    """The directory holding a node's log files: ``path/logs`` for a home."""
    return path / "logs" if (path / "logs").is_dir() else path


def _rotated(directory: Path, name: str) -> Iterator[Path]:
    """The rotated file, then the current one: oldest records first."""
    for p in (directory / (name + ".1"), directory / name):
        if p.is_file():
            yield p


def read_events(directory: Path, node: str) -> list[Event]:
    """Read a node's event log; malformed lines (a write cut off by a crash)
    are skipped."""
    out: list[Event] = []
    for path in _rotated(directory, "trace.jsonl"):
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    t = parse_time(rec.pop("time"))
                except (json.JSONDecodeError, KeyError, ValueError, AttributeError, TypeError):
                    continue
                rec.pop("level", None)
                msg = rec.pop("msg", "")
                if isinstance(msg, str):
                    out.append(Event(t=t, node=node, msg=msg, attrs=rec))
    out.sort(key=lambda e: e.t)
    return out


def read_node(name: str, path: Path) -> NodeLog:
    """Read the logs of the node whose files are under path."""
    directory = logs_dir(path)
    events = read_events(directory, name)
    lines: list[LogLine] = []
    for p in _rotated(directory, "filenest.log"):
        with p.open(encoding="utf-8", errors="replace") as f:
            lines.extend(rec for rec in map(parse_line, f) if rec.level)
    peer = next((e.s("peer") for e in events if e.msg == "node.start" and e.s("peer")), "")
    if not peer:
        peer = next((e.s("peer") for e in events if e.s("peer")), "")
    return NodeLog(name=name, peer=peer, events=events, lines=lines)


def parse_source(source: str) -> tuple[str, Path]:
    """Split ``NAME=PATH`` (the name defaults to the directory's name)."""
    name, sep, path = source.partition("=")
    if not sep or not name or Path(source).exists():
        p = Path(source)
        return (p.name if p.name != "logs" else p.parent.name), p
    return name, Path(path)


# -- following operations across nodes ----------------------------------------


@dataclass(slots=True)
class AddOp:
    """One added file (app.add) and what the network did with it."""

    ev: Event
    leaf_nodes: list[str] = field(default_factory=list)
    """Peers that stored its entry at depth D (index.stored), by name."""
    applied: int = 0
    """index.apply records for its CID, all peers."""
    failures: list[Event] = field(default_factory=list)
    """index.fail records for its CID."""
    dedup: str = ""
    """Result of the origin's dedup.check."""


@dataclass(slots=True)
class SearchOp:
    """One search (app.search) and the query it sent through the network."""

    ev: Event
    query: str = ""
    evaluated_on: set[str] = field(default_factory=set)
    """Peers that evaluated a node of the query (query.eval), by name."""
    evaluations: int = 0
    results: int = 0
    """RESULT messages the client received."""
    failed_branches: int = 0


@dataclass(slots=True)
class Analysis:
    nodes: list[NodeLog]
    names: dict[str, str]
    """Peer ID -> node name."""
    adds: list[AddOp]
    searches: list[SearchOp]
    fetches: list[Event]
    """app.preview and app.open."""
    requests: list[Event]
    protocol: Counter[str]
    """Counts of protocol events across all nodes."""
    dedup: Counter[str]
    """dedup.check results across all nodes."""

    def name(self, peer: str) -> str:
        return peer_label(self.names, peer)


def peer_label(names: dict[str, str], peer: str) -> str:
    """A peer's node name, or a short form of its ID if its logs were not
    given."""
    return names.get(peer) or (f"…{peer[-6:]}" if peer else "?")


def analyse(nodes: Sequence[NodeLog]) -> Analysis:
    names = {n.peer: n.name for n in nodes if n.peer}
    events = sorted((e for n in nodes for e in n.events), key=lambda e: e.t)
    by_cid: dict[str, list[Event]] = defaultdict(list)
    by_query: dict[str, list[Event]] = defaultdict(list)
    by_op: dict[tuple[str, str], list[Event]] = defaultdict(list)
    for e in events:
        if cid := e.s("cid"):
            by_cid[cid].append(e)
        if q := e.s("query"):
            by_query[q].append(e)
        if op := e.s("op"):
            by_op[(e.node, op)].append(e)

    adds: list[AddOp] = []
    searches: list[SearchOp] = []
    for e in events:
        if e.msg == "app.add":
            a = AddOp(ev=e)
            # Only an add that sent an INDEX owns its CID's index records: a
            # duplicate, or an add that failed before indexing, shares the
            # CID with the add that did.
            sent = e.s("status") == "indexed" or e.s("stage") == "index"
            for r in by_cid.get(e.s("cid"), []) if sent else []:
                if r.msg == "index.stored":
                    a.leaf_nodes.append(peer_label(names, r.s("peer")))
                elif r.msg == "index.apply":
                    a.applied += 1
                elif r.msg == "index.fail":
                    a.failures.append(r)
            for r in by_op.get((e.node, e.s("op")), []):
                if r.msg == "dedup.check":
                    a.dedup = r.s("result")
            adds.append(a)
        elif e.msg == "app.search":
            s = SearchOp(ev=e)
            begin = next(
                (r for r in by_op.get((e.node, e.s("op")), []) if r.msg == "query.begin"), None
            )
            if begin is not None:
                s.query = begin.s("query")
                for r in by_query.get(s.query, []):
                    if r.msg == "query.eval":
                        s.evaluations += 1
                        s.evaluated_on.add(peer_label(names, r.s("peer")))
                    elif r.msg == "query.result" and r.node == e.node:
                        s.results += 1
                    elif r.msg == "query.done" and r.node == e.node:
                        s.failed_branches = int(r.n("failed"))
            searches.append(s)

    protocol = Counter(
        e.msg for e in events if "." in e.msg and not e.msg.startswith(("app.", "http.", "node."))
    )
    dedup = Counter(e.s("result") for e in events if e.msg == "dedup.check")
    return Analysis(
        nodes=list(nodes),
        names=names,
        adds=adds,
        searches=searches,
        fetches=[e for e in events if e.msg in ("app.preview", "app.open")],
        requests=[e for e in events if e.msg == "http.request"],
        protocol=protocol,
        dedup=dedup,
    )


# -- findings ------------------------------------------------------------------


def pct(n: int, total: int) -> str:
    return f"{100 * n / total:.0f}%" if total else "-"


def ms(x: float) -> str:
    return f"{x / 1000:.1f} s" if x >= 1000 else f"{x:.0f} ms"


def median_ms(xs: Iterable[float]) -> str:
    """The median of xs as a duration, "-" if there are none."""
    values = list(xs)
    return ms(statistics.median(values)) if values else "-"


def quantile(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))] if s else 0.0


def first_line(text: str, limit: int = 140) -> str:
    line = text.strip().splitlines()[0] if text.strip() else ""
    return line if len(line) <= limit else line[: limit - 1] + "…"


def last_status(node: NodeLog) -> Event | None:
    return next((e for e in reversed(node.events) if e.msg == "node.status"), None)


@dataclass(frozen=True, slots=True)
class Restart:
    """A start of a node after an earlier one."""

    t: float
    clean: bool
    """Whether the earlier run logged node.stop (otherwise it was killed or
    crashed)."""
    entries_before: int
    """Index entries the node hosted at its last status check before."""
    entries_after: int
    """... and at its first status check after (-1: none yet)."""


def restarts(node: NodeLog) -> list[Restart]:
    out: list[Restart] = []
    started = stopped = False
    before = 0
    pending: tuple[float, bool, int] | None = None
    for e in node.events:
        if e.msg == "node.start":
            if pending is not None:
                out.append(Restart(*pending, -1))
            pending = (e.t, stopped, before) if started else None
            started, stopped = True, False
        elif e.msg == "node.stop":
            stopped = True
        elif e.msg == "node.status":
            if pending is not None:
                out.append(Restart(*pending, int(e.n("hosted_entries"))))
                pending = None
            before = int(e.n("hosted_entries"))
    if pending is not None:
        out.append(Restart(*pending, -1))
    return out


def findings(a: Analysis) -> list[tuple[Level, str]]:
    out: list[tuple[Level, str]] = []
    level: Level
    collected = {n.name for n in a.nodes}

    for n in a.nodes:
        if not n.events:
            out.append(("critical", f"{n.name}: no event log (never started with this version?)"))
            continue
        st = last_status(n)
        if st is None:
            out.append(("warn", f"{n.name}: no node.status yet"))
            continue
        if st.n("peers") == 0:
            out.append(("critical", f"{n.name}: connected to no peer at its last status check"))
        for dep in ("embedder", "ipfs"):
            if st.s(dep) and st.s(dep) != "ok":
                out.append(("critical", f"{n.name}: {dep} {st.s(dep)} at its last status check"))
        seen = {a.name(p) for p in st.attrs.get("connected") or [] if isinstance(p, str)}
        missing = sorted(collected - seen - {n.name})
        if missing and st.n("peers") > 0:
            out.append(
                (
                    "info",
                    f"{n.name}: not connected to {', '.join(missing)} at its last check "
                    "(the overlay routes through other peers)",
                )
            )
    if a.nodes and all(n.events for n in a.nodes):
        out.append(("ok", f"all {len(a.nodes)} nodes wrote event logs"))
    for n in a.nodes:
        rs = restarts(n)
        if unclean := sum(1 for r in rs if not r.clean):
            out.append(
                (
                    "warn",
                    f"{n.name}: {unclean} unclean stops "
                    "(killed or crashed: no node.stop before the next node.start)",
                )
            )
        for r in rs:
            if r.entries_before > 0 and r.entries_after == 0:
                out.append(
                    (
                        "warn",
                        f"{n.name}: hosted {r.entries_before} index entries before its "
                        f"restart at {when(r.t)}, none after",
                    )
                )
    finals = [st for st in map(last_status, a.nodes) if st is not None]
    library = sum(int(st.n("library")) for st in finals)
    if finals and library and all(st.n("hosted_entries") == 0 for st in finals):
        out.append(
            (
                "critical",
                f"no node hosts any index entry, yet their libraries list {library} files: "
                "searches cannot find them (the index was lost, e.g. when every node "
                "restarted); adding the files again re-indexes them",
            )
        )

    if a.adds:
        by_status = Counter(x.ev.s("status") for x in a.adds)
        ok = by_status["indexed"] + by_status["duplicate"]
        refused = sum(1 for x in a.adds if x.ev.s("stage") in INPUT_STAGES)
        tried = len(a.adds) - refused
        level = "ok" if ok == tried else ("warn" if ok else "critical")
        out.append(
            (
                level,
                f"adds: {ok} of {tried} accepted files succeeded ({pct(ok, tried)}): "
                f"{by_status['indexed']} indexed, {by_status['duplicate']} duplicates, "
                f"{by_status['failed'] - refused} failed; {refused} files refused as input",
            )
        )
        failures = Counter(
            (x.ev.s("stage"), first_line(x.ev.s("err")))
            for x in a.adds
            if x.ev.s("status") == "failed"
        )
        for (stage, err), count in failures.most_common():
            example = next(
                x for x in a.adds if x.ev.s("stage") == stage and first_line(x.ev.s("err")) == err
            )
            what = "refused" if stage in INPUT_STAGES else f"add failed at '{stage}'"
            out.append(
                (
                    "info" if stage in INPUT_STAGES else "critical",
                    f"{what} x{count} (e.g. {example.ev.node} op {example.ev.s('op')}): {err}",
                )
            )
        indexed = [x for x in a.adds if x.ev.s("status") == "indexed"]
        if indexed:
            stored = sum(1 for x in indexed if x.leaf_nodes)
            level = "ok" if stored == len(indexed) else "info"
            out.append(
                (
                    level,
                    f"{stored} of {len(indexed)} indexed files reached a leaf in the collected "
                    "logs (others are stored on peers whose logs were not given)",
                )
            )
        lost = [x for x in a.adds if x.failures]
        if lost:
            out.append(
                (
                    "warn",
                    f"{len(lost)} adds saw index.fail records (a replica set did not "
                    "acknowledge); see Operations",
                )
            )

    if a.searches:
        ok_s = [s for s in a.searches if s.ev.s("stage") == "done"]
        failed = Counter(
            (s.ev.s("stage"), first_line(s.ev.s("err")))
            for s in a.searches
            if s.ev.s("stage") != "done"
        )
        level = "ok" if len(ok_s) == len(a.searches) else ("warn" if ok_s else "critical")
        out.append(
            (
                level,
                f"searches: {len(ok_s)} of {len(a.searches)} answered "
                f"({pct(len(ok_s), len(a.searches))}); "
                f"median {median_ms(s.ev.n('ms') for s in ok_s)}",
            )
        )
        for (stage, err), count in failed.most_common():
            out.append(("critical", f"search failed at '{stage}' x{count}: {err}"))
        incomplete = [s for s in ok_s if not s.ev.b("complete")]
        if incomplete:
            out.append(
                (
                    "warn",
                    f"{len(incomplete)} searches were incomplete (part of the network did "
                    f"not answer; {sum(s.failed_branches for s in incomplete)} failed branches)",
                )
            )
        elif ok_s:
            out.append(("ok", "every answered search was complete"))
        with_hits = sum(1 for s in ok_s if s.ev.n("hits") > 0)
        out.append(
            (
                "info",
                f"{with_hits} of {len(ok_s)} answered searches had hits; queries were "
                f"evaluated on {len(set().union(*(s.evaluated_on for s in ok_s)))} distinct peers",
            )
        )

    if a.fetches:
        bad = [e for e in a.fetches if e.s("err")]
        level = "ok" if not bad else "warn"
        out.append(
            (
                level,
                f"previews and opens: {len(a.fetches) - len(bad)} of {len(a.fetches)} succeeded",
            )
        )
        for err, count in Counter(first_line(e.s("err")) for e in bad).most_common(5):
            out.append(("warn", f"fetch failed x{count}: {err}"))

    server_errors = [e for e in a.requests if e.n("status") >= 500]
    if server_errors:
        routes = Counter(f"{e.node} {e.s('route')} {int(e.n('status'))}" for e in server_errors)
        out.append(
            (
                "warn",
                f"HTTP API: {len(server_errors)} server errors: "
                + ", ".join(f"{r} x{c}" for r, c in routes.most_common(5)),
            )
        )
    denied = [e for e in a.requests if e.n("status") == 401]
    if denied:
        out.append(("info", f"HTTP API: {len(denied)} requests refused for lack of a valid token"))

    if a.protocol["replica.failover"]:
        out.append(
            (
                "info",
                f"{a.protocol['replica.failover']} replica failovers (a replica did not "
                "answer and the next one was tried)",
            )
        )
    if a.dedup["lookup-failed"]:
        out.append(("warn", f"{a.dedup['lookup-failed']} deduplication lookups found no replica"))

    for n in a.nodes:
        # The log for people also warns about what recovers on its own (a
        # relay connection lost and regained) and repeats failed adds, which
        # the events above judge: its lines are context, errors excepted.
        bad_lines = [ln for ln in n.lines if ln.level in ("WARN", "ERROR")]
        for (lvl, msg), count in Counter((ln.level, ln.msg) for ln in bad_lines).most_common(3):
            out.append(("info" if lvl == "WARN" else "warn", f"{n.name} log: {lvl} {msg} x{count}"))
    order = {"critical": 0, "warn": 1, "info": 2, "ok": 3}
    return sorted(out, key=lambda f: order[f[0]])


# -- the report ----------------------------------------------------------------


def when(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows]
    return out


def render(a: Analysis, max_ops: int = 60) -> str:
    events = [e for n in a.nodes for e in n.events]
    span = (
        f"{when(min(e.t for e in events))} to {when(max(e.t for e in events))}"
        if events
        else "no events"
    )
    md = [
        f"# FileNest node logs: {len(a.nodes)} nodes",
        "",
        f"Events from {span}.",
        "",
        "## Findings",
        "",
    ]
    md += [f"- **{MARK[level]}** {text}" for level, text in findings(a)]

    md += ["", "## Nodes", ""]
    rows = []
    for n in a.nodes:
        st = last_status(n)
        starts = sum(1 for e in n.events if e.msg == "node.start")
        start = next((e for e in reversed(n.events) if e.msg == "node.start"), None)
        role = "server" if start and start.s("public") else "laptop"
        if start and start.b("relay_service"):
            role += ", relay"
        rows.append(
            [
                n.name,
                f"…{n.peer[-8:]}" if n.peer else "-",
                role,
                starts,
                sum(1 for r in restarts(n) if not r.clean),
                *(
                    [
                        int(st.n(k))
                        for k in ("peers", "roots", "hosted_nodes", "hosted_entries", "library")
                    ]
                    if st
                    else ["-"] * 5
                ),
                st.s("embedder") if st else "-",
                st.s("ipfs") if st else "-",
            ]
        )
    md += table(
        [
            "node",
            "peer",
            "role",
            "starts",
            "unclean stops",
            "peers",
            "roots",
            "hosted nodes",
            "entries",
            "library",
            "embedder",
            "ipfs",
        ],
        rows,
    )

    md += [
        "",
        "## Connectivity at the last status check",
        "",
        "Rows: the node; columns: whether it was connected to that node.",
        "",
    ]
    names = [n.name for n in a.nodes]
    conn_rows = []
    for n in a.nodes:
        st = last_status(n)
        seen = (
            {a.name(p) for p in (st.attrs.get("connected") or []) if isinstance(p, str)}
            if st
            else set()
        )
        others = len([p for p in seen if p not in names])
        conn_rows.append(
            [
                n.name,
                *("·" if m == n.name else ("yes" if m in seen else "no") for m in names),
                others,
            ]
        )
    md += table(["", *names, "other peers"], conn_rows)

    if a.adds:
        md += ["", "## Adds", ""]
        steps = ("extract", "store", "dedup", "embed", "index", "anchor")
        rows = []
        for status in ("indexed", "duplicate", "failed"):
            xs = [x for x in a.adds if x.ev.s("status") == status]
            if xs:
                rows.append(
                    [
                        status,
                        len(xs),
                        *(ms(statistics.median(x.ev.n(f"{s}_ms") for x in xs)) for s in steps),
                        ms(statistics.median(x.ev.n("ms") for x in xs)),
                    ]
                )
        md += table(["status", "files", *(f"{s} (median)" for s in steps), "total (median)"], rows)
        per_node = Counter((x.ev.node, x.ev.s("status")) for x in a.adds)
        md += [
            "",
            *table(
                ["node", "indexed", "duplicate", "failed"],
                [
                    [
                        n.name,
                        per_node[(n.name, "indexed")],
                        per_node[(n.name, "duplicate")],
                        per_node[(n.name, "failed")],
                    ]
                    for n in a.nodes
                ],
            ),
        ]
        leafs = Counter(name for x in a.adds for name in x.leaf_nodes)
        if leafs:
            md += [
                "",
                "Leaf entries stored per peer: "
                + ", ".join(f"{k} {v}" for k, v in leafs.most_common())
                + ".",
            ]

    if a.searches:
        md += ["", "## Searches", ""]
        ok_s = [s for s in a.searches if s.ev.s("stage") == "done"]
        if ok_s:
            md += table(
                ["", "median", "p95", "max"],
                [
                    [
                        k,
                        ms(statistics.median(s.ev.n(f) for s in ok_s)),
                        ms(quantile([s.ev.n(f) for s in ok_s], 0.95)),
                        ms(max(s.ev.n(f) for s in ok_s)),
                    ]
                    for k, f in (
                        ("embedding the query", "embed_ms"),
                        ("network search", "search_ms"),
                        ("total", "ms"),
                    )
                ],
            )
            md += [
                "",
                "Peers evaluating per query: median "
                f"{statistics.median(len(s.evaluated_on) for s in ok_s)}, query.eval records per "
                f"query: median {statistics.median(s.evaluations for s in ok_s)}.",
            ]

    if a.requests:
        md += ["", "## HTTP API", ""]
        by_route = Counter(
            (e.node, e.s("route"), e.s("client"), int(e.n("status"))) for e in a.requests
        )
        md += table(
            ["node", "route", "client", "status", "requests"],
            [[*k, c] for k, c in sorted(by_route.items())],
        )

    if a.protocol:
        md += ["", "## Protocol events (all nodes)", ""]
        md += table(["event", "count"], sorted(a.protocol.items()))

    md += ["", f"## Operations (last {max_ops})", ""]
    ops: list[tuple[float, list[object]]] = []
    for x in a.adds:
        e = x.ev
        detail = f"{e.s('name')} → {e.s('status')}"
        if e.s("status") == "failed":
            detail += f" at {e.s('stage')}: {first_line(e.s('err'), 90)}"
        elif x.leaf_nodes:
            detail += f"; leaf on {', '.join(sorted(set(x.leaf_nodes)))}"
        if x.dedup:
            detail += f"; dedup {x.dedup}"
        ops.append((e.t, [when(e.t), e.node, "add", e.s("op"), ms(e.n("ms")), detail]))
    for s in a.searches:
        e = s.ev
        if e.s("stage") == "done":
            detail = (
                f"{int(e.n('hits'))} hits, {'complete' if e.b('complete') else 'INCOMPLETE'}; "
                f"evaluated on {', '.join(sorted(s.evaluated_on)) or 'no peer'}"
            )
        else:
            detail = f"failed at {e.s('stage')}: {first_line(e.s('err'), 90)}"
        ops.append((e.t, [when(e.t), e.node, "search", e.s("op"), ms(e.n("ms")), detail]))
    for e in a.fetches:
        detail = (
            e.s("cid")[:16] + "…" + (f" failed: {first_line(e.s('err'), 80)}" if e.s("err") else "")
        )
        ops.append(
            (e.t, [when(e.t), e.node, e.msg.removeprefix("app."), e.s("op"), ms(e.n("ms")), detail])
        )
    ops.sort(key=lambda o: o[0])
    md += table(
        ["time", "node", "kind", "op", "took", "outcome"], [row for _, row in ops[-max_ops:]]
    )
    return "\n".join(md) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="fnlogs", description=__doc__.split("\n\n")[0] if __doc__ else None
    )
    p.add_argument(
        "sources",
        nargs="+",
        metavar="[NAME=]PATH",
        help="a node's home directory, its logs directory, or a copy of its log files",
    )
    p.add_argument("--out", type=Path, help="write the report here instead of standard output")
    p.add_argument("--ops", type=int, default=60, help="operations listed at the end (default 60)")
    args = p.parse_args(argv)
    nodes = []
    for source in args.sources:
        name, path = parse_source(source)
        if not path.is_dir():
            p.error(f"{path} is not a directory")
        nodes.append(read_node(name, path))
    report = render(analyse(nodes), max_ops=args.ops)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Synthetic run directories for the report tests and the sample report.

A small simulated FileNest network: a three-level hierarchy of tagging
vectors whose replica sets are the k_r peers closest to each key, peers that
crash and restart on a schedule, and the files a real run writes: records
(``fnharness.records``), filenestd stdout with plain and slog text lines
(several incarnations for restarted peers) and protocol traces following
docs/TRACING.md, with machine clocks offset from the orchestrator's.

Sends to a crashed replica fail over to the next one (``replica.failover``);
a node whose replicas are all down is unreachable (the search reports
itself incomplete); a restarted peer has lost its state and answers as an
empty subtree (a silent miss). Everything is deterministic for a seed.

pytest runs with ``--import-mode=importlib``, so test modules load this file
by path (see ``load`` in test_report.py).
"""

from __future__ import annotations

import bisect
import hashlib
import json
import random
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fnharness.records import (
    FaultRecord,
    OpRecord,
    PeerRecord,
    PhaseRecord,
    RunManifest,
    RunWriter,
    StatusRecord,
)

START = 1_791_187_200.0
"""2026-10-05 08:00 UTC on the orchestrator's clock."""
OFFSETS = {"laptop": 0.0, "server": -2.5}
"""Seconds to add to each machine's clock (the server runs 2.5 s ahead)."""
ZONES = {"laptop": timezone(timedelta(hours=5, minutes=30)), "server": UTC}
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
PEER_ATTRS = ("from", "to", "client", "origin")


def hexkey(*parts: object) -> str:
    """A 64-hex-digit key derived from ``parts``."""
    return hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()


def peer_id(name: str) -> str:
    """A libp2p-looking peer ID for ``name``."""
    digest = hashlib.sha256(name.encode()).digest() + hashlib.sha256(name[::-1].encode()).digest()
    return "12D3KooW" + "".join(B58[b % 58] for b in digest[:44])


@dataclass
class Spec:
    """What to simulate."""

    scenario: str = "S2"
    seed: int = 7
    description: str = "Crash-stop during queries"
    laptops: int = 4
    servers: int = 8
    roots: int = 5
    children: tuple[int, int] = (2, 3)
    leaves: tuple[int, int] = (1, 3)
    inserts: int = 36
    queries: int = 24
    k_r: int = 3
    groups: dict[str, float] = field(default_factory=lambda: {"topic": 0.6, "doc": 0.4})
    """Label prefix -> fraction of children explored at each node."""
    faults: list[tuple[float, str, str]] = field(
        default_factory=lambda: [
            (6.0, "S1", "crash"),
            (8.0, "S2", "crash"),
            (18.0, "S3", "crash"),
            (26.0, "S3", "restart"),
            (30.0, "L1", "crash"),
        ]
    )
    """(seconds after ingestion starts, peer, action)."""
    failed_search: int | None = 5
    """Index of a search that returns an error (no trace)."""
    traced: bool = True
    run_id: str = ""
    """Defaults to ``<scenario>-seed<seed>``."""
    extra: dict[str, Any] = field(default_factory=dict)
    """More manifest parameters."""


@dataclass
class Node:
    key: str
    depth: int
    children: list[Node] = field(default_factory=list)
    inserts: list[float] = field(default_factory=list)
    """Times entries were stored under this node (leaves: at it)."""


class Sim:
    """One simulated run, written to a directory."""

    def __init__(self, spec: Spec, directory: Path) -> None:
        self.spec = spec
        self.dir = directory
        self.rng = random.Random(spec.seed)
        self.peers = [(f"L{i}", "laptop") for i in range(spec.laptops)]
        self.peers += [(f"S{i}", "server") for i in range(spec.servers)]
        self.machine = dict(self.peers)
        self.ids = {name: peer_id(name) for name, _ in self.peers}
        self.writer = RunWriter(directory)
        self.logs: dict[str, list[str]] = {name: [] for name, _ in self.peers}
        self.traces: dict[str, list[str]] = {name: [] for name, _ in self.peers}
        self.down_since: dict[str, float] = {}
        self.restarts: dict[str, list[float]] = {}
        self.intervals: list[tuple[str, float, float | None]] = []
        self.roots = self._hierarchy()
        self.t = START

    # -- hierarchy and replicas --------------------------------------------

    def _hierarchy(self) -> list[Node]:
        roots = []
        for i in range(self.spec.roots):
            root = Node(hexkey(self.spec.seed, "root", i), 1)
            for j in range(self.rng.randint(*self.spec.children)):
                child = Node(hexkey(root.key, j), 2)
                child.children = [
                    Node(hexkey(child.key, k), 3)
                    for k in range(self.rng.randint(*self.spec.leaves))
                ]
                root.children.append(child)
            roots.append(root)
        return roots

    def replicas(self, key: str) -> list[str]:
        """R(t): the k_r peers closest to ``key``, primary first."""
        return sorted(self.machine, key=lambda p: hexkey(key, p))[: self.spec.k_r]

    def down(self, peer: str, t: float) -> bool:
        return any(p == peer and s <= t and (e is None or t < e) for p, s, e in self.intervals)

    def hosted(self, peer: str, node: Node, t: float) -> bool:
        """Whether ``peer`` holds state for ``node`` at ``t``: not if it
        restarted after the node got its first entry."""
        first = node.inserts[0] if node.inserts else None
        return first is not None and not any(first < r <= t for r in self.restarts.get(peer, []))

    def all_nodes(self) -> list[Node]:
        out, stack = [], list(self.roots)
        while stack:
            n = stack.pop()
            out.append(n)
            stack.extend(n.children)
        return out

    # -- output ------------------------------------------------------------

    def stamp(self, peer: str, t: float, ms: bool = False) -> str:
        m = self.machine[peer]
        dt = datetime.fromtimestamp(t - OFFSETS[m], ZONES[m])
        text = dt.isoformat(timespec="milliseconds" if ms else "microseconds")
        return text.replace("+00:00", "Z")

    def trace(self, peer: str, t: float, msg: str, **attrs: Any) -> None:
        if not self.spec.traced:
            return
        record: dict[str, Any] = {"time": self.stamp(peer, t), "level": "INFO", "msg": msg}
        record["peer"] = self.ids[peer]
        for k, v in attrs.items():
            record[k] = self.ids.get(v, v) if k in PEER_ATTRS and isinstance(v, str) else v
        self.traces[peer].append(json.dumps(record))

    def slog(self, who: str, t: float, level: str, msg: str, **attrs: str) -> None:
        parts = [f"time={self.stamp(who, t, ms=True)}", f"level={level}", f"msg={_quote(msg)}"]
        parts += [f"{k}={_quote(v)}" for k, v in attrs.items()]
        self.logs[who].append(" ".join(parts))

    def start_lines(self, peer: str) -> None:
        port = 4101 + int(peer[1:]) if peer[0] == "L" else 4201 + int(peer[1:])
        host = "127.0.0.1" if self.machine[peer] == "laptop" else "192.0.2.10"
        self.logs[peer].append(f"p2p address: /ip4/{host}/tcp/{port}/p2p/{self.ids[peer]}")
        self.logs[peer].append(f"api address: 127.0.0.1:{port + 3000}")

    def tick(self, lo: float = 0.002, hi: float = 0.012) -> float:
        self.t += self.rng.uniform(lo, hi)
        return self.t

    def peers_down(self, t: float) -> int:
        return sum(1 for p in self.machine if self.down(p, t))

    def alive(self, t: float) -> list[str]:
        return [p for p in self.machine if not self.down(p, t)]

    # -- the run -----------------------------------------------------------

    def run(self) -> RunManifest:
        spec = self.spec
        for peer in self.machine:
            self.start_lines(peer)
        self.phase("startup", START, START + 2)
        ingest = START + 3
        self.schedule_faults(ingest)
        self.t = ingest
        for i in range(spec.inserts):
            self.t = ingest + i * 0.4
            self.insert(i)
        self.phase("ingest", ingest, self.t + 0.5)
        q0 = self.t + 2
        for j in range(spec.queries):
            self.t = q0 + j * 1.0
            self.search(j)
        end = self.t + 2
        self.phase("queries", q0, end - 1)
        if spec.faults:
            self.phase("faults", ingest, end - 1)
        self.status(START, end)
        manifest = RunManifest(
            run_id=spec.run_id or f"{spec.scenario.lower()}-seed{spec.seed}",
            scenario=spec.scenario,
            description=spec.description,
            seed=spec.seed,
            started=START,
            finished=end,
            peers=[PeerRecord(n, m, self.ids[n]) for n, m in self.peers],
            clock_offsets=dict(OFFSETS),
            parameters={
                "D": 3,
                "k_r": spec.k_r,
                "alpha": [1.1, 0.7, 0.4],
                "beta0": 0.62,
                "roots": spec.roots,
                "bootstrap": ["S0", "S1"],
                "relays": ["S0", "S1"],
                **spec.extra,
            },
        )
        self.writer.write_manifest(manifest)
        for peer in self.machine:
            (self.dir / "logs").mkdir(exist_ok=True)
            (self.dir / "logs" / f"{peer}.log").write_text(
                "\n".join(self.logs[peer]) + "\n", encoding="utf-8"
            )
            if spec.traced:
                (self.dir / "traces").mkdir(exist_ok=True)
                (self.dir / "traces" / f"{peer}.jsonl").write_text(
                    "".join(line + "\n" for line in self.traces[peer]), encoding="utf-8"
                )
        return manifest

    def phase(self, name: str, start: float, end: float) -> None:
        self.writer.append(PhaseRecord(start, name, "start"))
        self.writer.append(PhaseRecord(end, name, "end"))

    def schedule_faults(self, t0: float) -> None:
        for rel, peer, action in sorted(self.spec.faults):
            t = t0 + rel
            if action == "crash":
                self.down_since[peer] = t
                self.writer.append(FaultRecord(t, peer, "crash", downtime_s=None))
                # The process dies mid-write: a truncated last line.
                self.logs[peer].append(
                    f'time={self.stamp(peer, t, ms=True)} level=WARN msg="overlay: forw'
                )
            else:
                began = self.down_since.pop(peer)
                self.intervals.append((peer, began, t))
                self.restarts.setdefault(peer, []).append(t)
                self.writer.append(FaultRecord(t, peer, "restart"))
                other = next(p for p in ("S1", "S0") if p != peer)
                self.slog(
                    peer,
                    t + 0.1,
                    "WARN",
                    "p2p: bootstrap peer unreachable",
                    peer=self.ids[other],
                    err="dial backoff",
                )
                self.start_lines(peer)
                self.slog(
                    peer,
                    t + 0.4,
                    "WARN",
                    "overlay: fetch root view",
                    peer=self.ids[other],
                    err=f"network: peer unreachable: {self.ids[other]}",
                )
        self.intervals += [(p, t, None) for p, t in self.down_since.items()]

    def send(self, sender: str, key: str, proto: str, read: bool) -> tuple[str | None, int]:
        """Deliver to the replica set of ``key``: (peer that acknowledged or
        None, attempts), tracing a failover for each down replica followed
        by another."""
        order = self.replicas(key)
        if read:
            j = self.rng.randrange(len(order))
            order = order[j:] + order[:j]
        for attempt, peer in enumerate(order, start=1):
            if not self.down(peer, self.t):
                return peer, attempt
            self.t += 2.0 if attempt == 1 else 0.0
            if attempt < len(order):
                self.trace(
                    sender,
                    self.t,
                    "replica.failover",
                    proto=f"/filenest/{proto}/1",
                    key=key,
                    to=peer,
                    attempt=attempt,
                    err="context deadline exceeded",
                )
        return None, len(order)

    def insert(self, i: int) -> None:
        origin = self.rng.choice(self.alive(self.t))
        cid = "bafkrei" + hexkey("cid", self.spec.seed, i)[:52]
        root = self.rng.choice(self.roots)
        child = self.rng.choice(root.children)
        leaf = self.rng.choice(child.children)
        start = self.t
        if i % 9 == 8:
            # A duplicate: the dedup record names an earlier CID's leaf.
            self.trace(origin, self.tick(), "dedup.check", cid=cid, result="remote-hit")
            leaf_peer = self.replicas(leaf.key)[0]
            self.trace(
                leaf_peer, self.tick(), "dedup.origin", cid=cid, leaf=leaf.key, origin=origin
            )
            self.writer.append(
                OpRecord(
                    start,
                    "index",
                    origin,
                    True,
                    (self.t - start) * 1000,
                    cid=cid,
                    status="duplicate",
                )
            )
            return
        self.trace(origin, self.tick(), "dedup.check", cid=cid, result="miss")
        self.trace(
            origin, self.tick(), "index.begin", cid=cid, root=root.key, create=not root.inserts
        )
        if not root.inserts:
            self.trace(origin, self.tick(), "root.publish", root=root.key, count=1)
            for peer in self.rng.sample(sorted(self.machine), 3):
                self.trace(
                    peer,
                    self.tick(),
                    "root.merge",
                    root=root.key,
                    **{"from": origin, "accepted": True},
                )
        sender, ok = origin, True
        for node in (root, child, leaf):
            to, attempts = self.send(sender, node.key, "index", read=False)
            if to is None:
                self.trace(
                    sender,
                    self.tick(),
                    "index.fail",
                    cid=cid,
                    node=node.key,
                    depth=node.depth,
                    err="overlay: no replica acknowledged",
                )
                if sender != origin:
                    self.slog(
                        sender,
                        self.t,
                        "WARN",
                        "overlay: forward index",
                        cid=cid,
                        child=node.key,
                        err="overlay: no replica acknowledged "
                        f"/filenest/index/1: {self.replicas(node.key)[0]}: "
                        f"network: peer unreachable: {self.ids[self.replicas(node.key)[0]]}",
                    )
                ok = False
                break
            if sender != origin:
                self.trace(
                    sender,
                    self.tick(),
                    "index.forward",
                    cid=cid,
                    node=node.key,
                    depth=node.depth,
                    create=not node.inserts,
                    to=to,
                    attempts=attempts,
                )
            self.trace(
                to,
                self.tick(),
                "index.apply",
                cid=cid,
                node=node.key,
                depth=node.depth,
                create=not node.inserts,
                adopted=attempts > 1,
                **{"from": sender},
            )
            for other in self.replicas(node.key):
                if other != to:
                    up = not self.down(other, self.t)
                    self.trace(
                        to,
                        self.tick(),
                        "sync.send",
                        node=node.key,
                        depth=node.depth,
                        to=other,
                        ok=up,
                    )
                    if up:
                        self.trace(
                            other,
                            self.tick(),
                            "sync.apply",
                            node=node.key,
                            depth=node.depth,
                            **{"from": to},
                        )
            sender = to
        if ok:
            for node in (root, child, leaf):
                node.inserts.append(self.t)
            self.trace(sender, self.tick(), "index.stored", cid=cid, node=leaf.key, origin=origin)
            self.trace(
                origin,
                self.tick(),
                "index.done",
                cid=cid,
                leaf=leaf.key,
                ms=round((self.t - start) * 1000, 3),
            )
            self.writer.append(
                OpRecord(
                    start,
                    "index",
                    origin,
                    True,
                    (self.t - start) * 1000,
                    cid=cid,
                    status="indexed",
                    peers_down=self.peers_down(start),
                )
            )
        else:
            self.writer.append(
                OpRecord(
                    start,
                    "index",
                    origin,
                    False,
                    5000.0,
                    cid=cid,
                    error="DEADLINE_EXCEEDED: context deadline exceeded",
                    peers_down=self.peers_down(start),
                )
            )

    def search(self, j: int) -> None:
        spec = self.spec
        names = list(spec.groups)
        group = names[j % len(names)]
        explore = spec.groups[group]
        client = self.rng.choice(self.alive(self.t))
        label = f"{group}:topic{j % 3}:{j}"
        start = self.t
        down = self.peers_down(start)
        if j == spec.failed_search:
            self.writer.append(
                OpRecord(
                    start,
                    "search",
                    client,
                    False,
                    12.0,
                    query=label,
                    error="UNAVAILABLE: connection refused",
                    peers_down=down,
                )
            )
            return
        qid = hexkey("query", spec.seed, j)[:32]
        live = [r for r in self.roots if r.inserts]
        explored = self.rng.sample(live, max(1, round(len(live) * explore)))
        self.tick(0.03, 0.05)
        self.trace(
            client,
            self.t,
            "query.begin",
            query=qid,
            explored=len(explored),
            total=len(self.roots),
            radius=0.62,
        )
        got, expected, failed, results = 0, 0, 0, 0

        def visit(node: Node, sender: str, credit: str) -> None:
            nonlocal got, expected, failed, results
            to, attempts = self.send(sender, node.key, "query", read=True)
            self.trace(
                sender,
                self.tick(),
                "query.forward",
                query=qid,
                node=node.key,
                depth=node.depth,
                to=to or "",
                attempts=attempts,
                ok=to is not None,
            )
            if to is None:
                failed += 1
                if sender != client:
                    self.trace(
                        client,
                        self.tick(),
                        "query.result",
                        query=qid,
                        **{"from": sender},
                        matches=0,
                        credit=credit,
                        failed=1,
                    )
                    results += 1
                return
            if not self.hosted(to, node, self.t):
                self.trace(
                    to,
                    self.tick(),
                    "query.eval",
                    query=qid,
                    node=node.key,
                    depth=node.depth,
                    client=client,
                    hosted=False,
                    explored=0,
                    total=0,
                    matches=0,
                )
                self.trace(
                    client,
                    self.tick(),
                    "query.result",
                    query=qid,
                    **{"from": to},
                    matches=0,
                    credit=credit,
                    failed=0,
                )
                results += 1
                return
            if node.depth == 3:
                m = self.leaf_matches(node)
                got += m
                self.trace(
                    to,
                    self.tick(),
                    "query.eval",
                    query=qid,
                    node=node.key,
                    depth=3,
                    client=client,
                    hosted=True,
                    explored=0,
                    total=0,
                    matches=m,
                )
                self.trace(
                    client,
                    self.tick(),
                    "query.result",
                    query=qid,
                    **{"from": to},
                    matches=m,
                    credit=credit,
                    failed=0,
                )
                results += 1
                return
            kids = self.explored(node, explore)
            self.trace(
                to,
                self.tick(),
                "query.eval",
                query=qid,
                node=node.key,
                depth=node.depth,
                client=client,
                hosted=True,
                explored=len(kids),
                total=len(node.children),
                matches=0,
            )
            for kid in kids:
                visit(kid, to, f"{credit}/{len(kids)}" if credit != "1" else f"1/{len(kids)}")

        for root in explored:
            expected += self.subtree_matches(root, explore)
            visit(root, client, f"1/{len(explored)}")
        self.trace(
            client,
            self.tick(),
            "query.done",
            query=qid,
            complete=failed == 0,
            failed=failed,
            results=got,
            ms=round((self.t - start) * 1000, 3),
        )
        recall = got / expected if expected else 1.0
        self.writer.append(
            OpRecord(
                start,
                "search",
                client,
                True,
                (self.t - start) * 1000 + 5,
                query=label,
                complete=failed == 0,
                failed_branches=failed,
                results=got,
                expected=expected,
                recall=recall,
                precision=1.0,
                peers_down=down,
            )
        )

    def explored(self, node: Node, fraction: float) -> list[Node]:
        """The children a query explores: a deterministic share of those
        with entries (the pruning test, simulated)."""
        kids = [c for c in node.children if c.inserts]
        if not kids:
            return []
        n = max(1, round(len(kids) * fraction))
        return sorted(kids, key=lambda c: c.key)[:n]

    def leaf_matches(self, leaf: Node) -> int:
        n = sum(1 for t in leaf.inserts if t <= self.t)
        return min(n, 1 + n // 2) if n else 0

    def subtree_matches(self, node: Node, fraction: float) -> int:
        if node.depth == 3:
            return self.leaf_matches(node)
        return sum(self.subtree_matches(c, fraction) for c in self.explored(node, fraction))

    def status(self, start: float, end: float) -> None:
        nodes = self.all_nodes()
        members = {n.key: set(self.replicas(n.key)) for n in nodes}
        t = start + 1
        while t < end:
            for peer, machine in self.peers:
                alive = not self.down(peer, t)
                if not alive:
                    self.writer.append(StatusRecord(t, peer, False))
                    continue
                held = [n for n in nodes if peer in members[n.key] and self.hosted(peer, n, t)]
                entries = sum(bisect.bisect_right(n.inserts, t) for n in held if n.depth == 3)
                up = len(self.alive(t)) - 1
                self.writer.append(
                    StatusRecord(
                        t + self.rng.uniform(0, 0.2),
                        peer,
                        True,
                        connected_peers=min(up, 6 + self.rng.randrange(3))
                        if machine == "laptop"
                        else up - self.rng.randrange(2),
                        root_vectors=len(self.roots),
                        hosted_nodes=len(held),
                        hosted_entries=entries,
                    )
                )
            t += 2.0


def _quote(value: str) -> str:
    """Go TextHandler quoting: quote when the value has spaces, ``=`` or quotes."""
    if value and not any(c in value for c in ' ="\\'):
        return value
    return json.dumps(value)


def make_run(directory: Path, spec: Spec | None = None) -> RunManifest:
    """Simulate ``spec`` and write the run to ``directory``."""
    return Sim(spec or Spec(), directory).run()

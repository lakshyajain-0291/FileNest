"""Randomized, controlled crash faults injected from outside the peers.

A ``FaultPlan`` describes random crashes as a seeded Poisson process; its
schedule is computed in advance from the seed alone, so the same plan always
crashes the same peers at the same offsets, and two runs that differ only in
the code under test see identical faults. A ``FaultInjector`` executes a
schedule against a ``Cluster`` (real process kills, nothing inside filenestd
knows) and records every action as a ``FaultRecord``. It also crashes and
restarts named groups of peers on demand, for correlated failures.
"""

from __future__ import annotations

import heapq
import logging
import random
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from types import TracebackType
from typing import Any

from fnharness.cluster import Cluster
from fnharness.metrics import Clock
from fnharness.records import FaultAction, FaultRecord, RunWriter
from fnharness.topology import Machine, Topology

_log = logging.getLogger(__name__)


def peers_on(topology: Topology, *machines: Machine) -> tuple[str, ...]:
    """Names of the peers on ``machines`` (on every machine when none is
    given), in topology order."""
    return tuple(p.name for p in topology.peers if not machines or p.machine in machines)


def infrastructure(topology: Topology) -> frozenset[str]:
    """The bootstrap and relay peers. Random fault plans protect them: their
    loss cuts joining and firewalled peers off the network, which is a
    different failure (scenario S5) from losing replicas."""
    return frozenset(p.name for p in topology.peers if p.bootstrap or p.relay_service)


@dataclass(frozen=True, slots=True)
class FaultEvent:
    """One planned action, ``at_s`` seconds after the injector starts."""

    at_s: float
    peer: str
    action: FaultAction
    downtime_s: float | None = None
    """For a crash that is followed by a restart: the planned downtime."""


@dataclass(frozen=True, slots=True)
class FaultPlan:
    """Random crashes: a Poisson process with ``rate_per_min`` arrivals per
    minute during ``[start_after_s, start_after_s + duration_s)`` after the
    injector starts.

    Each arrival crashes a peer drawn uniformly from the eligible peers
    (``targets`` minus ``protected``) that are up at that moment. An arrival
    that would put more than ``max_down`` of this plan's peers down at once is
    dropped, so with crash-stop faults at most ``max_down`` crashes happen in
    all. With ``downtime_s = (lo, hi)`` every crashed peer is restarted after
    a downtime drawn uniformly from ``[lo, hi]``; restarts may fall after the
    window. With ``downtime_s = None`` crashed peers stay down (crash-stop).
    """

    seed: int
    start_after_s: float
    duration_s: float
    rate_per_min: float
    max_down: int
    downtime_s: tuple[float, float] | None
    targets: tuple[str, ...]
    protected: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.start_after_s < 0 or self.duration_s < 0:
            raise ValueError("fault window must not start or last a negative time")
        if self.rate_per_min < 0:
            raise ValueError(f"fault rate {self.rate_per_min}, want >= 0")
        if self.max_down < 0:
            raise ValueError(f"max_down {self.max_down}, want >= 0")
        if self.downtime_s is not None:
            lo, hi = self.downtime_s
            if not 0 <= lo <= hi:
                raise ValueError(f"downtime range {self.downtime_s}, want 0 <= lo <= hi")
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("fault targets contain duplicates")

    @property
    def eligible(self) -> tuple[str, ...]:
        """The peers this plan may crash, in target order."""
        return tuple(name for name in self.targets if name not in self.protected)

    def schedule(self) -> tuple[FaultEvent, ...]:
        """The plan's actions in execution order, a function of the plan
        alone (the seed fixes every random draw).

        Restarts free their peer's slot under ``max_down`` at their planned
        time. Events at the same instant put restarts first, matching the
        rule that a restart due by an arrival's time has happened."""
        rng = random.Random(self.seed)
        eligible = self.eligible
        if self.rate_per_min == 0 or self.max_down == 0 or not eligible:
            return ()
        events: list[FaultEvent] = []
        restarts: list[tuple[float, str]] = []
        down: set[str] = set()
        end = self.start_after_s + self.duration_s
        t = self.start_after_s
        while True:
            t += rng.expovariate(self.rate_per_min / 60)
            if t >= end:
                break
            while restarts and restarts[0][0] <= t:
                down.discard(heapq.heappop(restarts)[1])
            up = [name for name in eligible if name not in down]
            if len(down) >= self.max_down or not up:
                continue
            peer = rng.choice(up)
            down.add(peer)
            if self.downtime_s is None:
                events.append(FaultEvent(at_s=t, peer=peer, action="crash"))
                continue
            downtime = rng.uniform(*self.downtime_s)
            events.append(FaultEvent(at_s=t, peer=peer, action="crash", downtime_s=downtime))
            events.append(FaultEvent(at_s=t + downtime, peer=peer, action="restart"))
            heapq.heappush(restarts, (t + downtime, peer))
        return tuple(sorted(events, key=lambda e: (e.at_s, e.action != "restart")))

    def describe(self) -> dict[str, Any]:
        """The plan as JSON-ready run parameters."""
        return {
            "seed": self.seed,
            "start_after_s": self.start_after_s,
            "duration_s": self.duration_s,
            "rate_per_min": self.rate_per_min,
            "max_down": self.max_down,
            "downtime_s": None if self.downtime_s is None else list(self.downtime_s),
            "targets": list(self.targets),
            "protected": sorted(self.protected),
        }


class FaultInjector:
    """Executes a fault plan against a cluster and records every action.

    ``start`` runs the plan's schedule on a background thread, timed from the
    call; ``stop`` cancels what has not happened yet. Events run one at a
    time in schedule order, so a slow restart delays the events after it but
    the planned bound on concurrently crashed peers holds exactly.
    ``crash_group`` and ``restart_group`` act on named peers immediately, for
    targeted correlated failures. ``down`` is the set of peers this injector
    crashed that are not back yet: the harness's ``peers_down``.

    A failing kill or restart (an SSH hiccup, a peer that does not come up)
    is logged and leaves the peer's recorded state unchanged rather than
    aborting the experiment; a peer whose restart failed stays in ``down``.
    """

    def __init__(
        self, cluster: Cluster, plan: FaultPlan | None, writer: RunWriter, clock: Clock
    ) -> None:
        self.plan = plan
        self.schedule = plan.schedule() if plan is not None else ()
        self._cluster = cluster
        self._writer = writer
        self._clock = clock
        self._down: set[str] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def down(self) -> frozenset[str]:
        """The peers this injector has crashed and not yet restarted."""
        with self._lock:
            return frozenset(self._down)

    def start(self) -> None:
        """Start executing the schedule; offsets count from now."""
        if self._thread is not None:
            raise RuntimeError("fault injector already started")
        origin = self._clock.now()
        self._thread = threading.Thread(
            target=self._execute, args=(origin,), name="fault-injector", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Cancel the remaining schedule and wait for the action in progress.
        Peers that are down stay down. Idempotent."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def __enter__(self) -> FaultInjector:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()

    def crash_group(self, names: Iterable[str]) -> None:
        """Crash ``names`` one after another, as fast as the cluster kills."""
        for name in names:
            self._crash(name, None)

    def restart_group(self, names: Iterable[str]) -> None:
        """Restart those of ``names`` this injector crashed, one after another
        (each returns once the peer serves)."""
        for name in names:
            self._restart(name)

    def _execute(self, origin: float) -> None:
        for event in self.schedule:
            if self._clock.sleep(origin + event.at_s - self._clock.now(), self._stop):
                return
            if event.action == "crash":
                self._crash(event.peer, event.downtime_s)
            else:
                self._restart(event.peer)

    def _crash(self, name: str, downtime_s: float | None) -> None:
        t = self._clock.now()
        try:
            self._cluster.crash(name)
        except Exception:
            _log.exception("crash of %s failed", name)
            return
        with self._lock:
            self._down.add(name)
        self._writer.append(FaultRecord(t=t, peer=name, action="crash", downtime_s=downtime_s))
        _log.info("crashed %s", name)

    def _restart(self, name: str) -> None:
        with self._lock:
            if name not in self._down:
                _log.warning("not restarting %s: this injector did not crash it", name)
                return
        t = self._clock.now()
        try:
            self._cluster.restart(name)
        except Exception:
            _log.exception("restart of %s failed; it stays down", name)
            return
        with self._lock:
            self._down.discard(name)
        self._writer.append(FaultRecord(t=t, peer=name, action="restart"))
        _log.info("restarted %s", name)

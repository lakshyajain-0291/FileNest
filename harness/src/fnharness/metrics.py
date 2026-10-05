"""Measurement: the orchestrator's clock, scenario phases and periodic
``GetStatus`` samples of every peer.

Every timestamp the harness records comes from one ``Clock`` so that
operations, faults, phases and status samples share a time base (the
orchestrator's wall clock, as ``fnharness.records`` requires). Waiting also
goes through the clock: tests substitute a virtual clock and run a scenario
of many minutes in milliseconds.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import TracebackType
from typing import Protocol

from filenest.sdk import ServiceError
from filenest.sdk.node import NodeStatus

from fnharness.cluster import Cluster
from fnharness.records import PhaseRecord, RunWriter, StatusRecord

_log = logging.getLogger(__name__)


class Clock(Protocol):
    """Time source and interruptible wait of the harness."""

    def now(self) -> float:
        """Current time, Unix seconds on the orchestrator."""
        ...

    def sleep(self, seconds: float, stop: threading.Event) -> bool:
        """Wait ``seconds`` (nothing if negative) or until ``stop`` is set;
        return whether ``stop`` is set."""
        ...


class SystemClock:
    """The real clock: ``time.time`` and ``Event.wait``."""

    def now(self) -> float:
        return time.time()

    def sleep(self, seconds: float, stop: threading.Event) -> bool:
        return stop.wait(max(0.0, seconds))


@contextmanager
def phase(writer: RunWriter, clock: Clock, name: str) -> Iterator[None]:
    """Bracket a scenario phase with ``start`` and ``end`` PhaseRecords; the
    end is written even when the phase fails, so the timeline stays closed."""
    writer.append(PhaseRecord(t=clock.now(), phase=name, event="start"))
    _log.info("phase %s started", name)
    try:
        yield
    finally:
        writer.append(PhaseRecord(t=clock.now(), phase=name, event="end"))
        _log.info("phase %s ended", name)


class StatusClient(Protocol):
    """What the poller uses of a peer's API."""

    def status(self) -> NodeStatus:
        """Report identity, parameters and hosted state."""
        ...

    def close(self) -> None:
        """Release the connection."""
        ...


class StatusPoller:
    """Samples ``GetStatus`` of every peer of the topology every
    ``interval_s`` seconds on a background thread, one StatusRecord per peer
    and round.

    A peer the cluster reports dead yields ``alive=False``; a live peer whose
    API does not answer (still starting, overloaded) yields ``alive=True``
    without counters, so a gap in the counters is never mistaken for a crash.
    The peers of a round are sampled concurrently so one slow peer does not
    stretch the round; ``client_factory`` should therefore give clients a
    deadline shorter than the interval. Clients are opened once per API
    address (a restarted peer keeps its address) and closed by ``stop``.
    """

    def __init__(
        self,
        cluster: Cluster,
        writer: RunWriter,
        interval_s: float,
        client_factory: Callable[[str], StatusClient],
        clock: Clock | None = None,
        workers: int = 8,
    ) -> None:
        if interval_s <= 0:
            raise ValueError(f"status interval {interval_s}, want > 0")
        self._cluster = cluster
        self._writer = writer
        self._interval = interval_s
        self._factory = client_factory
        self._clock = clock or SystemClock()
        self._workers = workers
        self._clients: dict[str, StatusClient] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample(self) -> list[StatusRecord]:
        """Take one round of samples, append them to the run and return them
        in topology order."""
        names = [peer.name for peer in self._cluster.topology.peers]
        with ThreadPoolExecutor(max_workers=self._workers) as pool:
            records = list(pool.map(self._sample_peer, names))
        for record in records:
            self._writer.append(record)
        return records

    def start(self) -> None:
        """Start sampling: one round now, then one per interval."""
        if self._thread is not None:
            raise RuntimeError("status poller already started")
        self._thread = threading.Thread(target=self._loop, name="status-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop sampling, wait for the current round, close the clients.
        Idempotent."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        with self._lock:
            clients, self._clients = list(self._clients.values()), {}
        for client in clients:
            client.close()

    def __enter__(self) -> StatusPoller:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()

    def _loop(self) -> None:
        while not self._stop.is_set():
            began = self._clock.now()
            self.sample()
            if self._clock.sleep(self._interval - (self._clock.now() - began), self._stop):
                return

    def _sample_peer(self, name: str) -> StatusRecord:
        t = self._clock.now()
        if not self._cluster.alive(name):
            return StatusRecord(t=t, peer=name, alive=False)
        try:
            status = self._client(self._cluster.info(name).api).status()
        except ServiceError as err:
            _log.debug("status of %s: %s", name, err)
            return StatusRecord(t=t, peer=name, alive=True)
        return StatusRecord(
            t=t,
            peer=name,
            alive=True,
            connected_peers=status.connected_peers,
            root_vectors=status.root_vectors,
            hosted_nodes=status.hosted_nodes,
            hosted_entries=status.hosted_entries,
        )

    def _client(self, address: str) -> StatusClient:
        with self._lock:
            client = self._clients.get(address)
            if client is None:
                client = self._clients[address] = self._factory(address)
            return client

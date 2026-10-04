"""The Cluster interface: lifecycle control of an experiment's peers.

Scenarios and the fault injector depend only on this protocol; the process
implementation (local processes and SSH-controlled remote ones) lives in
``fnharness.processes``. Crashes are real process kills from the outside:
nothing inside filenestd knows it is being tested.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from fnharness.topology import Machine, Topology


@dataclass(frozen=True, slots=True)
class PeerInfo:
    """A running (or last running) peer as the orchestrator sees it."""

    name: str
    machine: Machine
    peer_id: str
    """libp2p peer ID; stable across restarts (persisted identity)."""
    api: str
    """``host:port`` of its gRPC API, reachable from the orchestrator."""
    p2p_addrs: tuple[str, ...]
    """Multiaddrs it printed at its last start."""


class Cluster(Protocol):
    """Starts, kills and restarts the peers of a topology."""

    @property
    def topology(self) -> Topology:
        """The topology this cluster runs."""
        ...

    def start(self) -> None:
        """Start every peer: bootstrap and relay peers first, then the rest
        joining through them. Returns once every peer serves its API.
        Clears state left by earlier runs except identity keys, so peer IDs
        are stable across runs."""
        ...

    def stop(self) -> None:
        """Stop every live peer gracefully (SIGTERM / CTRL-BREAK equivalent),
        killing any that do not exit within a few seconds. Idempotent."""
        ...

    def crash(self, name: str) -> None:
        """Kill peer ``name`` immediately (SIGKILL / TerminateProcess): no
        shutdown code runs, in-flight messages are lost. No-op if dead."""
        ...

    def restart(self, name: str) -> None:
        """Start a dead peer again with the same identity, ports and flags,
        joining through the bootstrap peers; returns once its API serves.
        Its in-memory index state is gone, as after a real crash."""
        ...

    def alive(self, name: str) -> bool:
        """Whether the peer's process is running."""
        ...

    def info(self, name: str) -> PeerInfo:
        """How to reach peer ``name``; valid after it started once."""
        ...

    def clock_offsets(self) -> Mapping[Machine, float]:
        """Seconds to add to a machine's wall-clock timestamps (logs, traces)
        to express them in the orchestrator's clock, measured at start."""
        ...

    def collect(self, dest: Path) -> None:
        """Copy every peer's log and trace (all incarnations, appended) to
        ``dest/logs/<name>.log`` and ``dest/traces/<name>.jsonl``."""
        ...

"""Experiment topology: the machines and the filenestd peers on them.

A topology is a TOML file (see ``harness/topologies/``). Relative paths in it
are resolved against the file's directory. Peers are declared in groups and
expanded here, so every other part of the harness sees one flat, ordered
list of ``PeerSpec``.
"""

from __future__ import annotations

import enum
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit, urlunsplit


class Machine(enum.StrEnum):
    """Where a peer runs."""

    LAPTOP = "laptop"
    """The orchestrator's own machine; processes are started directly."""
    SERVER = "server"
    """A remote machine, controlled over SSH."""


@dataclass(frozen=True, slots=True)
class MachineSpec:
    """One machine of the experiment."""

    machine: Machine
    ssh: str | None
    """SSH destination (``user@host``); None for the orchestrator's machine."""
    listen_host: str
    """IPv4 address peers on this machine listen on (and so advertise)."""
    workdir: str
    """Directory holding one subdirectory per peer (identity, log, trace)."""
    filenestd: str
    """Path of the filenestd binary on this machine."""
    kubo_api: str
    """Kubo RPC URL as seen on this machine, e.g. http://127.0.0.1:5001."""
    tunnel_offset: int | None
    """For a remote machine: its loopback port P is forwarded to the
    orchestrator's loopback port P + offset over one SSH connection. None for
    the orchestrator's machine."""

    def local_port(self, port: int) -> int:
        """The orchestrator-side port of this machine's loopback ``port``."""
        return port + (self.tunnel_offset or 0)

    @property
    def kubo_api_from_orchestrator(self) -> str:
        """``kubo_api`` as the orchestrator reaches it (through the tunnel
        for a remote machine; the cluster forwards the Kubo port too)."""
        url = urlsplit(self.kubo_api)
        if url.port is None:
            raise ValueError(f"kubo_api {self.kubo_api} has no explicit port")
        return urlunsplit(url._replace(netloc=f"127.0.0.1:{self.local_port(url.port)}"))


@dataclass(frozen=True, slots=True)
class PeerSpec:
    """One filenestd process."""

    name: str
    """Unique short name, e.g. ``L3`` or ``S17``; also its directory name."""
    machine: Machine
    p2p_port: int
    api_port: int
    """API port on the peer's own machine (loopback)."""
    bootstrap: bool
    """Other peers join the network through bootstrap peers."""
    relay_service: bool
    """Serves as a circuit relay (filenestd -relay-service)."""
    behind_firewall: bool
    """Not directly reachable: joins through the relay peers (-relay)."""


@dataclass(frozen=True, slots=True)
class DaemonOptions:
    """filenestd flags shared by every peer."""

    ack_timeout: str
    root_publish_interval: str
    log_level: str
    trace: bool


@dataclass(frozen=True, slots=True)
class Topology:
    """A whole experiment: machines, peers, genesis and services."""

    path: Path
    genesis: Path
    """Genesis file on the orchestrator's machine (copied to every machine)."""
    embedder: str
    """Embedding service address, reachable from the orchestrator."""
    daemon: DaemonOptions
    machines: Mapping[Machine, MachineSpec]
    peers: Sequence[PeerSpec]

    def peer(self, name: str) -> PeerSpec:
        """The peer called ``name``; KeyError if there is none."""
        for p in self.peers:
            if p.name == name:
                return p
        raise KeyError(name)

    def on(self, machine: Machine) -> list[PeerSpec]:
        """The peers on ``machine``, in declaration order."""
        return [p for p in self.peers if p.machine is machine]

    def listen_addr(self, peer: PeerSpec) -> str:
        """The multiaddr ``peer`` listens on."""
        host = self.machines[peer.machine].listen_host
        return f"/ip4/{host}/tcp/{peer.p2p_port}"

    def peer_dir(self, peer: PeerSpec) -> str:
        """The peer's directory on its machine (POSIX form on remote machines)."""
        spec = self.machines[peer.machine]
        if spec.ssh is None:
            return str(Path(spec.workdir) / peer.name)
        return str(PurePosixPath(spec.workdir) / peer.name)

    @classmethod
    def load(cls, path: Path) -> Topology:
        """Parse and validate a topology file."""
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        base = path.parent
        machines = {
            Machine(name): _machine(Machine(name), spec, base)
            for name, spec in raw["machines"].items()
        }
        bootstrap = set(raw.get("bootstrap", []))
        relays = set(raw.get("relays", []))
        peers: list[PeerSpec] = []
        for group in raw["groups"]:
            machine = Machine(group["machine"])
            for i in range(int(group["count"])):
                name = f"{group['prefix']}{i}"
                peers.append(
                    PeerSpec(
                        name=name,
                        machine=machine,
                        p2p_port=int(group["p2p_base"]) + i,
                        api_port=int(group["api_base"]) + i,
                        bootstrap=name in bootstrap,
                        relay_service=name in relays,
                        behind_firewall=bool(group.get("behind_firewall", False)),
                    )
                )
        topology = cls(
            path=path,
            genesis=(base / raw["genesis"]).resolve(),
            embedder=str(raw["embedder"]),
            daemon=DaemonOptions(**raw["daemon"]),
            machines=machines,
            peers=peers,
        )
        _validate(topology, bootstrap | relays)
        return topology


def _machine(machine: Machine, spec: Mapping[str, Any], base: Path) -> MachineSpec:
    ssh = spec.get("ssh")
    local = ssh is None

    def path(value: str) -> str:
        # Local paths may be relative to the topology file; remote ones are
        # taken verbatim.
        return str((base / value).resolve()) if local else value

    return MachineSpec(
        machine=machine,
        ssh=ssh,
        listen_host=str(spec["listen_host"]),
        workdir=path(spec["workdir"]),
        filenestd=path(spec["filenestd"]),
        kubo_api=str(spec["kubo_api"]),
        tunnel_offset=None if local else int(spec["tunnel_offset"]),
    )


def _validate(topology: Topology, named: set[str]) -> None:
    names = [p.name for p in topology.peers]
    if len(set(names)) != len(names):
        raise ValueError(f"{topology.path}: duplicate peer names")
    if unknown := named - set(names):
        raise ValueError(f"{topology.path}: unknown bootstrap/relay peers {sorted(unknown)}")
    if not any(p.bootstrap for p in topology.peers):
        raise ValueError(f"{topology.path}: no bootstrap peer")
    if any(p.behind_firewall for p in topology.peers) and not any(
        p.relay_service for p in topology.peers
    ):
        raise ValueError(f"{topology.path}: firewalled peers need relay peers")
    for p in topology.peers:
        if p.machine not in topology.machines:
            raise ValueError(f"{topology.path}: peer {p.name} on undeclared machine")
        if p.behind_firewall and (p.bootstrap or p.relay_service):
            raise ValueError(f"{topology.path}: firewalled peer {p.name} cannot serve others")
    ports: set[tuple[Machine, int]] = set()
    for p in topology.peers:
        for port in (p.p2p_port, p.api_port):
            if (p.machine, port) in ports:
                raise ValueError(f"{topology.path}: port {port} used twice on {p.machine}")
            ports.add((p.machine, port))

"""The process implementation of the Cluster protocol.

Every peer is one filenestd process. Peers on the orchestrator's own machine
(the one without ``ssh`` in the topology) are child processes of the
orchestrator. Peers on a remote machine are started, signalled and inspected
by ``harness/remote/peerctl.sh`` run over SSH, and their APIs, together with
that machine's Kubo API, are reached through one SSH tunnel per remote
machine. ``ProcessCluster`` decides what runs where and in which order; one
``MachineDriver`` per machine (``LocalDriver`` or ``RemoteDriver``) does the
process mechanics.

A peer's directory (``Topology.peer_dir``) holds ``identity.key`` (created by
filenestd on first start and kept across runs, so peer IDs are stable),
``peer.log`` (stdout and stderr of every incarnation, appended),
``trace.jsonl`` (``-trace`` output, when the topology enables tracing) and
``pid``; remote peers also have ``log.offset`` (see peerctl.sh). Remote
machines need ``install`` before their first run.
"""

from __future__ import annotations

import csv
import logging
import math
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any, Protocol, TypeVar
from urllib.parse import urlsplit

from filenest.sdk import ServiceError
from filenest.sdk.node import NodeClient

from fnharness.cluster import PeerInfo
from fnharness.topology import Machine, MachineSpec, PeerSpec, Topology

log = logging.getLogger(__name__)

PEERCTL = Path(__file__).resolve().parents[2] / "remote" / "peerctl.sh"
"""The remote control script; ``install`` puts it next to the binary."""

IDENTITY = "identity.key"
LOG = "peer.log"
TRACE = "trace.jsonl"
PID = "pid"
GENESIS = "genesis.json"
"""File name of the genesis copy in a remote machine's workdir."""

P2P_LINE = "p2p address: "
API_LINE = "api address: "

SSH_OPTIONS = (
    *("-o", "BatchMode=yes"),  # fail rather than prompt for anything
    *("-o", "ConnectTimeout=10"),
    # Notice a dead connection, and so end a tunnel, within 45 s.
    *("-o", "ServerAliveInterval=15"),
    *("-o", "ServerAliveCountMax=3"),
)
SSH_TIMEOUT = 30.0
"""Bound of an SSH command that inspects or signals processes."""
SSH_RETRIES = 3
"""Further attempts of an SSH command that failed to connect (ssh exit
status 255), e.g. when the orchestrator's network reset the connection."""
SSH_RETRY_PAUSE = 2.0
"""Seconds before the first retry; doubled before each further one."""
TUNNEL_RETRY_PAUSE = 2.0
"""Seconds between attempts to reopen an SSH tunnel that ended."""
TRANSFER_TIMEOUT = 600.0
"""Bound of an upload by ``install`` and of collecting logs and traces."""
READY_TIMEOUT = 60.0
"""Seconds a starting peer has to serve its API (filenestd gives up joining
the network after 30 s)."""
STOP_TIMEOUT = 10.0
"""Grace period of a graceful stop before the process is killed (filenestd
waits at most 5 s for in-flight API calls)."""
API_PROBE_TIMEOUT = 5.0
ALIVE_MAX_AGE = 1.0
"""Seconds for which ``ProcessCluster.alive`` reuses a remote machine's
answer about all its peers. Every SSH command costs a new connection (about
0.3 s on the lab network; Windows' OpenSSH has no connection sharing), so
asking about 35 peers one by one would take 10 s."""
FALLBACK_JOIN_PEERS = 3
"""Peers a restarting peer joins through when every bootstrap peer is down;
joining connects to all of them, and one live peer suffices."""
CLOCK_SAMPLES = 5
POLL_INTERVAL = 0.1

Runner = Callable[..., subprocess.CompletedProcess[bytes]]
"""``subprocess.run``, or a test double."""
Spawner = Callable[..., subprocess.Popen[bytes]]
"""``subprocess.Popen``, or a test double."""
Probe = Callable[[str, float], str]
"""Asks the API at an address, within a timeout, for its peer ID; raises
ServiceError while it does not answer."""

_T = TypeVar("_T")
_R = TypeVar("_R")

if sys.platform == "win32":
    # A process group of its own lets CTRL_BREAK_EVENT reach this peer alone.
    _OWN_GROUP: dict[str, Any] = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
else:
    _OWN_GROUP = {"start_new_session": True}


class PeerStartError(RuntimeError):
    """A peer did not come up: its process exited, it did not print its API
    address in time, or its API does not answer from the orchestrator."""


class RemoteError(RuntimeError):
    """An SSH command failed or timed out."""


@dataclass(frozen=True, slots=True)
class Launch:
    """A filenestd process to start."""

    peer: PeerSpec
    args: tuple[str, ...]
    """Arguments after the binary (see ``daemon_args``)."""


class MachineDriver(Protocol):
    """Process mechanics on one machine, for the topology's peers on it."""

    @property
    def genesis(self) -> str:
        """Path of the genesis file on this machine."""
        ...

    def clock_offset(self) -> float:
        """Seconds to add to this machine's wall clock to get the
        orchestrator's."""
        ...

    def prepare(self) -> None:
        """Stop processes an earlier run left behind (found through the pid
        files) and empty the peers' directories except identity keys."""
        ...

    def open(self) -> None:
        """Make the peers' APIs reachable at their orchestrator-side
        addresses."""
        ...

    def close(self) -> None:
        """Undo ``open``; idempotent."""
        ...

    def launch(self, launches: Sequence[Launch], timeout: float) -> dict[str, tuple[str, ...]]:
        """Start the processes and wait until each has printed its API
        address; return the p2p addresses each printed. Raises
        PeerStartError if one exits first or is not ready within
        ``timeout`` seconds."""
        ...

    def kill(self, name: str) -> None:
        """Kill the peer at once; no-op if it is not running."""
        ...

    def terminate_all(self, timeout: float) -> None:
        """Stop every peer gracefully, killing those still running after
        ``timeout`` seconds."""
        ...

    def liveness(self, max_age: float) -> dict[str, bool]:
        """Whether each peer's process runs, as known at most ``max_age``
        seconds ago."""
        ...

    def collect(self, dest: Path) -> None:
        """Copy each peer's log and trace to ``dest/logs/<name>.log`` and
        ``dest/traces/<name>.jsonl`` (both directories exist)."""
        ...


class ProcessCluster:
    """The peers of a topology as OS processes on its machines.

    ``start`` brings the network up in three steps: the first bootstrap peer
    founds it; the other bootstrap peers and the relay-service peers join
    through it; then every other peer, on all machines at once, joins
    through all bootstrap peers. A peer counts as started once it has
    printed its API address and answers GetStatus at the address the
    orchestrator uses (through the tunnel for a remote peer), which also
    yields its peer ID.

    ``drivers`` replaces the machine drivers and ``probe`` the GetStatus
    check, for tests.
    """

    def __init__(
        self,
        topology: Topology,
        *,
        drivers: Mapping[Machine, MachineDriver] | None = None,
        probe: Probe | None = None,
    ) -> None:
        self._topology = topology
        self._drivers: dict[Machine, MachineDriver] = (
            dict(drivers)
            if drivers is not None
            else {machine: _driver(topology, machine) for machine in topology.machines}
        )
        self._probe = probe or api_peer_id
        self._infos: dict[str, PeerInfo] = {}
        self._offsets: dict[Machine, float] = {}

    @property
    def topology(self) -> Topology:
        return self._topology

    def start(self) -> None:
        """Start every peer (see the class description); returns once all
        serve their API. Measures the machines' clock offsets first. If any
        step fails, stops whatever was started and re-raises."""
        began = time.monotonic()
        machines = list(self._drivers)
        try:
            offsets = _each(lambda m: self._drivers[m].clock_offset(), machines)
            self._offsets = dict(zip(machines, offsets, strict=True))
            _each(lambda m: self._drivers[m].prepare(), machines)
            for machine in machines:
                self._drivers[machine].open()
            self._infos.clear()
            peers = self._topology.peers
            first = next(p for p in peers if p.bootstrap)
            self._launch([first], bootstrap=[])
            serving = [p for p in peers if p is not first and (p.bootstrap or p.relay_service)]
            self._launch(serving, bootstrap=self._addresses([first]))
            rest = [p for p in peers if not (p.bootstrap or p.relay_service)]
            self._launch(rest, bootstrap=self._addresses(p for p in peers if p.bootstrap))
        except BaseException:
            self.stop()
            raise
        log.info("%d peers serving after %.1f s", len(peers), time.monotonic() - began)

    def stop(self) -> None:
        """Stop every peer gracefully (killing those that do not exit within
        STOP_TIMEOUT) and close the tunnels. Idempotent."""

        def stop_machine(machine: Machine) -> None:
            driver = self._drivers[machine]
            try:
                driver.terminate_all(STOP_TIMEOUT)
            finally:
                driver.close()

        _each(stop_machine, list(self._drivers))

    def crash(self, name: str) -> None:
        """Kill ``name`` at once: TerminateProcess or SIGKILL. No-op if it is
        not running."""
        log.info("crashing %s", name)
        self._drivers[self._topology.peer(name).machine].kill(name)

    def restart(self, name: str) -> None:
        """Start the stopped peer ``name`` again with its identity, ports and
        flags, joining through the live bootstrap peers or, if all are down,
        a few live directly reachable peers (``join_peers``); returns once
        its API serves. Raises RuntimeError if it is running."""
        live = self._liveness(max_age=0.0)
        if live[name]:
            raise RuntimeError(f"cannot restart {name}: it is running")
        via = join_peers(self._topology, name, live)
        if not via:
            log.warning("no other peer is live: %s starts a network of its own", name)
        log.info("restarting %s through %s", name, [p.name for p in via])
        self._launch([self._topology.peer(name)], bootstrap=self._addresses(via))

    def alive(self, name: str) -> bool:
        """Whether ``name``'s process runs; for a remote peer, as known at
        most ALIVE_MAX_AGE seconds ago (crash and restart update it at
        once)."""
        driver = self._drivers[self._topology.peer(name).machine]
        return driver.liveness(ALIVE_MAX_AGE)[name]

    def info(self, name: str) -> PeerInfo:
        """How to reach ``name``; KeyError if it never started."""
        return self._infos[name]

    def clock_offsets(self) -> Mapping[Machine, float]:
        """Per machine, seconds to add to its timestamps to express them in
        the orchestrator's clock, as measured by the last ``start``."""
        return dict(self._offsets)

    def collect(self, dest: Path) -> None:
        """Copy every peer's log and trace into ``dest/logs`` and
        ``dest/traces`` (see fnharness.records)."""
        (dest / "logs").mkdir(parents=True, exist_ok=True)
        (dest / "traces").mkdir(parents=True, exist_ok=True)
        _each(lambda m: self._drivers[m].collect(dest), list(self._drivers))

    def _launch(self, peers: Sequence[PeerSpec], bootstrap: Sequence[str]) -> None:
        """Start ``peers`` (all machines at once) joining through
        ``bootstrap`` and wait until each answers on its API."""
        if not peers:
            return
        relays = (
            self._addresses(p for p in self._topology.peers if p.relay_service)
            if any(p.behind_firewall for p in peers)
            else []
        )
        batches: dict[Machine, list[Launch]] = {}
        for peer in peers:
            genesis = self._drivers[peer.machine].genesis
            args = daemon_args(
                self._topology, peer, genesis=genesis, bootstrap=bootstrap, relays=relays
            )
            batches.setdefault(peer.machine, []).append(Launch(peer, tuple(args)))
        log.info("starting %s", " ".join(p.name for p in peers))
        printed: dict[str, tuple[str, ...]] = {}
        for result in _each(
            lambda m: self._drivers[m].launch(batches[m], READY_TIMEOUT), list(batches)
        ):
            printed.update(result)
        deadline = time.monotonic() + READY_TIMEOUT
        peer_ids = _each(lambda p: self._await_api(p, deadline), list(peers))
        for peer, peer_id in zip(peers, peer_ids, strict=True):
            self._infos[peer.name] = PeerInfo(
                name=peer.name,
                machine=peer.machine,
                peer_id=peer_id,
                api=self._api(peer),
                p2p_addrs=printed[peer.name],
            )

    def _await_api(self, peer: PeerSpec, deadline: float) -> str:
        """Probe ``peer``'s API until it answers; return its peer ID."""
        address = self._api(peer)
        while True:
            try:
                return self._probe(address, API_PROBE_TIMEOUT)
            except ServiceError as err:
                if time.monotonic() >= deadline:
                    raise PeerStartError(
                        f"{peer.name}: API at {address} does not answer: {err}"
                    ) from err
            time.sleep(POLL_INTERVAL)

    def _api(self, peer: PeerSpec) -> str:
        return f"127.0.0.1:{self._topology.machines[peer.machine].local_port(peer.api_port)}"

    def _addresses(self, peers: Iterable[PeerSpec]) -> list[str]:
        """The direct p2p addresses of started ``peers`` on their machine's
        listen host: what other peers dial to join or to reach a relay."""
        addresses: list[str] = []
        for peer in peers:
            host = self._topology.machines[peer.machine].listen_host
            printed = self._infos[peer.name].p2p_addrs
            direct = direct_addresses(printed, host)
            if not direct:
                raise PeerStartError(f"{peer.name} printed no address on {host}: {printed}")
            addresses.extend(direct)
        return addresses

    def _liveness(self, max_age: float) -> dict[str, bool]:
        live: dict[str, bool] = {}
        for driver in self._drivers.values():
            live.update(driver.liveness(max_age))
        return live


def daemon_args(
    topology: Topology,
    peer: PeerSpec,
    *,
    genesis: str,
    bootstrap: Sequence[str],
    relays: Sequence[str],
) -> list[str]:
    """filenestd's arguments for ``peer``.

    ``genesis`` is the genesis file's path on the peer's machine,
    ``bootstrap`` the addresses to join through (none founds a network) and
    ``relays`` the relay-service peers' addresses, used only by a firewalled
    peer, which needs at least one. Files live in the peer's directory; the
    API listens on loopback; the remaining options come from the topology.
    """
    options = topology.daemon
    args = [
        *("-genesis", genesis),
        *("-identity", _peer_file(topology, peer, IDENTITY)),
        *("-listen", topology.listen_addr(peer)),
        *("-api", f"127.0.0.1:{peer.api_port}"),
        *("-ack-timeout", options.ack_timeout),
        *("-root-publish-interval", options.root_publish_interval),
        *("-log-level", options.log_level),
    ]
    if options.trace:
        args += ["-trace", _peer_file(topology, peer, TRACE)]
    if peer.relay_service:
        args.append("-relay-service")
    if peer.behind_firewall:
        if not relays:
            raise ValueError(f"{peer.name} is behind a firewall but no relay address is known")
        for address in relays:
            args += ["-relay", address]
    for address in bootstrap:
        args += ["-bootstrap", address]
    return args


def parse_ready(text: str) -> tuple[str, ...] | None:
    """The p2p addresses printed by a filenestd incarnation whose output so
    far is ``text``, or None until it has printed its API address (which it
    does last, once the API accepts calls)."""
    addresses: list[str] = []
    serving = False
    for line in text.splitlines():
        if line.startswith(P2P_LINE):
            addresses.append(line.removeprefix(P2P_LINE).strip())
        elif line.startswith(API_LINE):
            serving = True
    return tuple(addresses) if serving else None


def direct_addresses(addresses: Iterable[str], host: str) -> list[str]:
    """The TCP addresses on ``host`` among a peer's printed ``addresses``:
    neither relayed (/p2p-circuit) nor on another interface."""
    prefix = f"/ip4/{host}/tcp/"
    return [a for a in addresses if a.startswith(prefix) and "/p2p-circuit" not in a]


def join_peers(topology: Topology, name: str, live: Mapping[str, bool]) -> list[PeerSpec]:
    """The peers a restarting peer ``name`` joins through: the live bootstrap
    peers; if none is live, the first FALLBACK_JOIN_PEERS live peers that are
    not behind a firewall (those cannot be dialled); none if no other peer
    is live, so that it starts a network of its own."""
    others = [p for p in topology.peers if p.name != name and live.get(p.name, False)]
    bootstrap = [p for p in others if p.bootstrap]
    if bootstrap:
        return bootstrap
    return [p for p in others if not p.behind_firewall][:FALLBACK_JOIN_PEERS]


def tunnel_forwards(spec: MachineSpec, peers: Iterable[PeerSpec]) -> list[tuple[int, str, int]]:
    """The forwards of a remote machine's tunnel as (orchestrator port, host,
    port) with host and port as seen on the remote machine: every peer's API
    port and the Kubo API port, each to that port + tunnel_offset on the
    orchestrator's loopback."""
    forwards = [(spec.local_port(p.api_port), "127.0.0.1", p.api_port) for p in peers]
    kubo = urlsplit(spec.kubo_api)
    if kubo.hostname is None or kubo.port is None:
        raise ValueError(f"kubo_api {spec.kubo_api} needs an explicit host and port")
    forwards.append((spec.local_port(kubo.port), kubo.hostname, kubo.port))
    return forwards


def tunnel_options(forwards: Iterable[tuple[int, str, int]]) -> list[str]:
    """ssh options for a tunnel that runs no command and exits if any
    forward cannot be set up, rather than running without it."""
    options = ["-N", "-o", "ExitOnForwardFailure=yes"]
    for local, host, port in forwards:
        options += ["-L", f"127.0.0.1:{local}:{host}:{port}"]
    return options


def api_peer_id(address: str, timeout: float) -> str:
    """The peer ID reported by GetStatus of the API at ``address``."""
    with NodeClient(address, timeout=timeout) as client:
        return client.status().peer_id


def install(topology: Topology, linux_binary: Path) -> None:
    """Prepare the remote machines of ``topology`` to run peers.

    On each, create the directories and upload ``linux_binary`` (to
    MachineSpec.filenestd), peerctl.sh (next to it) and the genesis file
    (into the workdir; ``ProcessCluster.start`` refreshes that copy too).
    Each file is written under a temporary name and renamed into place, so
    peers still running keep their binary.
    """
    for spec in topology.machines.values():
        if spec.ssh is None:
            continue
        ssh = Ssh(spec.ssh)
        uploads = [
            (linux_binary, spec.filenestd, "755"),
            (PEERCTL, _remote_peerctl(spec), "755"),
            (topology.genesis, _remote_genesis(spec), "644"),
        ]
        directories = sorted({str(PurePosixPath(remote).parent) for _, remote, _ in uploads})
        ssh.check(shlex.join(["mkdir", "-p", *directories]), timeout=SSH_TIMEOUT)
        for local, remote, mode in uploads:
            ssh.check(_upload(remote, mode), input=local.read_bytes(), timeout=TRANSFER_TIMEOUT)
            log.info("installed %s as %s:%s", local, spec.ssh, remote)


class Ssh:
    """Runs commands on one remote machine with key authentication (no
    prompts) and a bound on every call."""

    def __init__(
        self,
        destination: str,
        *,
        run: Runner = subprocess.run,
        popen: Spawner = subprocess.Popen,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.destination = destination
        self._run = run
        self._popen = popen
        self._sleep = sleep

    def argv(self, command: str | None, *, options: Sequence[str] = ()) -> list[str]:
        """The ssh command line running ``command``, a remote shell command
        line (none for a tunnel)."""
        argv = ["ssh", *SSH_OPTIONS, *options, self.destination]
        return argv if command is None else [*argv, command]

    def call(
        self,
        command: str,
        *,
        input: bytes = b"",
        stdout: IO[bytes] | None = None,
        timeout: float,
        retries: int = SSH_RETRIES,
    ) -> subprocess.CompletedProcess[bytes]:
        """Run ``command`` with ``input`` on its stdin, capturing its output
        (stdout into ``stdout`` if given); RemoteError on timeout.

        ssh exits with status 255 when the connection fails rather than the
        command; such a call is retried up to ``retries`` times with growing
        pauses. Only idempotent commands may be retried: the connection may
        have failed after the command ran."""
        pause = SSH_RETRY_PAUSE
        for attempt in range(retries + 1):
            try:
                result = self._run(
                    self.argv(command),
                    input=input,
                    stdout=subprocess.PIPE if stdout is None else stdout,
                    stderr=subprocess.PIPE,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired as err:
                raise RemoteError(
                    f"{self.destination}: timed out after {timeout:.0f} s: {command}"
                ) from err
            if result.returncode != 255 or attempt == retries:
                return result
            log.warning(
                "%s: ssh failed to connect (%s); retrying in %.0f s",
                self.destination,
                _text(result.stderr).strip()[:120],
                pause,
            )
            if stdout is not None:
                stdout.seek(0)
                stdout.truncate()
            self._sleep(pause)
            pause *= 2
        raise AssertionError("unreachable")

    def check(self, command: str, *, input: bytes = b"", timeout: float) -> str:
        """Run ``command`` and return its stdout; RemoteError unless it
        succeeds."""
        result = self.call(command, input=input, timeout=timeout)
        if result.returncode != 0:
            raise RemoteError(self.failure(command, result))
        return _text(result.stdout)

    def spawn(
        self, command: str | None, *, options: Sequence[str] = (), **streams: Any
    ) -> subprocess.Popen[bytes]:
        """Start ssh in the background; ``streams`` are Popen's stdin,
        stdout and stderr."""
        return self._popen(self.argv(command, options=options), **streams)

    def failure(self, command: str, result: subprocess.CompletedProcess[bytes]) -> str:
        """Describe a failed ``call``."""
        stderr = _text(result.stderr).strip()
        return f"{self.destination}: exit status {result.returncode}: {command}\n{stderr}"


class RemoteDriver:
    """Peers on a remote machine, controlled with peerctl.sh over SSH.

    Each operation is one SSH command, whatever the number of peers.
    ``liveness`` asks about every peer of the machine at once and reuses the
    answer for ``max_age`` seconds; kill, launch and stop update it.
    """

    def __init__(self, topology: Topology, machine: Machine, *, ssh: Ssh | None = None) -> None:
        spec = topology.machines[machine]
        if spec.ssh is None:
            raise ValueError(f"machine {machine} has no ssh destination")
        self._spec = spec
        self._ssh = ssh or Ssh(spec.ssh)
        self._peers = topology.on(machine)
        self._names = [p.name for p in self._peers]
        self._local_genesis = topology.genesis
        self._workdir = str(PurePosixPath(spec.workdir))
        self._lock = threading.Lock()
        self._live = dict.fromkeys(self._names, False)
        self._checked = -math.inf
        self._tunnel: subprocess.Popen[bytes] | None = None
        self._tunnel_errors: deque[str] = deque(maxlen=20)
        self._closing = False

    @property
    def genesis(self) -> str:
        return _remote_genesis(self._spec)

    def clock_offset(self) -> float:
        """Measured in one SSH session that answers each line it reads with
        the remote time: the midpoint of the fastest of CLOCK_SAMPLES round
        trips. One session per sample would make every round trip include
        the connection setup, before the remote clock is read."""
        proc = self._ssh.spawn(
            "while read -r _; do date +%s.%N; done",
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        watchdog = threading.Timer(SSH_TIMEOUT, proc.kill)
        watchdog.start()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            best = (math.inf, 0.0)
            for _ in range(CLOCK_SAMPLES):
                sent = time.time()
                proc.stdin.write(b"\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                received = time.time()
                if not line:
                    raise RemoteError(f"{self._ssh.destination}: clock probe ended")
                remote = float(_text(line))
                best = min(best, (received - sent, (sent + received) / 2 - remote))
            proc.stdin.close()
            proc.wait(timeout=SSH_TIMEOUT)
        except (OSError, RemoteError) as err:
            proc.kill()
            stderr = _text(proc.communicate()[1]).strip()
            raise RemoteError(f"{self._ssh.destination}: clock probe failed: {stderr}") from err
        finally:
            watchdog.cancel()
        round_trip, offset = best
        log.info(
            "%s: clock offset %+.4f s (round trip %.1f ms)",
            self._ssh.destination,
            offset,
            round_trip * 1000,
        )
        return offset

    def prepare(self) -> None:
        """Also refreshes the genesis copy, so that it is always the
        topology's (scenarios may use networks with different genesis)."""
        command = " && ".join(
            [
                shlex.join(["mkdir", "-p", self._workdir]),
                _upload(self.genesis, "644"),
                self._ctl("kill", *self._names),
                self._ctl("clean", *self._names),
            ]
        )
        out = self._ssh.check(command, input=self._local_genesis.read_bytes(), timeout=SSH_TIMEOUT)
        for word, name, _ in _records(out):
            if word == "killed":
                log.warning("%s: killed %s, left running by an earlier run", self._where, name)
        self._forget(alive=False)

    def open(self) -> None:
        """Open the SSH tunnel (``tunnel_forwards``) and return once ssh
        listens on every forwarded port. A tunnel that ends unexpectedly is
        reopened in the background until ``close``."""
        if self._tunnel is not None:
            return
        self._closing = False
        self._open_tunnel()

    def _open_tunnel(self) -> None:
        forwards = tunnel_forwards(self._spec, self._peers)
        if busy := [local for local, _, _ in forwards if _listening(local)]:
            raise RemoteError(
                f"orchestrator ports {busy} are in use: is an SSH tunnel of an earlier run "
                "still open?"
            )
        self._tunnel_errors.clear()
        proc = self._ssh.spawn(
            None,
            options=tunnel_options(forwards),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._tunnel = proc
        drain = threading.Thread(target=self._drain, args=(proc,), daemon=True)
        drain.start()
        # ssh binds the forwards in order, so the last one bound means all are.
        last = forwards[-1][0]
        deadline = time.monotonic() + SSH_TIMEOUT
        while not _listening(last):
            if proc.poll() is not None or time.monotonic() > deadline:
                self._stop_tunnel()
                drain.join(timeout=1)
                raise RemoteError(
                    f"SSH tunnel to {self._where} failed: {' | '.join(self._tunnel_errors)}"
                )
            time.sleep(POLL_INTERVAL)
        log.info("%s: tunnel open (%d forwards)", self._where, len(forwards))

    def close(self) -> None:
        self._closing = True
        self._stop_tunnel()

    def _stop_tunnel(self) -> None:
        proc, self._tunnel = self._tunnel, None
        if proc is None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def launch(self, launches: Sequence[Launch], timeout: float) -> dict[str, tuple[str, ...]]:
        """One SSH command: ``peerctl batch-start`` with one tab-separated
        line per peer on stdin, then ``peerctl wait-ready``."""
        lines = []
        for item in launches:
            fields = (item.peer.name, self._spec.filenestd, *item.args)
            if any("\t" in f or "\n" in f for f in fields):
                raise ValueError(f"{item.peer.name}: tab or newline in an argument: {fields}")
            lines.append("\t".join(fields) + "\n")
        names = [item.peer.name for item in launches]
        command = " && ".join(
            [self._ctl("batch-start"), self._ctl("wait-ready", str(math.ceil(timeout)), *names)]
        )
        # Not retried: peerctl refuses to start a peer that already runs,
        # and a reset connection may have started some.
        result = self._ssh.call(
            command, input="".join(lines).encode(), timeout=timeout + SSH_TIMEOUT, retries=0
        )
        addresses: dict[str, list[str]] = {name: [] for name in names}
        ready: set[str] = set()
        problems: list[str] = []
        with self._lock:
            for word, name, value in _records(_text(result.stdout)):
                if word == "started":
                    self._live[name] = True
                elif word == "p2p":
                    addresses[name].append(value)
                elif word == "ready":
                    ready.add(name)
                elif word == "failed":
                    self._live[name] = False
                    problems.append(f"{name} {value}; last log lines:")
                elif word == "log":
                    problems.append(f"  {name}| {value}")
        if result.returncode != 0 or ready != set(names):
            detail = "\n".join([*problems, _text(result.stderr).strip()])
            raise PeerStartError(f"{self._where}: peers did not start:\n{detail}")
        return {name: tuple(addresses[name]) for name in names}

    def kill(self, name: str) -> None:
        self._ssh.check(self._ctl("kill", name), timeout=SSH_TIMEOUT)
        with self._lock:
            self._live[name] = False

    def terminate_all(self, timeout: float) -> None:
        """``peerctl term``: SIGTERM, then SIGKILL after ``timeout``."""
        seconds = math.ceil(timeout)
        out = self._ssh.check(
            self._ctl("term", str(seconds), *self._names), timeout=timeout + SSH_TIMEOUT
        )
        if killed := [name for word, name, _ in _records(out) if word == "killed"]:
            log.warning("%s: %s did not stop within %d s", self._where, killed, seconds)
        self._forget(alive=False)

    def liveness(self, max_age: float) -> dict[str, bool]:
        with self._lock:
            if time.monotonic() - self._checked > max_age:
                out = self._ssh.check(self._ctl("alive", *self._names), timeout=SSH_TIMEOUT)
                self._live = {name: word == "alive" for word, name, _ in _records(out)}
                self._checked = time.monotonic()
            return dict(self._live)

    def collect(self, dest: Path) -> None:
        """One gzipped tar stream of every log and trace (``peerctl
        collect``), unpacked into the run directory layout."""
        command = self._ctl("collect", *self._names)
        with tempfile.TemporaryFile() as archive:
            result = self._ssh.call(command, stdout=archive, timeout=TRANSFER_TIMEOUT)
            if result.returncode != 0:
                raise RemoteError(self._ssh.failure(command, result))
            archive.seek(0)
            with tarfile.open(fileobj=archive, mode="r:gz") as tar:
                for member in tar:
                    name, _, file = member.name.partition("/")
                    source = tar.extractfile(member)
                    if name not in self._names or file not in (LOG, TRACE) or source is None:
                        continue
                    with source, _collected(dest, name, file).open("wb") as target:
                        shutil.copyfileobj(source, target)

    @property
    def _where(self) -> str:
        return self._ssh.destination

    def _ctl(self, *args: str) -> str:
        """The remote command line running peerctl.sh with ``args``."""
        return shlex.join([_remote_peerctl(self._spec), self._workdir, *args])

    def _forget(self, *, alive: bool) -> None:
        """Record that every peer is (not) running, as of now."""
        with self._lock:
            self._live = dict.fromkeys(self._names, alive)
            self._checked = time.monotonic()

    def _drain(self, proc: subprocess.Popen[bytes]) -> None:
        """Keep the tunnel's last stderr lines (they explain a failure) and
        report its end unless ``close`` ended it. A call to a crashed peer
        makes ssh log a refused channel, so lines are logged at debug."""
        assert proc.stderr is not None
        for raw in proc.stderr:
            line = _text(raw).strip()
            self._tunnel_errors.append(line)
            log.debug("tunnel %s: %s", self._where, line)
        if self._tunnel is proc:
            log.error("SSH tunnel to %s ended: %s", self._where, " | ".join(self._tunnel_errors))
            threading.Thread(target=self._reopen, args=(proc,), daemon=True).start()

    def _reopen(self, ended: subprocess.Popen[bytes]) -> None:
        """Reopen the tunnel after ``ended`` stopped, until it is open again
        or ``close`` is called: peers stay reachable through a network blip."""
        while not self._closing and self._tunnel is ended:
            time.sleep(TUNNEL_RETRY_PAUSE)
            if self._closing or self._tunnel is not ended:
                return
            self._tunnel = None
            try:
                self._open_tunnel()
            except RemoteError as err:
                log.warning("%s: tunnel not reopened yet: %s", self._where, err)
                self._tunnel = ended
            else:
                log.info("%s: tunnel reopened", self._where)
                return


class LocalDriver:
    """Peers as child processes of the orchestrator.

    On Windows each peer runs in a process group of its own
    (CREATE_NEW_PROCESS_GROUP), so CTRL_BREAK_EVENT can be sent to it alone;
    Go's runtime delivers CTRL_BREAK as os.Interrupt, so filenestd shuts
    down as on SIGINT (logs "shutting down", exits with status 0). Elsewhere
    each peer gets a session of its own and SIGTERM. Either way a Ctrl-C in
    the orchestrator's console does not reach the peers; the orchestrator
    stops them.

    ``popen`` and ``run`` replace subprocess.Popen and subprocess.run, for
    tests.
    """

    def __init__(
        self,
        topology: Topology,
        machine: Machine,
        *,
        popen: Spawner = subprocess.Popen,
        run: Runner = subprocess.run,
    ) -> None:
        self._binary = topology.machines[machine].filenestd
        self._dirs = {p.name: Path(topology.peer_dir(p)) for p in topology.on(machine)}
        self._genesis = str(topology.genesis)
        self._popen = popen
        self._run = run
        self._procs: dict[str, subprocess.Popen[bytes]] = {}

    @property
    def genesis(self) -> str:
        return self._genesis

    def clock_offset(self) -> float:
        return 0.0

    def prepare(self) -> None:
        for directory in self._dirs.values():
            self._stop_stale(directory)
            directory.mkdir(parents=True, exist_ok=True)
            for child in directory.iterdir():
                if child.name == IDENTITY:
                    continue
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()

    def open(self) -> None:
        """Nothing to do: the APIs listen on this machine's loopback."""

    def close(self) -> None:
        """Nothing to do (see ``open``)."""

    def launch(self, launches: Sequence[Launch], timeout: float) -> dict[str, tuple[str, ...]]:
        offsets: dict[str, int] = {}
        for item in launches:
            name = item.peer.name
            directory = self._dirs[name]
            directory.mkdir(parents=True, exist_ok=True)
            # Opening for append positions the file at its end, and the child
            # inherits that position: its output follows earlier incarnations'.
            with (directory / LOG).open("ab") as out:
                offsets[name] = out.tell()
                self._procs[name] = self._popen(
                    [self._binary, *item.args],
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    cwd=directory,
                    **_OWN_GROUP,
                )
            (directory / PID).write_text(f"{self._procs[name].pid}\n", encoding="ascii")
        return self._await_ready(offsets, timeout)

    def kill(self, name: str) -> None:
        """TerminateProcess on Windows, SIGKILL elsewhere."""
        proc = self._procs.get(name)
        if proc is None:
            return
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=STOP_TIMEOUT)
        (self._dirs[name] / PID).unlink(missing_ok=True)

    def terminate_all(self, timeout: float) -> None:
        running = [(name, proc) for name, proc in self._procs.items() if proc.poll() is None]
        for name, proc in running:
            try:
                _interrupt(proc)
            except OSError as err:  # e.g. no console to deliver CTRL_BREAK through
                log.warning("cannot interrupt %s (%s); killing it", name, err)
                proc.kill()
        deadline = time.monotonic() + timeout
        for name, proc in running:
            try:
                proc.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                log.warning("%s did not stop within %.0f s; killing it", name, timeout)
                proc.kill()
                proc.wait(timeout=STOP_TIMEOUT)
        for name in self._procs:
            (self._dirs[name] / PID).unlink(missing_ok=True)

    def liveness(self, max_age: float) -> dict[str, bool]:
        """Exact, whatever ``max_age``."""
        return {
            name: name in self._procs and self._procs[name].poll() is None for name in self._dirs
        }

    def collect(self, dest: Path) -> None:
        for name, directory in self._dirs.items():
            for file in (LOG, TRACE):
                if (directory / file).exists():
                    shutil.copyfile(directory / file, _collected(dest, name, file))

    def _await_ready(
        self, offsets: Mapping[str, int], timeout: float
    ) -> dict[str, tuple[str, ...]]:
        """Poll the logs, from each incarnation's offset, for the address
        lines."""
        deadline = time.monotonic() + timeout
        ready: dict[str, tuple[str, ...]] = {}
        while len(ready) < len(offsets):
            for name, offset in offsets.items():
                if name in ready:
                    continue
                text = _read_from(self._dirs[name] / LOG, offset)
                addresses = parse_ready(text)
                if addresses is not None:
                    ready[name] = addresses
                elif (status := self._procs[name].poll()) is not None:
                    raise PeerStartError(_failure(name, f"exited with status {status}", text))
                elif time.monotonic() > deadline:
                    raise PeerStartError(_failure(name, f"not ready after {timeout:.0f} s", text))
            if len(ready) < len(offsets):
                time.sleep(POLL_INTERVAL)
        return ready

    def _stop_stale(self, directory: Path) -> None:
        """Kill the process named by the pid file if it still runs filenestd
        (an earlier orchestrator died without stopping it)."""
        try:
            pid = int((directory / PID).read_text(encoding="ascii"))
        except (FileNotFoundError, ValueError):
            return
        if not _runs(pid, self._binary, self._run):
            return
        log.warning("killing filenestd (pid %d) left running in %s", pid, directory)
        _kill_pid(pid)
        deadline = time.monotonic() + STOP_TIMEOUT
        while _runs(pid, self._binary, self._run):
            if time.monotonic() > deadline:
                raise RuntimeError(f"process {pid} in {directory} did not exit")
            time.sleep(POLL_INTERVAL)


def _driver(topology: Topology, machine: Machine) -> MachineDriver:
    if topology.machines[machine].ssh is None:
        return LocalDriver(topology, machine)
    return RemoteDriver(topology, machine)


def _each(fn: Callable[[_T], _R], items: Sequence[_T]) -> list[_R]:
    """``[fn(x) for x in items]`` with the calls running concurrently (they
    mostly wait on SSH round trips and process start-up); raises the first
    failure once every call has finished."""
    if len(items) < 2:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=min(len(items), 16)) as pool:
        futures = [pool.submit(fn, x) for x in items]
    return [f.result() for f in futures]


def _peer_file(topology: Topology, peer: PeerSpec, file: str) -> str:
    """Path of ``file`` in the peer's directory, in its machine's form."""
    directory = topology.peer_dir(peer)
    if topology.machines[peer.machine].ssh is None:
        return str(Path(directory) / file)
    return str(PurePosixPath(directory) / file)


def _remote_peerctl(spec: MachineSpec) -> str:
    return str(PurePosixPath(spec.filenestd).with_name("peerctl.sh"))


def _remote_genesis(spec: MachineSpec) -> str:
    return str(PurePosixPath(spec.workdir) / GENESIS)


def _upload(path: str, mode: str) -> str:
    """Remote command line writing its stdin to ``path`` with ``mode``,
    through a temporary file renamed into place."""
    partial = shlex.quote(path + ".partial")
    return f"cat > {partial} && chmod {mode} {partial} && mv -f {partial} {shlex.quote(path)}"


def _records(text: str) -> list[tuple[str, str, str]]:
    """peerctl.sh output lines as (word, peer name, rest of the line)."""
    records = []
    for line in text.splitlines():
        word, _, rest = line.partition(" ")
        name, _, value = rest.partition(" ")
        records.append((word, name, value))
    return records


def _collected(dest: Path, name: str, file: str) -> Path:
    """Where ``collect`` puts peer ``name``'s ``file`` (LOG or TRACE)."""
    if file == LOG:
        return dest / "logs" / f"{name}.log"
    return dest / "traces" / f"{name}.jsonl"


def _read_from(path: Path, offset: int) -> str:
    with path.open("rb") as f:
        f.seek(offset)
        return _text(f.read())


def _failure(name: str, reason: str, log_text: str) -> str:
    tail = "\n".join(f"  {name}| {line}" for line in log_text.splitlines()[-20:])
    return f"{name} {reason}; last log lines:\n{tail}"


def _text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def _listening(port: int) -> bool:
    """Whether a socket is bound to the orchestrator's loopback ``port``.

    Tested by binding, not connecting: a refused connection takes 2 s on
    Windows. Elsewhere SO_REUSEADDR keeps connections in TIME_WAIT from
    counting; Windows ignores those anyway, and there the option would let
    the bind succeed on a port in use.
    """
    with socket.socket() as sock:
        if sys.platform != "win32":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


def _interrupt(proc: subprocess.Popen[bytes]) -> None:
    """Ask ``proc`` to shut down gracefully (see LocalDriver)."""
    if sys.platform == "win32":
        proc.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        proc.send_signal(signal.SIGTERM)


def _kill_pid(pid: int) -> None:
    if sys.platform == "win32":
        signal_number = signal.SIGTERM  # os.kill calls TerminateProcess for it
    else:
        signal_number = signal.SIGKILL
    os.kill(pid, signal_number)


def _runs(pid: int, binary: str, run: Runner) -> bool:
    """Whether process ``pid`` exists and runs an executable named like
    ``binary`` (a PID from an old pid file may have been reused)."""
    name = Path(binary).name
    if sys.platform == "win32":
        argv = ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"]
        out = _text(run(argv, capture_output=True, timeout=SSH_TIMEOUT).stdout)
        rows = csv.reader(out.splitlines())
        return any(
            len(row) > 1 and row[1] == str(pid) and row[0].lower() == name.lower() for row in rows
        )
    argv = ["ps", "-p", str(pid), "-o", "comm="]
    out = _text(run(argv, capture_output=True, timeout=SSH_TIMEOUT).stdout)
    return out.strip() == name[:15]  # ps shows at most 15 characters of it

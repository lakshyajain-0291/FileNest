"""Unit tests of fnharness.processes with processes, SSH and drivers faked."""

from __future__ import annotations

import io
import os
import socket
import subprocess
import sys
import tarfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from filenest.sdk import ServiceError

from fnharness import processes
from fnharness.processes import (
    SSH_RETRIES,
    Launch,
    LocalDriver,
    PeerStartError,
    ProcessCluster,
    RemoteDriver,
    RemoteError,
    Ssh,
    daemon_args,
    direct_addresses,
    join_peers,
    parse_ready,
    tunnel_forwards,
    tunnel_options,
)
from fnharness.topology import Machine, Topology

TOPOLOGY = """
genesis = "genesis.json"
embedder = "127.0.0.1:50051"
bootstrap = ["S0", "S1"]
relays = ["S0", "S2"]

[daemon]
ack_timeout = "2s"
root_publish_interval = "1s"
log_level = "info"
trace = {trace}

[machines.laptop]
listen_host = "127.0.0.1"
workdir = "var"
filenestd = "bin/filenestd.exe"
kubo_api = "http://127.0.0.1:5001"

[machines.server]
ssh = "user@server"
listen_host = "10.0.0.2"
workdir = "/srv/fn/peers"
filenestd = "/srv/fn/bin/filenestd"
kubo_api = "http://127.0.0.1:5001"
tunnel_offset = {offset}

[[groups]]
machine = "laptop"
prefix = "L"
count = 2
p2p_base = 4101
api_base = 7101
behind_firewall = true

[[groups]]
machine = "server"
prefix = "S"
count = 5
p2p_base = 4201
api_base = 7201
"""

CTL = "/srv/fn/bin/peerctl.sh /srv/fn/peers"
SERVER_NAMES = "S0 S1 S2 S3 S4"


def load(tmp_path: Path, *, trace: bool = True, offset: int = 10000) -> Topology:
    path = tmp_path / "lab.toml"
    path.write_text(TOPOLOGY.format(trace=str(trace).lower(), offset=offset), encoding="utf-8")
    (tmp_path / "genesis.json").write_text('{"genesis": 1}', encoding="utf-8")
    return Topology.load(path)


@pytest.fixture
def lab(tmp_path: Path) -> Topology:
    return load(tmp_path)


def addr(host: str, port: int, name: str) -> str:
    return f"/ip4/{host}/tcp/{port}/p2p/id-{name}"


# --- arguments and parsing ---------------------------------------------------


def test_daemon_args_of_founding_remote_peer(lab: Topology) -> None:
    args = daemon_args(
        lab, lab.peer("S0"), genesis="/srv/fn/peers/genesis.json", bootstrap=[], relays=["r"]
    )
    assert args == [
        *("-genesis", "/srv/fn/peers/genesis.json"),
        *("-identity", "/srv/fn/peers/S0/identity.key"),
        *("-listen", "/ip4/10.0.0.2/tcp/4201"),
        *("-api", "127.0.0.1:7201"),
        *("-ack-timeout", "2s"),
        *("-root-publish-interval", "1s"),
        *("-log-level", "info"),
        *("-trace", "/srv/fn/peers/S0/trace.jsonl"),
        "-relay-service",
    ]


def test_daemon_args_of_firewalled_local_peer(lab: Topology) -> None:
    peer = lab.peer("L1")
    args = daemon_args(lab, peer, genesis="g.json", bootstrap=["b0", "b1"], relays=["r0", "r1"])
    directory = Path(lab.peer_dir(peer))
    assert args[args.index("-identity") + 1] == str(directory / "identity.key")
    assert args[args.index("-trace") + 1] == str(directory / "trace.jsonl")
    assert args[args.index("-listen") + 1] == "/ip4/127.0.0.1/tcp/4102"
    assert args[-8:] == ["-relay", "r0", "-relay", "r1", "-bootstrap", "b0", "-bootstrap", "b1"]
    assert "-relay-service" not in args


def test_daemon_args_of_plain_peer_ignore_relays(tmp_path: Path) -> None:
    topology = load(tmp_path, trace=False)
    args = daemon_args(topology, topology.peer("S3"), genesis="g", bootstrap=["b"], relays=["r"])
    assert "-relay" not in args and "-relay-service" not in args and "-trace" not in args
    assert args[-2:] == ["-bootstrap", "b"]


def test_firewalled_peer_needs_relays(lab: Topology) -> None:
    with pytest.raises(ValueError, match="relay"):
        daemon_args(lab, lab.peer("L0"), genesis="g", bootstrap=["b"], relays=[])


def test_parse_ready() -> None:
    starting = "p2p address: /ip4/1.2.3.4/tcp/1/p2p/X\n"
    assert parse_ready(starting) is None
    text = (
        'time=2026-10-05T04:10:00 level=INFO msg="joined"\n'
        + starting
        + "p2p address: /ip4/1.2.3.4/tcp/1/p2p/R/p2p-circuit/p2p/X\r\n"
        + "api address: 127.0.0.1:7201\n"
        + 'time=2026-10-05T04:10:01 level=WARN msg="p2p address: not one"\n'
    )
    assert parse_ready(text) == (
        "/ip4/1.2.3.4/tcp/1/p2p/X",
        "/ip4/1.2.3.4/tcp/1/p2p/R/p2p-circuit/p2p/X",
    )
    assert parse_ready("") is None


def test_direct_addresses() -> None:
    printed = [
        "/ip4/10.0.0.2/tcp/4201/p2p/A",
        "/ip4/127.0.0.1/tcp/4201/p2p/A",
        "/ip4/10.0.0.2/tcp/4201/p2p/R/p2p-circuit/p2p/A",
        "/ip4/10.0.0.20/tcp/4201/p2p/A",
    ]
    assert direct_addresses(printed, "10.0.0.2") == ["/ip4/10.0.0.2/tcp/4201/p2p/A"]


def test_join_peers(lab: Topology) -> None:
    every = {p.name: True for p in lab.peers}

    def names(live: dict[str, bool], name: str = "S3") -> list[str]:
        return [p.name for p in join_peers(lab, name, live)]

    assert names(every) == ["S0", "S1"]
    assert names(every, "S0") == ["S1"]
    no_bootstrap = every | {"S0": False, "S1": False}
    # Firewalled laptop peers come first in the topology but cannot be dialled.
    assert names(no_bootstrap, "S1") == ["S2", "S3", "S4"]
    assert names(no_bootstrap | {"S2": False, "S4": False}) == []
    assert names({"L0": True}) == []


def test_tunnel_forwards_and_options(lab: Topology) -> None:
    forwards = tunnel_forwards(lab.machines[Machine.SERVER], lab.on(Machine.SERVER))
    assert forwards[0] == (17201, "127.0.0.1", 7201)
    assert forwards[-2:] == [(17205, "127.0.0.1", 7205), (15001, "127.0.0.1", 5001)]
    options = tunnel_options(forwards[:1])
    assert options == [
        "-N",
        "-o",
        "ExitOnForwardFailure=yes",
        "-L",
        "127.0.0.1:17201:127.0.0.1:7201",
    ]
    argv = Ssh("user@server").argv(None, options=options)
    assert argv[0] == "ssh" and argv[-1] == "user@server" and "BatchMode=yes" in argv


# --- ProcessCluster with fake drivers ------------------------------------------


class FakeDriver:
    """Records calls; launched peers print a direct and a foreign address."""

    def __init__(self, topology: Topology, machine: Machine, events: list[Any]) -> None:
        self.machine = machine
        self.host = topology.machines[machine].listen_host
        self.names = [p.name for p in topology.on(machine)]
        self.events = events
        self.live: dict[str, bool] = {}
        self.genesis = f"{machine}/genesis.json"
        self.fail_launch = False

    def clock_offset(self) -> float:
        return 0.0 if self.machine is Machine.LAPTOP else 1.5

    def prepare(self) -> None:
        self.events.append(("prepare", self.machine))

    def open(self) -> None:
        self.events.append(("open", self.machine))

    def close(self) -> None:
        self.events.append(("close", self.machine))

    def launch(self, launches: Sequence[Launch], timeout: float) -> dict[str, tuple[str, ...]]:
        self.events.append(("launch", self.machine, {i.peer.name: i.args for i in launches}))
        if self.fail_launch:
            raise PeerStartError("boom")
        for item in launches:
            self.live[item.peer.name] = True
        return {
            i.peer.name: (
                addr(self.host, i.peer.p2p_port, i.peer.name),
                addr("192.168.9.9", i.peer.p2p_port, i.peer.name),
            )
            for i in launches
        }

    def kill(self, name: str) -> None:
        self.live[name] = False

    def terminate_all(self, timeout: float) -> None:
        self.events.append(("terminate", self.machine))
        self.live.clear()

    def liveness(self, max_age: float) -> dict[str, bool]:
        return {name: self.live.get(name, False) for name in self.names}

    def collect(self, dest: Path) -> None:
        self.events.append(("collect", self.machine))


def fake_cluster(topology: Topology) -> tuple[ProcessCluster, dict[Machine, FakeDriver], list[Any]]:
    events: list[Any] = []
    drivers = {m: FakeDriver(topology, m, events) for m in topology.machines}
    cluster = ProcessCluster(topology, drivers=drivers, probe=lambda address, _: f"id@{address}")
    return cluster, drivers, events


def launches(events: list[Any]) -> list[dict[str, tuple[str, ...]]]:
    return [e[2] for e in events if e[0] == "launch"]


def values(args: Sequence[str], flag: str) -> list[str]:
    return [args[i + 1] for i, a in enumerate(args) if a == flag]


def test_start_order_and_addresses(lab: Topology) -> None:
    cluster, _, events = fake_cluster(lab)
    cluster.start()

    assert {e[:2] for e in events[:4]} == {
        ("prepare", Machine.LAPTOP),
        ("prepare", Machine.SERVER),
        ("open", Machine.LAPTOP),
        ("open", Machine.SERVER),
    }
    steps = launches(events)
    # Laptop and server batches of the last step run concurrently.
    assert len(steps) == 4 and [sorted(s) for s in steps[:2]] == [["S0"], ["S1", "S2"]]
    assert sorted(name for s in steps[2:] for name in s) == ["L0", "L1", "S3", "S4"]
    args = {name: a for s in steps for name, a in s.items()}

    s0, s1, s2 = (addr("10.0.0.2", 4201 + i, f"S{i}") for i in range(3))
    assert values(args["S0"], "-bootstrap") == []
    assert values(args["S1"], "-bootstrap") == [s0]
    assert values(args["S2"], "-bootstrap") == [s0]
    assert "-relay-service" in args["S2"] and "-relay-service" not in args["S1"]
    assert values(args["S3"], "-bootstrap") == [s0, s1]
    assert values(args["S3"], "-relay") == []
    assert values(args["L0"], "-bootstrap") == [s0, s1]
    assert values(args["L0"], "-relay") == [s0, s2]
    assert values(args["L0"], "-genesis") == ["laptop/genesis.json"]
    assert values(args["S4"], "-genesis") == ["server/genesis.json"]

    info = cluster.info("S3")
    assert (info.api, info.peer_id, info.machine) == (
        "127.0.0.1:17204",
        "id@127.0.0.1:17204",
        Machine.SERVER,
    )
    assert info.p2p_addrs[0] == addr("10.0.0.2", 4204, "S3")
    assert cluster.info("L1").api == "127.0.0.1:7102"
    assert cluster.clock_offsets() == {Machine.LAPTOP: 0.0, Machine.SERVER: 1.5}
    assert cluster.alive("S3") and cluster.alive("L0")


def test_failed_start_stops_everything(lab: Topology) -> None:
    cluster, drivers, events = fake_cluster(lab)
    drivers[Machine.LAPTOP].fail_launch = True
    with pytest.raises(PeerStartError):
        cluster.start()
    assert {e[:2] for e in events if e[0] in ("terminate", "close")} == {
        ("terminate", Machine.LAPTOP),
        ("terminate", Machine.SERVER),
        ("close", Machine.LAPTOP),
        ("close", Machine.SERVER),
    }


def test_stop_is_idempotent(lab: Topology) -> None:
    cluster, _, events = fake_cluster(lab)
    cluster.start()
    cluster.stop()
    cluster.stop()
    assert not any(cluster.alive(p.name) for p in lab.peers)
    assert sum(e[0] == "close" for e in events) == 4


def test_restart_joins_through_live_bootstrap_peers(lab: Topology) -> None:
    cluster, _, events = fake_cluster(lab)
    cluster.start()
    cluster.crash("S0")
    assert not cluster.alive("S0")
    cluster.restart("S0")
    args = launches(events)[-1]["S0"]
    assert values(args, "-bootstrap") == [addr("10.0.0.2", 4202, "S1")]
    assert "-relay-service" in args
    assert cluster.alive("S0")


def test_restart_falls_back_to_reachable_peers(lab: Topology) -> None:
    cluster, _, events = fake_cluster(lab)
    cluster.start()
    for name in ("S0", "S1", "L1"):
        cluster.crash(name)
    cluster.restart("L1")
    args = launches(events)[-1]["L1"]
    assert values(args, "-bootstrap") == [addr("10.0.0.2", 4203 + i, f"S{2 + i}") for i in range(3)]
    # Relay addresses stay those of every relay peer, as at the first start.
    assert values(args, "-relay") == [addr("10.0.0.2", 4201, "S0"), addr("10.0.0.2", 4203, "S2")]


def test_restart_alone_founds_a_network(lab: Topology) -> None:
    cluster, _, events = fake_cluster(lab)
    cluster.start()
    for p in lab.peers:
        cluster.crash(p.name)
    cluster.restart("S3")
    assert values(launches(events)[-1]["S3"], "-bootstrap") == []


def test_restart_of_running_peer_fails(lab: Topology) -> None:
    cluster, _, _ = fake_cluster(lab)
    cluster.start()
    with pytest.raises(RuntimeError, match="running"):
        cluster.restart("S4")


def test_start_waits_for_the_api(lab: Topology, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(processes, "POLL_INTERVAL", 0.0)
    failures = {"127.0.0.1:17203": 3}

    def probe(address: str, timeout: float) -> str:
        if failures.get(address, 0) > 0:
            failures[address] -= 1
            raise ServiceError("unavailable")
        return "id"

    events: list[Any] = []
    drivers = {m: FakeDriver(lab, m, events) for m in lab.machines}
    ProcessCluster(lab, drivers=drivers, probe=probe).start()
    assert failures["127.0.0.1:17203"] == 0

    monkeypatch.setattr(processes, "READY_TIMEOUT", 0.0)
    failures["127.0.0.1:17203"] = 1
    with pytest.raises(PeerStartError, match=r"S2: API at 127\.0\.0\.1:17203 does not answer"):
        ProcessCluster(lab, drivers=drivers, probe=probe).start()


def test_collect_creates_run_directories(lab: Topology, tmp_path: Path) -> None:
    cluster, _, events = fake_cluster(lab)
    cluster.collect(tmp_path / "run")
    assert (tmp_path / "run" / "logs").is_dir() and (tmp_path / "run" / "traces").is_dir()
    assert {e for e in events if e[0] == "collect"} == {
        ("collect", Machine.LAPTOP),
        ("collect", Machine.SERVER),
    }


# --- RemoteDriver with SSH faked --------------------------------------------------


class FakeRun:
    """Stands in for subprocess.run: records calls, replays responses."""

    def __init__(self, *responses: tuple[int, str, str]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        self.calls.append((argv, kwargs))
        code, out, err = self.responses.pop(0)
        data: bytes | None = out.encode("latin-1")
        if kwargs.get("stdout") not in (None, subprocess.PIPE):
            kwargs["stdout"].write(data)
            data = None
        return subprocess.CompletedProcess(argv, code, data, err.encode())

    def command(self, i: int = -1) -> str:
        return self.calls[i][0][-1]


def remote(topology: Topology, *responses: tuple[int, str, str]) -> tuple[RemoteDriver, FakeRun]:
    run = FakeRun(*responses)
    ssh = Ssh("user@server", run=run, sleep=lambda _: None)
    return RemoteDriver(topology, Machine.SERVER, ssh=ssh), run


def test_remote_prepare_uploads_genesis_and_cleans(lab: Topology) -> None:
    driver, run = remote(lab, (0, "dead S0\nkilled S1\n", ""))
    driver.prepare()
    argv, kwargs = run.calls[0]
    assert argv[:2] == ["ssh", "-o"] and argv[-2] == "user@server"
    assert run.command() == (
        "mkdir -p /srv/fn/peers"
        " && cat > /srv/fn/peers/genesis.json.partial"
        " && chmod 644 /srv/fn/peers/genesis.json.partial"
        " && mv -f /srv/fn/peers/genesis.json.partial /srv/fn/peers/genesis.json"
        f" && {CTL} kill {SERVER_NAMES} && {CTL} clean {SERVER_NAMES}"
    )
    assert kwargs["input"] == b'{"genesis": 1}'
    assert kwargs["timeout"] == processes.SSH_TIMEOUT


def test_remote_launch(lab: Topology) -> None:
    out = (
        "started S1 101\nstarted S3 102\n"
        "p2p S1 /ip4/10.0.0.2/tcp/4202/p2p/A\napi S1 127.0.0.1:7202\nready S1\n"
        "p2p S3 /ip4/10.0.0.2/tcp/4204/p2p/B\np2p S3 /ip4/x\napi S3 127.0.0.1:7204\nready S3\n"
    )
    driver, run = remote(lab, (0, "", ""), (0, out, ""))
    driver.prepare()
    items = [Launch(lab.peer("S1"), ("-a", "1")), Launch(lab.peer("S3"), ("-b", "x y"))]
    assert driver.launch(items, timeout=59.5) == {
        "S1": ("/ip4/10.0.0.2/tcp/4202/p2p/A",),
        "S3": ("/ip4/10.0.0.2/tcp/4204/p2p/B", "/ip4/x"),
    }
    assert run.command() == f"{CTL} batch-start && {CTL} wait-ready 60 S1 S3"
    assert run.calls[-1][1]["input"] == (
        b"S1\t/srv/fn/bin/filenestd\t-a\t1\nS3\t/srv/fn/bin/filenestd\t-b\tx y\n"
    )
    assert driver.liveness(max_age=60) == {n: n in ("S1", "S3") for n in SERVER_NAMES.split()}


def test_remote_launch_failure_reports_the_log(lab: Topology) -> None:
    out = "started S1 101\nfailed S1 exited\nlog S1 filenestd: read genesis: no such file\n"
    driver, _ = remote(lab, (0, "", ""), (1, out, ""))
    driver.prepare()
    with pytest.raises(PeerStartError, match=r"S1 exited(.|\n)*S1\| filenestd: read genesis"):
        driver.launch([Launch(lab.peer("S1"), ())], timeout=5)
    assert driver.liveness(max_age=60)["S1"] is False


def test_remote_launch_rejects_tabs(lab: Topology) -> None:
    driver, run = remote(lab)
    with pytest.raises(ValueError, match="tab"):
        driver.launch([Launch(lab.peer("S1"), ("a\tb",))], timeout=5)
    assert run.calls == []


def test_remote_liveness_is_batched_and_cached(lab: Topology) -> None:
    alive = "alive S0\ndead S1\nalive S2\nalive S3\nalive S4\n"
    driver, run = remote(lab, (0, alive, ""), (0, "killed S2\n", ""), (0, alive, ""))
    assert driver.liveness(max_age=60)["S0"] is True
    assert driver.liveness(max_age=60)["S1"] is False
    assert run.command(0) == f"{CTL} alive {SERVER_NAMES}"
    driver.kill("S2")
    assert run.command(1) == f"{CTL} kill S2"
    assert driver.liveness(max_age=60)["S2"] is False
    assert len(run.calls) == 2
    assert driver.liveness(max_age=0)["S2"] is True
    assert len(run.calls) == 3


def test_remote_terminate_all(lab: Topology) -> None:
    driver, run = remote(lab, (0, "stopped S0\nkilled S1\ndead S2\n", ""))
    driver.terminate_all(9.2)
    assert run.command() == f"{CTL} term 10 {SERVER_NAMES}"
    assert run.calls[0][1]["timeout"] == pytest.approx(9.2 + processes.SSH_TIMEOUT)
    assert not any(driver.liveness(max_age=60).values())


def test_remote_command_failure(lab: Topology) -> None:
    denied = (255, "", "Permission denied (publickey).")
    driver, run = remote(lab, *[denied] * (SSH_RETRIES + 1))
    with pytest.raises(RemoteError, match="Permission denied"):
        driver.kill("S0")
    assert len(run.calls) == SSH_RETRIES + 1


def test_remote_command_retried_after_connection_reset(lab: Topology) -> None:
    reset = (255, "", "Connection reset by 192.0.2.10 port 22")
    driver, run = remote(lab, reset, (0, "", ""))
    driver.kill("S0")
    assert len(run.calls) == 2 and run.command(0) == run.command(1)


def test_remote_launch_not_retried(lab: Topology) -> None:
    driver, run = remote(lab, (255, "", "Connection reset by 192.0.2.10 port 22"))
    with pytest.raises(PeerStartError):
        driver.launch([Launch(lab.peer("S4"), ())], timeout=5)
    assert len(run.calls) == 1


def test_remote_collect(lab: Topology, tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in [
            ("S0/peer.log", b"log0"),
            ("S0/trace.jsonl", b"{}"),
            ("S1/peer.log", b"log1"),
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    driver, run = remote(lab, (0, buffer.getvalue().decode("latin-1"), ""))
    dest = tmp_path / "run"
    (dest / "logs").mkdir(parents=True)
    (dest / "traces").mkdir()
    driver.collect(dest)
    assert run.command() == f"{CTL} collect {SERVER_NAMES}"
    assert (dest / "logs" / "S0.log").read_bytes() == b"log0"
    assert (dest / "logs" / "S1.log").read_bytes() == b"log1"
    assert (dest / "traces" / "S0.jsonl").read_bytes() == b"{}"
    assert sorted(p.name for p in dest.rglob("*") if p.is_file()) == [
        "S0.jsonl",
        "S0.log",
        "S1.log",
    ]


class FakeSsh:
    """A background ssh process; once spawned, it listens on ``port``."""

    def __init__(self, port: int | None, status: int | None, stderr: bytes = b"") -> None:
        self.port = port
        self.socket: socket.socket | None = None
        self.status = status
        read, self._write = os.pipe()
        self.stderr = os.fdopen(read, "rb")
        os.write(self._write, stderr)
        if status is not None:
            os.close(self._write)

    def spawned(self) -> FakeSsh:
        if self.port is not None:
            self.socket = socket.socket()
            self.socket.bind(("127.0.0.1", self.port))
            self.socket.listen()
        return self

    def poll(self) -> int | None:
        return self.status

    def terminate(self) -> None:
        if self.socket is not None:
            self.socket.close()
        if self.status is None:
            os.close(self._write)
        self.status = 1

    def kill(self) -> None:
        self.terminate()

    def wait(self, timeout: float | None = None) -> int | None:
        return self.status


def tunnel_driver(tmp_path: Path, proc: Any) -> tuple[RemoteDriver, list[list[str]]]:
    topology = load(tmp_path, offset=31000)
    spawned: list[list[str]] = []

    def popen(argv: list[str], **_: Any) -> Any:
        spawned.append(argv)
        return proc.spawned()

    return RemoteDriver(topology, Machine.SERVER, ssh=Ssh("user@server", popen=popen)), spawned


def test_tunnel_open_waits_until_ssh_listens(tmp_path: Path) -> None:
    proc = FakeSsh(port=36001, status=None)  # the Kubo forward, 5001 + 31000, comes last
    driver, spawned = tunnel_driver(tmp_path, proc)
    driver.open()
    assert "ExitOnForwardFailure=yes" in spawned[0]
    assert "127.0.0.1:38201:127.0.0.1:7201" in spawned[0]
    driver.close()
    driver.close()
    assert proc.status == 1


def test_tunnel_failure_is_reported(tmp_path: Path) -> None:
    proc = FakeSsh(
        port=None, status=255, stderr=b"bind [127.0.0.1]:38201: Address already in use\n"
    )
    driver, _ = tunnel_driver(tmp_path, proc)
    with pytest.raises(RemoteError, match="Address already in use"):
        driver.open()


def test_tunnel_refuses_ports_in_use(tmp_path: Path) -> None:
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 38203))
        busy.listen()
        driver, spawned = tunnel_driver(tmp_path, None)
        with pytest.raises(RemoteError, match=r"\[38203\] are in use"):
            driver.open()
    assert spawned == []


class FakeClock:
    """ssh answering each line with the remote time, 100 s ahead."""

    def __init__(self) -> None:
        self.stdin = io.BytesIO()
        self.stderr = io.BytesIO()
        self.returncode = 0

    @property
    def stdout(self) -> FakeClock:
        return self

    def readline(self) -> bytes:
        time.sleep(0.001)
        return f"{time.time() + 100:.9f}\n".encode()

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        pass


def test_clock_offset(lab: Topology) -> None:
    spawned: list[list[str]] = []

    def popen(argv: list[str], **_: Any) -> Any:
        spawned.append(argv)
        return FakeClock()

    driver = RemoteDriver(lab, Machine.SERVER, ssh=Ssh("user@server", popen=popen))
    assert driver.clock_offset() == pytest.approx(-100, abs=0.05)
    assert spawned[0][-1] == "while read -r _; do date +%s.%N; done"


# --- LocalDriver with processes faked ----------------------------------------------


class FakeProcess:
    """A child process that writes ``output`` to its stdout at once."""

    def __init__(self, output: bytes, status: int | None, graceful: bool) -> None:
        self.output = output
        self.returncode = status
        self.graceful = graceful
        self.signals: list[int] = []
        self.pid = 4242

    def start(self, argv: list[str], **kwargs: Any) -> FakeProcess:
        self.argv = argv
        self.kwargs = kwargs
        kwargs["stdout"].write(self.output)
        kwargs["stdout"].flush()
        return self

    def poll(self) -> int | None:
        return self.returncode

    def kill(self) -> None:
        self.returncode = -9

    def send_signal(self, signal_number: int) -> None:
        self.signals.append(signal_number)
        if self.graceful:
            self.returncode = 0

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            raise subprocess.TimeoutExpired("filenestd", timeout or 0)
        return self.returncode


LOCAL_TOPOLOGY = """
genesis = "genesis.json"
embedder = "127.0.0.1:50051"
bootstrap = ["L0"]

[daemon]
ack_timeout = "1s"
root_publish_interval = "500ms"
log_level = "info"
trace = true

[machines.laptop]
listen_host = "127.0.0.1"
workdir = "var"
filenestd = "bin/filenestd.exe"
kubo_api = "http://127.0.0.1:5001"

[[groups]]
machine = "laptop"
prefix = "L"
count = 2
p2p_base = 4101
api_base = 7101
"""


def no_processes(argv: list[str], **_: Any) -> subprocess.CompletedProcess[bytes]:
    """subprocess.run of tasklist or ps finding no such process."""
    return subprocess.CompletedProcess(argv, 0, b"", b"")


def local(
    tmp_path: Path, *procs: FakeProcess, run: processes.Runner = no_processes
) -> tuple[LocalDriver, Topology]:
    path = tmp_path / "local.toml"
    path.write_text(LOCAL_TOPOLOGY, encoding="utf-8")
    (tmp_path / "genesis.json").write_text("{}", encoding="utf-8")
    topology = Topology.load(path)
    pending = list(procs)

    def popen(argv: list[str], **kwargs: Any) -> Any:
        return pending.pop(0).start(argv, **kwargs)

    return LocalDriver(topology, Machine.LAPTOP, popen=popen, run=run), topology


READY = b"p2p address: /ip4/127.0.0.1/tcp/4101/p2p/A\napi address: 127.0.0.1:7101\n"


def test_local_launch(tmp_path: Path) -> None:
    proc = FakeProcess(READY, None, graceful=True)
    driver, topology = local(tmp_path, proc)
    item = Launch(topology.peer("L0"), ("-x", "1"))
    assert driver.launch([item], timeout=5) == {"L0": ("/ip4/127.0.0.1/tcp/4101/p2p/A",)}
    directory = tmp_path / "var" / "L0"
    assert proc.argv == [str(tmp_path / "bin" / "filenestd.exe"), "-x", "1"]
    assert proc.kwargs["cwd"] == directory
    if sys.platform == "win32":
        assert proc.kwargs["creationflags"] == subprocess.CREATE_NEW_PROCESS_GROUP
    assert (directory / "pid").read_text() == "4242\n"
    assert driver.liveness(0) == {"L0": True, "L1": False}


def test_local_launch_reads_only_the_new_incarnation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(processes, "POLL_INTERVAL", 0.0)
    driver, topology = local(tmp_path, FakeProcess(b"filenestd: bad flag\n", 2, graceful=True))
    directory = tmp_path / "var" / "L0"
    directory.mkdir(parents=True)
    (directory / "peer.log").write_bytes(READY)
    with pytest.raises(PeerStartError, match=r"L0 exited with status 2(.|\n)*L0\| filenestd: bad"):
        driver.launch([Launch(topology.peer("L0"), ())], timeout=5)
    assert (directory / "peer.log").read_bytes() == READY + b"filenestd: bad flag\n"


def test_local_launch_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(processes, "POLL_INTERVAL", 0.0)
    driver, topology = local(tmp_path, FakeProcess(b"p2p address: x\n", None, graceful=True))
    with pytest.raises(PeerStartError, match="not ready after 0 s"):
        driver.launch([Launch(topology.peer("L0"), ())], timeout=0.01)


def test_local_prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(processes, "POLL_INTERVAL", 0.0)
    killed: list[int] = []
    monkeypatch.setattr(processes, "_kill_pid", killed.append)
    driver, _ = local(tmp_path)
    for name in ("L0", "L1"):
        directory = tmp_path / "var" / name
        (directory / "sub").mkdir(parents=True)
        for file in ("identity.key", "peer.log", "trace.jsonl"):
            (directory / file).write_text(file)
    (tmp_path / "var" / "L1" / "pid").write_text("777\n")
    driver.prepare()  # pid 777 does not run filenestd: nothing is killed
    assert killed == []
    for name in ("L0", "L1"):
        assert [p.name for p in (tmp_path / "var" / name).iterdir()] == ["identity.key"]


@pytest.mark.skipif(sys.platform != "win32", reason="tasklist output")
def test_local_prepare_kills_stale_filenestd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(processes, "POLL_INTERVAL", 0.0)
    killed: list[int] = []
    monkeypatch.setattr(processes, "_kill_pid", killed.append)
    row = '"filenestd.exe","777","Console","1","10,000 K"\r\n'
    answers = iter([row, row, ""])  # running, still running, gone

    def tasklist(argv: list[str], **_: Any) -> subprocess.CompletedProcess[bytes]:
        assert argv[:3] == ["tasklist", "/FI", "PID eq 777"]
        return subprocess.CompletedProcess(argv, 0, next(answers).encode(), b"")

    driver, _ = local(tmp_path, run=tasklist)
    directory = tmp_path / "var" / "L1"
    directory.mkdir(parents=True)
    (directory / "pid").write_text("777\n")
    driver.prepare()
    assert killed == [777]
    assert list(directory.iterdir()) == []


def test_local_kill_and_terminate(tmp_path: Path) -> None:
    graceful = FakeProcess(READY, None, graceful=True)
    stubborn = FakeProcess(READY.replace(b"4101", b"4102"), None, graceful=False)
    driver, topology = local(tmp_path, graceful, stubborn)
    driver.launch([Launch(p, ()) for p in topology.peers], timeout=5)
    driver.kill("L1")
    assert stubborn.returncode == -9 and stubborn.signals == []
    driver.kill("L1")  # already dead: no-op
    stubborn.returncode = None
    driver.terminate_all(0.01)
    expected = processes.signal.CTRL_BREAK_EVENT if sys.platform == "win32" else 15
    assert graceful.signals == [expected] and graceful.returncode == 0
    assert stubborn.signals == [expected] and stubborn.returncode == -9
    assert not any(driver.liveness(0).values())
    assert not (tmp_path / "var" / "L0" / "pid").exists()


def test_local_collect(tmp_path: Path) -> None:
    driver, _ = local(tmp_path)
    directory = tmp_path / "var" / "L0"
    directory.mkdir(parents=True)
    (directory / "peer.log").write_text("log")
    (directory / "trace.jsonl").write_text("{}")
    dest = tmp_path / "run"
    (dest / "logs").mkdir(parents=True)
    (dest / "traces").mkdir()
    driver.collect(dest)
    assert (dest / "logs" / "L0.log").read_text() == "log"
    assert (dest / "traces" / "L0.jsonl").read_text() == "{}"
    assert not (dest / "logs" / "L1.log").exists()

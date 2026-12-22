"""ProcessCluster against real filenestd processes.

``test_local_cluster`` runs when bin/filenestd(.exe) exists (build it with
``go build -o ../bin/filenestd.exe ./cmd/filenestd`` in node/).
``test_remote_cluster`` runs three peers on the lab server and only when
FNHARNESS_REMOTE=1; FNHARNESS_SSH (default user@192.0.2.10) and
FNHARNESS_REMOTE_ROOT (default /home/user/filenest/harness/smoke) choose the
server and the directory it may use. It cross-compiles filenestd with Go.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from filenest.bootstrap import build_genesis, genesis_json
from filenest.sdk import ServiceError
from filenest.sdk.node import NodeClient

from fnharness import processes
from fnharness.processes import ProcessCluster, install
from fnharness.topology import Machine, Topology

REPO = Path(__file__).resolve().parents[2]
BINARY = REPO / "bin" / ("filenestd.exe" if sys.platform == "win32" else "filenestd")
DIMENSION = 32
CLUSTERS = 8


def unit(rows: npt.NDArray[np.float64]) -> npt.NDArray[np.float32]:
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def clustered(rng: np.random.Generator, centers: npt.NDArray[np.float64], n: int) -> Any:
    picks = centers[rng.integers(len(centers), size=n)]
    return unit(picks + 0.04 * rng.standard_normal(picks.shape))


def write_genesis(path: Path, rng: np.random.Generator) -> npt.NDArray[np.float64]:
    """A synthetic genesis over clustered vectors; returns the cluster centers."""
    centers = unit(rng.standard_normal((CLUSTERS, DIMENSION))).astype(np.float64)
    genesis = build_genesis(
        clustered(rng, centers, 300),
        k=CLUSTERS // 2,
        eta=0.95,
        beta0=math.radians(20),
        max_depth=2,
        replication=2,
        model="synthetic-harness",
    )
    path.write_text(genesis_json(genesis), encoding="utf-8")
    return centers


def toml_value(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    return json.dumps(str(value))  # a TOML basic string


def write_topology(path: Path, raw: Mapping[str, Any]) -> Topology:
    """Write a topology (the parsed-TOML shape of harness/topologies) and load it."""
    lines = [f"{k} = {toml_value(v)}" for k, v in raw.items() if not isinstance(v, dict | list)]
    lines += [f"{k} = {toml_value(v)}" for k in ("bootstrap", "relays") if (v := raw.get(k))]
    lines += ["[daemon]", *(f"{k} = {toml_value(v)}" for k, v in raw["daemon"].items())]
    for name, machine in raw["machines"].items():
        lines += [f"[machines.{name}]", *(f"{k} = {toml_value(v)}" for k, v in machine.items())]
    for group in raw["groups"]:
        lines += ["[[groups]]", *(f"{k} = {toml_value(v)}" for k, v in group.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Topology.load(path)


def wait_for(what: str, predicate: Callable[[], bool], timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out waiting for {what}")
        time.sleep(0.2)


def incarnations(log: Path) -> int:
    return log.read_text(errors="replace").count("api address: ")


@pytest.mark.skipif(not BINARY.exists(), reason=f"{BINARY} is not built")
def test_local_cluster(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    centers = write_genesis(tmp_path / "genesis.json", rng)
    raw = tomllib.loads((REPO / "harness" / "topologies" / "local.toml").read_text("utf-8"))
    raw["genesis"] = str(tmp_path / "genesis.json")
    raw["machines"]["laptop"].update(workdir=str(tmp_path / "peers"), filenestd=str(BINARY))
    for group in raw["groups"]:  # clear of the ports of a real run of local.toml
        group["p2p_base"] += 50
        group["api_base"] += 50
    topology = write_topology(tmp_path / "local.toml", raw)
    names = [p.name for p in topology.peers]
    victim = names[3]

    cluster = ProcessCluster(topology)
    cluster.start()
    try:
        clients = {n: NodeClient(cluster.info(n).api, timeout=10) for n in names}
        for name, client in clients.items():
            assert client.status().peer_id == cluster.info(name).peer_id
        wait_for(
            "every peer to see another",
            lambda: all(c.status().connected_peers >= 1 for c in clients.values()),
        )

        peer_id = cluster.info(victim).peer_id
        cluster.crash(victim)
        assert not cluster.alive(victim)
        with pytest.raises(ServiceError):
            clients[victim].status()
        cluster.restart(victim)
        assert cluster.alive(victim)
        assert cluster.info(victim).peer_id == peer_id
        assert clients[victim].status().peer_id == peer_id

        vectors = clustered(rng, centers, 40)
        for i, vector in enumerate(vectors):
            clients[names[i % len(names)]].index(f"cid-{i}", vector)
        time.sleep(1.5)  # depth-1 vectors reach every peer by gossip
        for i in range(0, len(vectors), 7):
            answer = clients[names[(i + 1) % len(names)]].search(vectors[i], threshold=0.999)
            assert answer.complete
            assert f"cid-{i}" in {m.cid for m in answer.matches}

        run = tmp_path / "run"
        cluster.collect(run)
        for name in names:
            assert (run / "logs" / f"{name}.log").stat().st_size > 0
            assert (run / "traces" / f"{name}.jsonl").exists()
        assert incarnations(run / "logs" / f"{victim}.log") == 2
        for client in clients.values():
            client.close()
    finally:
        cluster.stop()
    assert not any(cluster.alive(n) for n in names)
    cluster.stop()
    # CTRL_BREAK (SIGTERM elsewhere) made every peer shut down gracefully.
    for peer in topology.peers:
        log = Path(topology.peer_dir(peer)) / "peer.log"
        assert 'msg="shutting down"' in log.read_text(errors="replace"), peer.name


REMOTE = os.environ.get("FNHARNESS_REMOTE") == "1"
SSH = os.environ.get("FNHARNESS_SSH", "user@192.0.2.10")
REMOTE_ROOT = os.environ.get("FNHARNESS_REMOTE_ROOT", "/home/user/filenest/harness/smoke")


@pytest.mark.skipif(not REMOTE, reason="opt-in: set FNHARNESS_REMOTE=1 to use the lab server")
def test_remote_cluster(tmp_path: Path) -> None:
    linux_binary = REPO / "bin" / "filenestd-linux"
    subprocess.run(
        ["go", "build", "-o", str(linux_binary), "./cmd/filenestd"],
        cwd=REPO / "node",
        env={**os.environ, "GOOS": "linux", "GOARCH": "amd64", "CGO_ENABLED": "0"},
        check=True,
    )
    write_genesis(tmp_path / "genesis.json", np.random.default_rng(5))
    lab = tomllib.loads((REPO / "harness" / "topologies" / "lab.example.toml").read_text("utf-8"))
    server = lab["machines"]["server"] | {
        "ssh": SSH,
        "listen_host": SSH.rpartition("@")[2],
        "workdir": f"{REMOTE_ROOT}/peers",
        "filenestd": f"{REMOTE_ROOT}/bin/filenestd",
        "tunnel_offset": 11000,  # clear of a real lab run's tunnel
    }
    raw = {
        "genesis": str(tmp_path / "genesis.json"),
        "embedder": lab["embedder"],
        "bootstrap": ["S0"],
        "relays": ["S0"],
        "daemon": lab["daemon"],
        "machines": {"server": server},
        "groups": [
            {"machine": "server", "prefix": "S", "count": 3, "p2p_base": 4291, "api_base": 7291}
        ],
    }
    topology = write_topology(tmp_path / "smoke.toml", raw)
    spec = topology.machines[Machine.SERVER]
    names = [p.name for p in topology.peers]

    install(topology, linux_binary)
    cluster = ProcessCluster(topology)
    cluster.start()
    try:
        assert abs(cluster.clock_offsets()[Machine.SERVER]) < 5
        for name in names:
            assert cluster.info(name).api == f"127.0.0.1:{11000 + 7291 + names.index(name)}"
            with NodeClient(cluster.info(name).api, timeout=10) as client:
                assert client.status().peer_id == cluster.info(name).peer_id
        peer_id = cluster.info("S2").peer_id
        cluster.crash("S2")
        assert not cluster.alive("S2")
        cluster.restart("S2")
        assert cluster.alive("S2") and cluster.info("S2").peer_id == peer_id
        with NodeClient(cluster.info("S2").api, timeout=10) as client:
            wait_for("S2 to rejoin", lambda: client.status().connected_peers >= 1)
        run = tmp_path / "run"
        cluster.collect(run)
        assert incarnations(run / "logs" / "S2.log") == 2
        assert incarnations(run / "logs" / "S0.log") == 1
        assert (run / "traces" / "S0.jsonl").exists()
    finally:
        cluster.stop()
    assert not any(cluster.alive(n) for n in names)
    assert not processes._listening(spec.local_port(7291)), "tunnel still open"
    # Nothing of ours runs on the server any more ([/] keeps pgrep's own
    # command line from matching).
    left = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", SSH, f"pgrep -af '[/]{REMOTE_ROOT[1:]}/'"],
        capture_output=True,
        timeout=30,
    )
    assert left.returncode == 1, left.stdout

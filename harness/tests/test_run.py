"""The fnharness command line, with fnharness.processes replaced by fakes."""

from __future__ import annotations

import functools
import re
import sys
import types
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

import fnharness.run as cli
from fnharness.records import RunReader
from fnharness.scenarios import DESCRIPTIONS, Workload
from fnharness.topology import Topology
from fnharness.workload import DATA_DIR, Connectors

TOPOLOGY = """
genesis = "genesis.json"
embedder = "embedder:50051"
bootstrap = ["S0"]
relays = ["S0"]

[daemon]
ack_timeout = "1s"
root_publish_interval = "1s"
log_level = "info"
trace = true

[machines.laptop]
listen_host = "127.0.0.1"
workdir = "var"
filenestd = "filenestd.exe"
kubo_api = "http://127.0.0.1:5001"

[machines.server]
ssh = "user@server"
listen_host = "10.0.0.2"
workdir = "/srv/peers"
filenestd = "/srv/filenestd"
kubo_api = "http://127.0.0.1:5001"
tunnel_offset = 10000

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
count = 3
p2p_base = 4201
api_base = 7201
"""


@pytest.fixture
def topology_file(tmp_path: Path) -> Path:
    (tmp_path / "genesis.json").write_text("{}", encoding="utf-8")
    path = tmp_path / "lab.toml"
    path.write_text(TOPOLOGY, encoding="utf-8")
    return path


@pytest.fixture
def processes(monkeypatch, make):
    """A fake fnharness.processes: ProcessCluster builds the fakes of the
    topology it is given; install records its arguments."""
    state: dict[str, object] = {}

    def process_cluster(topology: Topology):
        state["fakes"] = make.fakes(topology)
        return state["fakes"].cluster

    def install(topology: Topology, linux_binary: Path) -> None:
        state["install"] = (topology, linux_binary)

    module = types.SimpleNamespace(ProcessCluster=process_cluster, install=install)
    monkeypatch.setitem(sys.modules, "fnharness.processes", module)
    monkeypatch.setattr(
        cli, "Workload", functools.partial(Workload, settle_s=0.0, status_interval_s=0.02)
    )
    return state


@pytest.fixture
def connectors(processes) -> Connectors:
    """Connectors reaching the fakes the fake ProcessCluster creates."""
    return Connectors(
        node=lambda address: processes["fakes"].network.node(address),
        status=lambda address: processes["fakes"].network.node(address),
        embedder=lambda address: processes["fakes"].embedder,
        store=lambda url: processes["fakes"].ipfs.store(url),
    )


def test_run_parses_defaults():
    args = cli.build_parser().parse_args(
        ["run", "--topology", "t.toml", "--scenario", "S2", "--seed", "7"]
    )
    assert (args.topology, args.scenario, args.seed, args.genesis) == (
        Path("t.toml"),
        "S2",
        7,
        None,
    )
    assert (args.runs_dir, args.docs, args.queries, args.workers) == (Path("runs"), 1000, 200, 8)
    assert (args.topic_threshold, args.probe_threshold, args.data) == (0.4, 0.6, DATA_DIR)


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--topology", "t", "--scenario", "S9", "--seed", "1"],
        ["run", "--topology", "t", "--scenario", "S0"],
        ["run", "--topology", "t", "--scenario", "S0", "--seed", "1", "--docs", "0"],
        ["run", "--topology", "t", "--scenario", "S0", "--seed", "1", "--queries", "-1"],
        ["deploy", "--topology", "t"],
        [],
    ],
)
def test_usage_errors_exit_with_status_2(argv, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.build_parser().parse_args(argv)
    assert exit_info.value.code == 2


def test_run_ids_name_the_utc_start_scenario_and_seed():
    start = datetime(2026, 10, 5, 17, 3, 4, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    assert cli.run_id("S2", 7, start) == "20261005-113304-S2-s7"
    assert cli.run_id("S0", 0, datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)) == "20260102-030405-S0-s0"


def test_list_prints_every_scenario(capsys):
    assert cli.main(["list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == list(DESCRIPTIONS)


def test_run_executes_a_scenario_and_prints_its_directory(
    tmp_path, topology_file, corpus, processes, connectors, capsys
):
    status = cli.main(
        [
            "run",
            "--topology", str(topology_file),
            "--scenario", "S0",
            "--seed", "7",
            "--runs-dir", str(tmp_path / "runs"),
            "--docs", "6",
            "--queries", "3",
            "--workers", "2",
            "--topic-threshold", "0.3",
            "--data", str(corpus),
        ],
        connectors,
    )  # fmt: skip

    assert status == 0
    directory = Path(capsys.readouterr().out.strip())
    assert directory.parent == tmp_path / "runs"
    assert re.fullmatch(r"\d{8}-\d{6}-S0-s7", directory.name)
    manifest = RunReader(directory).manifest()
    assert (manifest.run_id, manifest.scenario, manifest.seed) == (directory.name, "S0", 7)
    assert (manifest.parameters["documents"], manifest.parameters["queries"]) == (6, 63)
    assert (manifest.parameters["topic_threshold"], manifest.parameters["workers"]) == (0.3, 2)
    assert manifest.parameters["genesis_file"] == str((tmp_path / "genesis.json").resolve())
    assert processes["fakes"].cluster.stopped


def test_genesis_override_replaces_the_topologys_genesis(
    tmp_path, topology_file, corpus, processes, connectors, capsys
):
    kr1 = tmp_path / "genesis-kr1.json"
    kr1.write_text("{}", encoding="utf-8")
    argv = ["run", "--topology", str(topology_file), "--scenario", "S0", "--seed", "1"]
    argv += ["--runs-dir", str(tmp_path / "runs"), "--docs", "3", "--queries", "2"]
    argv += ["--data", str(corpus)]

    assert cli.main([*argv, "--genesis", str(tmp_path / "absent.json")], connectors) == 2
    assert "absent.json not found" in capsys.readouterr().err
    assert cli.main([*argv, "--genesis", str(kr1)], connectors) == 0
    assert processes["fakes"].topology.genesis == kr1.resolve()


def test_run_refuses_an_existing_run_directory(
    tmp_path, topology_file, corpus, processes, connectors, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "run_id", lambda scenario, seed, now: "fixed")
    (tmp_path / "runs" / "fixed").mkdir(parents=True)
    argv = ["run", "--topology", str(topology_file), "--scenario", "S0", "--seed", "1"]
    argv += ["--runs-dir", str(tmp_path / "runs"), "--data", str(corpus), "--docs", "1"]
    argv += ["--queries", "1"]
    assert cli.main(argv, connectors) == 2
    assert "exists" in capsys.readouterr().err
    assert "fakes" not in processes


def test_deploy_installs_with_the_loaded_topology(topology_file, processes):
    assert cli.main(["deploy", "--topology", str(topology_file), "--linux-binary", "bin/fd"]) == 0
    topology, binary = processes["install"]
    assert topology.path == topology_file and binary == Path("bin/fd")
    assert [p.name for p in topology.peers] == ["L0", "L1", "S0", "S1", "S2"]

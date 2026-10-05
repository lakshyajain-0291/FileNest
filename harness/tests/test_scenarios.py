"""Scenario wiring end to end over the fakes: every scenario writes a run
directory that RunReader reads back completely."""

from __future__ import annotations

import dataclasses
from collections import Counter

import pytest

from fnharness.faults import infrastructure
from fnharness.records import FaultRecord, OpRecord, PhaseRecord, RunReader, StatusRecord
from fnharness.scenarios import (
    DESCRIPTIONS,
    IngestFaults,
    QueryFaults,
    Workload,
    build,
    run_scenario,
)
from fnharness.topology import Machine
from fnharness.workload import load_dataset

FAST = Workload(workers=3, settle_s=0.0, gets=5, search_timeout_s=1.0, status_interval_s=0.02)


def quick(scenario):
    """The scenario with its fault window shrunk to a fraction of a second."""
    if not isinstance(scenario, QueryFaults | IngestFaults):
        return scenario
    plan = dataclasses.replace(
        scenario.plan,
        start_after_s=0.0,
        duration_s=0.2,
        rate_per_min=900.0,
        downtime_s=None if scenario.plan.downtime_s is None else (0.01, 0.03),
    )
    if isinstance(scenario, QueryFaults):
        return dataclasses.replace(scenario, plan=plan, tail_s=0.05)
    return dataclasses.replace(scenario, plan=plan)


@pytest.fixture
def run(tmp_path, make, corpus, topic_queries):
    """Run a scenario on fresh fakes, optionally adjusted by ``prepare``;
    returns (reader, manifest, fakes, scenario)."""

    def execute(name, seed=7, scenario=None, prepare=None, probes=6):
        fakes = make.fakes(make.topology(tmp_path))
        if prepare is not None:
            prepare(fakes)
        scenario = scenario or quick(build(name, fakes.topology, seed))
        directory = tmp_path / "runs" / f"{len(list(tmp_path.glob('runs/*'))):02d}-{name}"
        manifest = run_scenario(
            scenario,
            cluster=fakes.cluster,
            directory=directory,
            run_id=directory.name,
            seed=seed,
            dataset=load_dataset(corpus, topic_queries, docs=12, probes=probes),
            workload=FAST,
            connectors=fakes.connectors,
        )
        return RunReader(directory), manifest, fakes, scenario

    return execute


def ops(reader, op=None):
    return [r for r in reader.records(OpRecord) if op is None or r.op == op]


def within(reader, name, records):
    """The records started during phase ``name``."""
    marks = [r for r in reader.records(PhaseRecord) if r.phase == name]
    start = next(r.t for r in marks if r.event == "start")
    end = next(r.t for r in marks if r.event == "end")
    return [r for r in records if start <= r.t <= end]


@pytest.mark.parametrize("name", sorted(DESCRIPTIONS))
def test_every_scenario_writes_a_complete_run_directory(run, name):
    reader, manifest, fakes, _ = run(name)

    assert reader.manifest() == manifest
    assert (manifest.scenario, manifest.seed, manifest.description) == (
        name,
        7,
        DESCRIPTIONS[name],
    )
    assert [(p.name, p.machine, p.peer_id) for p in manifest.peers][:2] == [
        ("L0", "laptop", "id-L0"),
        ("L1", "laptop", "id-L1"),
    ]
    assert manifest.clock_offsets == {"laptop": 0.25, "server": 0.25}
    assert manifest.started < manifest.finished
    parameters = manifest.parameters
    assert (parameters["D"], parameters["k_r"], parameters["roots"]) == (3, 3, 4)
    assert (parameters["topic_threshold"], parameters["probe_threshold"]) == (0.4, 0.6)
    assert (parameters["documents"], parameters["queries"]) == (12, 12)
    assert "error" not in parameters

    phases = list(reader.records(PhaseRecord))
    assert (phases[0].phase, phases[0].event) == ("startup", "start")
    assert Counter(p.phase for p in phases if p.event == "start") == Counter(
        p.phase for p in phases if p.event == "end"
    )
    index = ops(reader, "index")
    assert len(index) == 12 and all(r.ok and r.status == "indexed" for r in index)
    searches = [r for r in ops(reader, "search") if r.ok]
    assert searches and all(r.recall == 1.0 and r.precision == 1.0 for r in searches)
    statuses = list(reader.records(StatusRecord))
    assert {s.peer for s in statuses} == {p.name for p in fakes.topology.peers}
    assert reader.log_path("S3").exists() and reader.trace_path("L2").exists()
    assert fakes.cluster.stopped and fakes.cluster.actions[0] == ("start", "")
    assert all(client.closed for client in fakes.network.clients)


def test_s0_fetches_results_across_machines(run):
    reader, *_ = run("S0")
    gets = ops(reader, "get")
    assert 0 < len(gets) <= FAST.gets and all(g.ok for g in gets)
    assert list(reader.records(FaultRecord)) == []


def test_s1_readds_are_duplicates_from_other_origins(run):
    reader, manifest, fakes, _ = run("S1")
    first = {r.cid: r.peer for r in ops(reader, "index")}
    dedup = ops(reader, "dedup")
    assert manifest.parameters["readds"] == 200
    assert len(dedup) == 12 and all(r.ok and r.status == "duplicate" for r in dedup)
    assert all(r.peer != first[r.cid] for r in dedup)
    assert all(len(origins) == 2 for origins in fakes.network.origins.values())


@pytest.mark.parametrize("name", ["S2", "S7"])
def test_crash_stop_scenarios_run_queries_throughout_the_fault_plan(run, name):
    reader, manifest, fakes, scenario = run(name)
    faults = list(reader.records(FaultRecord))
    planned = [(e.peer, e.action) for e in scenario.plan.schedule()]
    assert [(f.peer, f.action) for f in faults] == planned[: len(faults)]
    assert all(f.action == "crash" for f in faults) and len(faults) <= 2
    assert not {f.peer for f in faults} & infrastructure(fakes.topology)
    searches = within(reader, "queries", ops(reader, "search"))
    assert len(searches) > 12
    assert manifest.parameters["faults"]["max_down"] == 2
    if faults:
        assert max(r.peers_down for r in searches) == len(faults)


def test_s3_injects_faults_during_ingestion(run):
    reader, manifest, _, scenario = run("S3")
    phases = [(p.phase, p.event) for p in reader.records(PhaseRecord)]
    assert phases.index(("faults", "start")) < phases.index(("ingest", "start"))
    assert phases.index(("ingest", "end")) < phases.index(("faults", "end"))
    assert manifest.parameters["faults"]["rate_per_min"] == 900.0
    planned = [(e.peer, e.action) for e in scenario.plan.schedule()]
    faults = [(f.peer, f.action) for f in reader.records(FaultRecord)]
    assert faults == planned[: len(faults)]


def test_s4_restarts_crashed_peers(run):
    reader, _, _, scenario = run("S4")
    assert scenario.plan.downtime_s == (0.01, 0.03)
    faults = list(reader.records(FaultRecord))
    planned = [(e.peer, e.action) for e in scenario.plan.schedule()]
    assert [(f.peer, f.action) for f in faults] == planned[: len(faults)]
    assert any(f.action == "restart" for f in faults)
    assert all(f.downtime_s is not None for f in faults if f.action == "crash")


def test_s5_loses_a_machine_then_the_bootstrap_peers(run):
    reader, manifest, *_ = run("S5")
    joiner = manifest.parameters["joiner"]
    assert joiner in {"S2", "S3", "S4"}
    assert [(f.action, f.peer) for f in reader.records(FaultRecord)] == [
        ("crash", "L0"),
        ("crash", "L1"),
        ("crash", "L2"),
        ("restart", "L0"),
        ("restart", "L1"),
        ("restart", "L2"),
        ("crash", "S0"),
        ("crash", "S1"),
        ("crash", joiner),
        ("restart", joiner),
        ("restart", "S0"),
        ("restart", "S1"),
    ]
    searches = ops(reader, "search")
    laptop_down = within(reader, "queries-laptop-down", searches)
    assert laptop_down and all(r.peer.startswith("S") and r.peers_down == 3 for r in laptop_down)
    bootstrap_down = within(reader, "queries-bootstrap-down", searches)
    assert bootstrap_down and not {r.peer for r in bootstrap_down} & {"S0", "S1"}
    assert {r.peer for r in within(reader, "queries-joiner", searches)} == {joiner}
    assert within(reader, "queries-after", searches)


def test_s5_skips_the_joiner_queries_when_it_does_not_come_back(run):
    _, manifest, *_ = run("S5")
    joiner = manifest.parameters["joiner"]

    reader, *_ = run("S5", prepare=lambda fakes: fakes.cluster.failing_restarts.add(joiner))

    assert not any(p.phase == "queries-joiner" for p in reader.records(PhaseRecord))
    restarts = [f.peer for f in reader.records(FaultRecord) if f.action == "restart"]
    assert joiner not in restarts and {"S0", "S1"} <= set(restarts)
    assert within(reader, "queries-after", ops(reader, "search"))


def test_s6_runs_exact_and_calibrated_queries_per_kind(run):
    reader, manifest, fakes, _ = run("S6")
    calibration = manifest.parameters["calibration"]
    results = calibration["results"]
    assert [(r["kind"], r["target"]) for r in results] == [
        (kind, target) for kind in ("topic", "probe") for target in (0.9, 0.95, 0.99)
    ]
    assert all(len(r["shrink"]) == 3 for r in results)
    validation = calibration["validation_topic"] + calibration["validation_probe"]
    assert len(calibration["validation_topic"]) == 2 and len(calibration["validation_probe"]) == 2
    searches = ops(reader, "search")
    prefixes = Counter(r.query.split(":", 1)[0] for r in searches)
    assert prefixes == {"exact": 8, "rho=0.9": 8, "rho=0.95": 8, "rho=0.99": 8}
    assert not {r.query.split(":", 1)[1] for r in searches} & set(validation)
    shrinks = {s["shrink"] for s in fakes.network.searches}
    assert (1.0, 1.0, 1.0) in shrinks and (0.0, 0.0, 0.0) in shrinks


def test_same_seed_reproduces_origins_and_query_peers(run):
    first, *_ = run("S0", seed=11)
    second, *_ = run("S0", seed=11)
    other, *_ = run("S0", seed=12)

    def choices(reader):
        return sorted((r.cid or r.query, r.op, r.peer) for r in ops(reader) if r.op != "get")

    assert choices(first) == choices(second)
    assert choices(first) != choices(other)


def test_a_failing_scenario_still_records_collects_and_stops(run, make, tmp_path):
    fakes = make.fakes(make.topology(tmp_path))
    broken = dataclasses.replace(build("S1", fakes.topology, 7), readds=-1)
    with pytest.raises(ValueError):
        run("S1", scenario=broken)
    directory = max(tmp_path.glob("runs/*"))
    reader = RunReader(directory)
    manifest = reader.manifest()
    assert manifest.parameters["error"].startswith("ValueError: ")
    assert manifest.peers[0].peer_id == "id-L0"
    assert reader.log_path("L0").exists()
    phases = [(p.phase, p.event) for p in reader.records(PhaseRecord)]
    assert phases[-1] == ("settle", "end")


def test_a_cluster_that_fails_to_start_is_stopped_and_recorded(
    tmp_path, make, corpus, topic_queries
):
    fakes = make.fakes(make.topology(tmp_path))

    def refuse() -> None:
        raise RuntimeError("S0 did not serve")

    fakes.cluster.start = refuse
    directory = tmp_path / "failed"
    with pytest.raises(RuntimeError):
        run_scenario(
            build("S0", fakes.topology, 1),
            cluster=fakes.cluster,
            directory=directory,
            run_id="failed",
            seed=1,
            dataset=load_dataset(corpus, topic_queries, docs=0, probes=0),
            workload=FAST,
            connectors=fakes.connectors,
        )
    manifest = RunReader(directory).manifest()
    assert manifest.parameters["error"] == "RuntimeError: S0 did not serve"
    assert {p.peer_id for p in manifest.peers} == {""} and manifest.clock_offsets == {}
    assert fakes.cluster.stopped and fakes.cluster.collected == directory


def test_build_uses_the_experiment_parameters(topology):
    s2, s7 = build("S2", topology, 3), build("S7", topology, 3)
    assert s2.plan == s7.plan and s2.plan.seed == 3
    assert (s2.plan.max_down, s2.plan.downtime_s, s2.plan.rate_per_min) == (2, None, 1.0)
    assert s2.plan.protected == infrastructure(topology)
    s3, s4 = build("S3", topology, 3), build("S4", topology, 3)
    assert (s3.plan.start_after_s, s3.plan.duration_s, s3.plan.downtime_s) == (10.0, 60.0, None)
    assert (s4.plan.downtime_s, s4.tail_s) == ((10.0, 60.0), 90.0)
    assert build("S5", topology, 3).machine is Machine.LAPTOP
    assert all(build(name, topology, 3).name == name for name in DESCRIPTIONS)
    with pytest.raises(ValueError):
        build("S9", topology, 3)


def laptop_only(fakes):
    """Restrict the fake cluster to the laptop peers, L0 being bootstrap."""
    topology = fakes.cluster.topology
    first, *rest = topology.on(Machine.LAPTOP)
    fakes.cluster.topology = dataclasses.replace(
        topology,
        machines={Machine.LAPTOP: topology.machines[Machine.LAPTOP]},
        peers=[dataclasses.replace(first, bootstrap=True, behind_firewall=False), *rest],
    )


def no_ordinary_peer(fakes):
    """Make every server peer a relay, so only firewalled peers are ordinary."""
    topology = fakes.cluster.topology
    fakes.cluster.topology = dataclasses.replace(
        topology,
        peers=[
            dataclasses.replace(p, relay_service=p.machine is Machine.SERVER)
            for p in topology.peers
        ],
    )


@pytest.mark.parametrize(
    ("prepare", "message"),
    [
        (laptop_only, "S5 needs peers on laptop and on another"),
        (no_ordinary_peer, "S5 needs a peer"),
    ],
)
def test_s5_rejects_topologies_it_cannot_run_on(run, prepare, message):
    with pytest.raises(ValueError, match=message):
        run("S5", prepare=prepare)


def test_s6_needs_two_queries_of_each_kind(run):
    with pytest.raises(ValueError, match="at least 2 queries of each kind"):
        run("S6", probes=1)

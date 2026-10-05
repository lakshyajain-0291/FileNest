"""Fault plans (deterministic, bounded schedules) and the fault injector."""

from __future__ import annotations

import dataclasses
import threading
import time

import pytest

from fnharness.faults import FaultInjector, FaultPlan, infrastructure, peers_on
from fnharness.metrics import SystemClock
from fnharness.records import FaultRecord, RunReader
from fnharness.topology import Machine

PEERS = tuple(f"P{i}" for i in range(10))


def plan(**overrides: object) -> FaultPlan:
    base = FaultPlan(
        seed=7,
        start_after_s=30.0,
        duration_s=600.0,
        rate_per_min=6.0,
        max_down=2,
        downtime_s=(10.0, 60.0),
        targets=PEERS,
        protected=frozenset({"P0", "P1"}),
    )
    return dataclasses.replace(base, **overrides)


def wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def test_same_seed_gives_same_schedule_and_other_seeds_differ():
    assert plan().schedule() == plan().schedule()
    assert plan().schedule() != plan(seed=8).schedule()


@pytest.mark.parametrize("downtime", [(10.0, 60.0), None])
def test_schedule_never_exceeds_max_down_and_spares_protected_peers(downtime):
    p = plan(rate_per_min=30.0, downtime_s=downtime)
    down: set[str] = set()
    for event in p.schedule():
        assert event.peer in p.eligible
        if event.action == "crash":
            assert p.start_after_s <= event.at_s < p.start_after_s + p.duration_s
            assert event.peer not in down
            down.add(event.peer)
        else:
            down.remove(event.peer)
        assert len(down) <= p.max_down
    assert {"P0", "P1"}.isdisjoint(e.peer for e in p.schedule())


def test_crash_stop_crashes_at_most_max_down_peers_and_never_restarts():
    events = plan(rate_per_min=30.0, downtime_s=None).schedule()
    assert [e.action for e in events] == ["crash", "crash"]
    assert all(e.downtime_s is None for e in events)
    assert len({e.peer for e in events}) == 2


def test_crash_restart_schedules_each_restart_after_its_downtime():
    events = plan().schedule()
    crashes = [e for e in events if e.action == "crash"]
    restarts = [e for e in events if e.action == "restart"]
    assert len(crashes) == len(restarts) > 3
    for crash in crashes:
        assert crash.downtime_s is not None and 10.0 <= crash.downtime_s <= 60.0
        assert any(
            r.peer == crash.peer and r.at_s == pytest.approx(crash.at_s + crash.downtime_s)
            for r in restarts
        )
    assert [e.at_s for e in events] == sorted(e.at_s for e in events)


@pytest.mark.parametrize(
    "overrides",
    [{"rate_per_min": 0.0}, {"max_down": 0}, {"targets": ("P0", "P1")}, {"duration_s": 0.0}],
)
def test_plans_that_cannot_crash_anything_have_empty_schedules(overrides):
    assert plan(**overrides).schedule() == ()


@pytest.mark.parametrize(
    "overrides",
    [
        {"rate_per_min": -1.0},
        {"max_down": -1},
        {"start_after_s": -1.0},
        {"downtime_s": (5.0, 1.0)},
        {"targets": ("P2", "P2")},
    ],
)
def test_invalid_plans_are_rejected(overrides):
    with pytest.raises(ValueError):
        plan(**overrides)


def test_describe_is_json_ready():
    described = plan().describe()
    assert described["downtime_s"] == [10.0, 60.0]
    assert described["protected"] == ["P0", "P1"]
    assert described["targets"] == list(PEERS)


def test_helpers_select_peers_by_machine_and_infrastructure(topology):
    assert peers_on(topology, Machine.LAPTOP) == ("L0", "L1", "L2")
    assert peers_on(topology) == tuple(p.name for p in topology.peers)
    assert infrastructure(topology) == frozenset({"S0", "S1"})


def test_injector_executes_the_schedule_and_records_every_action(make, writer, clock):
    cluster = make.cluster(make.topology(writer.directory))
    cluster.start()
    names = tuple(p.name for p in cluster.topology.peers)
    p = plan(targets=names, protected=frozenset(), rate_per_min=3.0, duration_s=300.0)
    injector = FaultInjector(cluster, p, writer, clock)
    origin = clock.t
    injector.start()
    wait_until(lambda: len(cluster.actions) == 1 + len(injector.schedule))
    injector.stop()

    assert cluster.actions[1:] == [(e.action, e.peer) for e in injector.schedule]
    records = list(RunReader(writer.directory).records(FaultRecord))
    assert [(r.peer, r.action, r.downtime_s) for r in records] == [
        (e.peer, e.action, e.downtime_s) for e in injector.schedule
    ]
    for record, event in zip(records, injector.schedule, strict=True):
        assert record.t == pytest.approx(origin + event.at_s, abs=0.01)
    assert injector.down() == frozenset()


def test_down_reflects_crash_stop_faults(make, writer, clock):
    cluster = make.cluster(make.topology(writer.directory))
    cluster.start()
    p = plan(targets=("S2", "S3", "S4"), protected=frozenset(), downtime_s=None, rate_per_min=60)
    injector = FaultInjector(cluster, p, writer, clock)
    injector.start()
    wait_until(lambda: len(injector.down()) == 2)
    injector.stop()
    assert injector.down() == {e.peer for e in injector.schedule}
    assert not any(cluster.alive(name) for name in injector.down())


def test_stop_cancels_events_not_yet_due(make, writer):
    cluster = make.cluster(make.topology(writer.directory))
    cluster.start()
    injector = FaultInjector(cluster, plan(start_after_s=3600.0), writer, SystemClock())
    injector.start()
    injector.stop()
    injector.stop()
    assert cluster.actions == [("start", "")]
    assert list(RunReader(writer.directory).records(FaultRecord)) == []


def test_groups_crash_and_restart_named_peers(make, writer, clock):
    cluster = make.cluster(make.topology(writer.directory))
    cluster.start()
    injector = FaultInjector(cluster, None, writer, clock)
    assert injector.schedule == ()

    injector.crash_group(["L0", "L1", "L2"])
    assert injector.down() == {"L0", "L1", "L2"}
    injector.restart_group(["L0", "L1", "L2", "S4"])

    assert injector.down() == frozenset()
    assert cluster.actions[1:] == [
        ("crash", "L0"),
        ("crash", "L1"),
        ("crash", "L2"),
        ("restart", "L0"),
        ("restart", "L1"),
        ("restart", "L2"),
    ]
    records = list(RunReader(writer.directory).records(FaultRecord))
    assert [(r.action, r.peer) for r in records] == cluster.actions[1:]
    assert all(r.downtime_s is None for r in records)


def test_failed_restart_leaves_the_peer_down_and_unrecorded(make, writer, clock):
    cluster = make.cluster(make.topology(writer.directory))
    cluster.start()
    cluster.failing_restarts.add("S2")
    injector = FaultInjector(cluster, None, writer, clock)
    injector.crash_group(["S2", "S3"])
    injector.restart_group(["S2", "S3"])
    assert injector.down() == {"S2"}
    records = list(RunReader(writer.directory).records(FaultRecord))
    assert [(r.peer, r.action) for r in records] == [
        ("S2", "crash"),
        ("S3", "crash"),
        ("S3", "restart"),
    ]


def test_injector_cannot_start_twice(make, writer):
    cluster = make.cluster(make.topology(writer.directory))
    injector = FaultInjector(cluster, None, writer, SystemClock())
    injector.start()
    with pytest.raises(RuntimeError):
        injector.start()
    injector.stop()
    assert not any(t.name == "fault-injector" for t in threading.enumerate())

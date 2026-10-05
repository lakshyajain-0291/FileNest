"""Phases and periodic status sampling."""

from __future__ import annotations

import time

import grpc
import pytest

from fnharness.metrics import StatusPoller, SystemClock, phase
from fnharness.records import PhaseRecord, RunReader, StatusRecord


def test_phase_writes_start_and_end_even_when_the_block_fails(writer, clock):
    with pytest.raises(KeyError), phase(writer, clock, "ingest"):
        raise KeyError("boom")
    records = list(RunReader(writer.directory).records(PhaseRecord))
    assert [(r.phase, r.event) for r in records] == [("ingest", "start"), ("ingest", "end")]
    assert records[0].t < records[1].t


def test_sample_reports_counters_dead_peers_and_unanswering_live_peers(fakes, writer, clock, make):
    fakes.cluster.crash("S4")

    def factory(address: str):
        if address == "api-S3":
            return Unanswering(make, address)
        return fakes.network.node(address)

    poller = StatusPoller(fakes.cluster, writer, 2.0, factory, clock)
    records = poller.sample()

    assert [r.peer for r in records] == [p.name for p in fakes.topology.peers]
    by_peer = {r.peer: r for r in records}
    assert by_peer["S4"] == StatusRecord(t=by_peer["S4"].t, peer="S4", alive=False)
    assert by_peer["S3"] == StatusRecord(t=by_peer["S3"].t, peer="S3", alive=True)
    assert by_peer["L0"].alive and by_peer["L0"].connected_peers == 5
    assert (by_peer["L0"].root_vectors, by_peer["L0"].hosted_nodes) == (4, 2)
    assert by_peer["L0"].hosted_entries == 0
    assert list(RunReader(writer.directory).records(StatusRecord)) == records


def test_poller_samples_periodically_and_closes_its_clients(fakes, writer):
    poller = StatusPoller(fakes.cluster, writer, 0.01, fakes.network.node, SystemClock())
    with poller:
        deadline = time.monotonic() + 5
        while len(list(RunReader(writer.directory).records(StatusRecord))) < 3 * 8:
            assert time.monotonic() < deadline
            time.sleep(0.01)
    poller.stop()
    clients = fakes.network.clients
    assert len({c.address for c in clients}) == len(clients) == 8
    assert all(c.closed for c in clients)


def test_interval_must_be_positive(fakes, writer):
    with pytest.raises(ValueError):
        StatusPoller(fakes.cluster, writer, 0.0, fakes.network.node)


class Unanswering:
    """A live peer whose API does not answer yet."""

    def __init__(self, make, address: str) -> None:
        self.make = make
        self.address = address

    def status(self):
        raise self.make.rpc_failure(self.address, grpc.StatusCode.UNAVAILABLE, "starting")

    def close(self) -> None:
        pass

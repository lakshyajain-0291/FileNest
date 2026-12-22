"""Corpus and query loading, ground truth, and the ingest, query and get
drivers over the in-memory fakes."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import math
import random
from collections import Counter

import grpc
import numpy as np
import pytest
from filenest.extract import default_registry
from filenest.sdk import ServiceError

from fnharness.records import OpRecord, RunReader
from fnharness.topology import Machine
from fnharness.workload import (
    BOUNDARY,
    DATA_DIR,
    TOPIC_QUERIES,
    Clients,
    Document,
    GetRunner,
    GroundTruth,
    IndexedObject,
    IngestJob,
    IngestRunner,
    QueryRunner,
    RecordingEmbedder,
    RunContext,
    describe_error,
    embed_queries,
    load_dataset,
    load_probes,
    load_topic_queries,
    pick_live,
    probe_text,
)

THRESHOLDS = {"topic": 0.4, "probe": 0.6}


def context(fakes, writer, clock, down=()):
    clients = Clients(fakes.connectors, fakes.topology)
    return RunContext(fakes.cluster, clients, writer, clock, GroundTruth(), lambda: frozenset(down))


def ingest(ctx, fakes, documents, seed=1, **kwargs):
    runner = IngestRunner(ctx, RecordingEmbedder(fakes.embedder), default_registry(), workers=4)
    return runner.run([IngestJob(d) for d in documents], random.Random(seed), **kwargs)


# --- data ---------------------------------------------------------------------------------------


@pytest.mark.skipif(
    not (DATA_DIR / "docs.csv").exists(),
    reason="needs the local corpus in data/ (not in the repository)",
)
def test_topic_queries_cover_every_newsgroup_three_times():
    queries = load_topic_queries(TOPIC_QUERIES)
    with (DATA_DIR / "docs.csv").open(encoding="utf-8", newline="") as f:
        newsgroups = {row["topic"] for row in csv.DictReader(f)}
    assert Counter(q.topic for q in queries) == dict.fromkeys(newsgroups, 3)
    assert len({q.label for q in queries}) == len(queries) == 60
    assert all(q.kind == "topic" and q.text for q in queries)


@pytest.mark.skipif(
    not (DATA_DIR / "corpus-c0.csv").exists(),
    reason="needs the local corpus in data/ (not in the repository)",
)
def test_real_probes_are_short_openings_of_held_out_posts():
    probes = load_probes(DATA_DIR, 200)
    assert len({p.label for p in probes}) == 200
    assert all(p.kind == "probe" and 150 <= len(p.text) <= 600 for p in probes)


def test_dataset_lists_documents_then_topical_queries_then_probes(corpus, topic_queries):
    dataset = load_dataset(corpus, topic_queries, docs=5, probes=2)
    assert [d.path.name for d in dataset.documents] == [f"docs-{i:04d}.txt" for i in range(5)]
    assert dataset.documents[1] == Document(corpus / "docs" / "docs-0001.txt", "rec.autos")
    assert [q.label for q in dataset.queries] == [
        "topic:sci.space:1",
        "topic:sci.space:2",
        "topic:rec.autos:1",
        "topic:rec.autos:2",
        "topic:sci.med:1",
        "topic:sci.med:2",
        "probe:corpus-c0-0000",
        "probe:corpus-c0-0001",
    ]
    assert dataset.queries[-1].topic == "rec.autos"
    assert dataset.queries[-1].text.startswith("Sentence 0 of post 1 in corpus-c0")


def test_requesting_more_posts_than_exist_fails(corpus, topic_queries):
    with pytest.raises(ValueError):
        load_dataset(corpus, topic_queries, docs=13, probes=0)


def test_malformed_topic_query_lines_are_rejected(tmp_path):
    path = tmp_path / "bad.tsv"
    path.write_text("sci.space  no tab here\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.tsv:1"):
        load_topic_queries(path)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Short   text.\n\nStill short.", "Short text. Still short."),
        ("A" * 200 + ". " + "B" * 80 + ". " + "C" * 100, "A" * 200 + ". " + "B" * 80 + "."),
        ("A" * 100 + ". " + "B" * 250 + ". " + "C" * 100, "A" * 100 + ". " + "B" * 250 + "."),
        ("word " * 100, ("word " * 60).strip()),
    ],
)
def test_probe_text_ends_at_a_sentence_near_the_target(text, expected):
    assert probe_text(text, 300) == expected


# --- recording embedder and ground truth ---------------------------------------------------------


def test_recording_embedder_returns_and_remembers_vectors(fakes):
    recording = RecordingEmbedder(fakes.embedder)
    vectors = recording.embed_documents(["alpha", "beta"])
    np.testing.assert_array_equal(recording.vector("beta"), vectors[1])
    with pytest.raises(KeyError):
        recording.vector("gamma")


def unit2(similarity: float) -> np.ndarray:
    return np.array([similarity, math.sqrt(1 - similarity**2)], dtype=np.float32)


def truth_with(similarities: dict[str, float], topic: str = "sci.space") -> GroundTruth:
    truth = GroundTruth()
    for cid, s in similarities.items():
        document = Document(DATA_DIR / f"{cid}.txt", topic if cid != "d" else "rec.autos")
        truth.add(IndexedObject(cid, document, unit2(s), "S2", Machine.SERVER, "00"))
    return truth


QUERY = np.array([1.0, 0.0], dtype=np.float32)
SIMILARITIES = {"a": 0.9, "b": 0.5 + BOUNDARY / 2, "c": 0.5 - BOUNDARY / 2, "d": 0.3, "e": 0.7}


@pytest.mark.parametrize(
    ("answer", "expected", "recall", "precision", "missing", "extra"),
    [
        (["a", "e"], 2, 1.0, 1.0, (), ()),
        (["a", "e", "b", "c"], 4, 1.0, 1.0, (), ()),
        (["a"], 2, 0.5, 1.0, ("e",), ()),
        (["d"], 2, 0.0, 0.0, ("a", "e"), ("d",)),
        ([], 2, 0.0, 1.0, ("a", "e"), ()),
        (["a", "x"], 2, 0.5, 0.5, ("e",), ("x",)),
    ],
)
def test_evaluation_against_brute_force_tolerates_the_boundary(
    answer, expected, recall, precision, missing, extra
):
    score = truth_with(SIMILARITIES).evaluate(QUERY, 0.5, answer)
    assert (score.expected, score.recall, score.precision) == (expected, recall, precision)
    assert (score.missing, score.extra) == (missing, extra)


def test_empty_truth_gives_full_recall():
    score = GroundTruth().evaluate(QUERY, 0.5, [])
    assert (score.expected, score.recall, score.precision) == (0, 1.0, 1.0)


def test_truth_keeps_the_first_acknowledgement_and_orders_by_path():
    truth = truth_with({"b": 0.2, "a": 0.4})
    truth.add(
        IndexedObject("a", Document(DATA_DIR / "z.txt", "x"), unit2(0.1), "L0", Machine.LAPTOP, "1")
    )
    assert [obj.cid for obj in truth.objects()] == ["a", "b"]
    assert truth.get("a").origin == "S2"
    assert len(truth) == 2 and "a" in truth and "q" not in truth


def test_topic_precision_counts_the_top_ten_and_unknown_cids_as_off_topic():
    truth = truth_with(SIMILARITIES)
    assert truth.topic_precision(["a", "d"], "sci.space") == 0.5
    assert truth.topic_precision(["a", "unknown"], "sci.space") == 0.5
    assert truth.topic_precision(["a"] * 10 + ["d"] * 5, "sci.space") == 1.0
    assert truth.topic_precision([], "sci.space") is None


# --- clients and helpers --------------------------------------------------------------------------


def test_clients_are_opened_once_and_closed_together(fakes):
    clients = Clients(fakes.connectors, fakes.topology)
    assert clients.node("api-L0") is clients.node("api-L0")
    assert clients.store(Machine.SERVER).url == "http://127.0.0.1:15001"
    assert clients.store(Machine.LAPTOP).url == "http://127.0.0.1:5001"
    assert clients.embedder() is fakes.embedder
    nodes = list(fakes.network.clients)
    stores = [clients.store(Machine.SERVER), clients.store(Machine.LAPTOP)]
    clients.close()
    assert all(n.closed for n in nodes) and all(s.closed for s in stores)
    assert fakes.embedder.closed


def test_pick_live_skips_dead_peers_and_fails_without_any(fakes):
    fakes.cluster.crash("L1")
    assert pick_live(fakes.cluster, 0.5, ["L0", "L1", "L2"]) == "L2"
    assert pick_live(fakes.cluster, 0.0, ["L0", "L1", "L2"]) == "L0"
    with pytest.raises(RuntimeError):
        pick_live(fakes.cluster, 0.5, ["L1"])


def test_errors_are_described_by_grpc_code_or_service_message(make):
    failure = make.rpc_failure("api-L0", grpc.StatusCode.UNAVAILABLE, "refused")
    assert describe_error(failure) == "UNAVAILABLE: refused"
    assert describe_error(ServiceError("IPFS API at x: HTTP 500: boom")) == (
        "IPFS API at x: HTTP 500: boom"
    )


# --- ingest ---------------------------------------------------------------------------------------


def test_ingest_records_every_call_and_maps_each_cid_to_its_indexed_vector(
    fakes, writer, clock, corpus
):
    ctx = context(fakes, writer, clock, down={"S9"})
    documents = load_dataset(corpus, TOPIC_QUERIES, docs=12, probes=0).documents
    records = ingest(ctx, fakes, documents)

    assert len(records) == 12
    assert all(r.op == "index" and r.ok and r.status == "indexed" for r in records)
    assert all(r.peers_down == 1 and r.latency_ms >= 0 for r in records)
    written = RunReader(writer.directory).records(OpRecord)
    assert sorted(written, key=lambda r: r.t) == sorted(records, key=lambda r: r.t)
    for record, document in zip(records, documents, strict=True):
        obj = ctx.truth.get(record.cid)
        assert obj.document == document and obj.origin == record.peer
        assert obj.machine is fakes.topology.peer(record.peer).machine
        assert obj.sha256 == hashlib.sha256(document.path.read_bytes()).hexdigest()
        np.testing.assert_array_equal(obj.vector, fakes.network.entries[record.cid])
    expected_urls = {
        fakes.topology.machines[fakes.topology.peer(r.peer).machine].kubo_api_from_orchestrator
        for r in records
    }
    assert set(fakes.ipfs.adds) == expected_urls


def test_origins_are_seeded_and_only_live_peers_serve(make, tmp_path, writer, clock, corpus):
    documents = load_dataset(corpus, TOPIC_QUERIES, docs=12, probes=0).documents
    origins = []
    for _ in range(2):
        fakes = make.fakes(make.topology(tmp_path))
        fakes.cluster.start()
        fakes.cluster.crash("S3")
        records = ingest(context(fakes, writer, clock), fakes, documents, seed=5)
        origins.append([r.peer for r in records])
    assert origins[0] == origins[1]
    assert "S3" not in origins[0] and len(set(origins[0])) > 2


def test_failed_index_calls_are_recorded_and_stay_out_of_the_truth(fakes, writer, clock, corpus):
    fakes.network.failing = {p.name for p in fakes.topology.peers}
    ctx = context(fakes, writer, clock)
    documents = load_dataset(corpus, TOPIC_QUERIES, docs=3, probes=0).documents
    records = ingest(ctx, fakes, documents)
    assert [r.ok for r in records] == [False] * 3
    assert all(r.error == "DEADLINE_EXCEEDED: no leaf notice" and r.cid is None for r in records)
    assert len(ctx.truth) == 0


def test_readding_from_another_origin_is_a_duplicate_without_embedding(
    fakes, writer, clock, corpus
):
    ctx = context(fakes, writer, clock)
    documents = load_dataset(corpus, TOPIC_QUERIES, docs=6, probes=0).documents
    ingest(ctx, fakes, documents)
    embedded = len(fakes.embedder.documents)
    runner = IngestRunner(ctx, RecordingEmbedder(fakes.embedder), default_registry(), workers=2)
    jobs = [IngestJob(obj.document, avoid=obj.origin) for obj in ctx.truth.objects()]
    records = runner.run(jobs, random.Random(2), op="dedup")
    assert all(r.op == "dedup" and r.status == "duplicate" for r in records)
    assert all(r.peer != job.avoid for r, job in zip(records, jobs, strict=True))
    assert len(fakes.embedder.documents) == embedded
    assert all(len(fakes.network.origins[r.cid]) == 2 for r in records)


# --- queries --------------------------------------------------------------------------------------


@pytest.fixture
def indexed(fakes, writer, clock, corpus, topic_queries):
    """A context whose 12 documents are indexed, and the embedded queries."""
    ctx = context(fakes, writer, clock, down={"S4"})
    dataset = load_dataset(corpus, topic_queries, docs=12, probes=6)
    ingest(ctx, fakes, dataset.documents)
    return ctx, embed_queries(fakes.embedder, dataset.queries, THRESHOLDS)


def test_queries_are_embedded_per_kind_with_their_thresholds(fakes, make, corpus, topic_queries):
    queries = load_dataset(corpus, topic_queries, docs=0, probes=2).queries
    embedded = embed_queries(fakes.embedder, queries, THRESHOLDS)
    assert [e.query for e in embedded] == list(queries)
    assert fakes.embedder.queries == [q.text for q in queries if q.kind == "topic"]
    assert fakes.embedder.documents == [q.text for q in queries if q.kind == "probe"]
    assert [e.threshold for e in embedded] == [0.4] * 6 + [0.6] * 2
    np.testing.assert_array_equal(embedded[-1].vector, make.vector("doc:" + queries[-1].text))
    np.testing.assert_array_equal(embedded[0].vector, make.vector("query:" + queries[0].text))


def test_a_query_pass_scores_every_answer_against_brute_force(fakes, indexed):
    ctx, queries = indexed
    runner = QueryRunner(ctx, workers=3, timeout_s=2.0)
    records = runner.run(queries, random.Random(3), shrink=(0.5, 1.0, 1.0), label_prefix="x:")

    assert sorted(r.query for r in records) == sorted("x:" + q.query.label for q in queries)
    assert [r.t for r in records] == sorted(r.t for r in records)
    for record in records:
        item = next(q for q in queries if "x:" + q.query.label == record.query)
        brute = ctx.truth.evaluate(item.vector, item.threshold, [])
        assert record.ok and record.complete and record.failed_branches == 0
        assert record.expected == brute.expected == record.results
        assert (record.recall, record.precision) == (1.0, 1.0)
        assert record.missing == [] and record.extra == [] and record.peers_down == 1
        if record.results:
            assert 0.0 <= record.topic_precision <= 1.0
        else:
            assert record.topic_precision is None
    searches = fakes.network.searches
    assert {(s["threshold"], s["shrink"]) for s in searches} == {
        (0.4, (0.5, 1.0, 1.0)),
        (0.6, (0.5, 1.0, 1.0)),
    }
    assert runner.returned <= set(fakes.network.entries)
    assert bool(runner.returned) == any(r.results for r in records)


def test_hidden_and_unacknowledged_objects_show_as_missing_and_extra(fakes, indexed):
    ctx, queries = indexed
    item = queries[0]
    cids = list(fakes.network.entries)
    target = max(cids, key=lambda c: float(np.dot(fakes.network.entries[c], item.vector)))
    fakes.network.hidden.add(target)
    fakes.network.entries["phantom"] = item.vector
    fakes.network.origins["phantom"] = ["L0"]
    item = dataclasses.replace(item, threshold=-1.0)

    [record] = QueryRunner(ctx, workers=1, timeout_s=2.0).run([item], random.Random(0))

    assert record.missing == [target] and record.extra == ["phantom"]
    assert record.expected == 12 and record.results == 12
    assert (record.recall, record.precision) == (11 / 12, 11 / 12)


def test_failed_searches_are_recorded_with_their_status(fakes, indexed):
    ctx, queries = indexed
    fakes.network.failing = {"S2"}
    records = QueryRunner(ctx, workers=2, timeout_s=2.0).run(
        queries[:3], random.Random(0), peers=["S2"]
    )
    assert all(not r.ok and r.peer == "S2" for r in records)
    assert all(r.error == "DEADLINE_EXCEEDED: deadline" and r.query for r in records)
    assert all(r.recall is None and r.peers_down == 1 for r in records)


def test_duration_mode_cycles_the_queries_until_the_time_is_up(fakes, writer, make, corpus):
    clock = make.clock(tick=0.01)
    ctx = context(fakes, writer, clock)
    queries = embed_queries(
        fakes.embedder, load_dataset(corpus, TOPIC_QUERIES, docs=0, probes=3).queries, THRESHOLDS
    )
    picks = []
    for _ in range(2):
        records = QueryRunner(ctx, workers=1, timeout_s=1.0).run(
            queries[:4], random.Random(9), duration_s=1.0
        )
        picks.append([(r.query, r.peer) for r in records])
    assert picks[0] == picks[1]
    assert 4 < len(picks[0]) < 100
    assert [label for label, _ in picks[0][:5]] == [q.query.label for q in queries[:4]] + [
        queries[0].query.label
    ]


# --- gets -----------------------------------------------------------------------------------------


def test_gets_fetch_through_another_machine_and_verify_content(fakes, writer, clock, corpus):
    ctx = context(fakes, writer, clock)
    documents = load_dataset(corpus, TOPIC_QUERIES, docs=12, probes=0).documents
    ingest(ctx, fakes, documents)
    cids = sorted(fakes.network.entries)
    fakes.ipfs.corrupt.add(cids[0])

    records = GetRunner(ctx).run([*cids, "unknown"], 50, random.Random(4))

    assert sorted(r.cid for r in records) == cids
    urls = dict((cid, url) for url, cid in fakes.ipfs.cats)
    for record in records:
        obj = ctx.truth.get(record.cid)
        fetching = fakes.topology.peer(record.peer).machine
        assert fetching is not obj.machine
        assert urls[record.cid] == fakes.topology.machines[fetching].kubo_api_from_orchestrator
        assert record.op == "get" and record.ok == (record.cid != cids[0])
    [bad] = [r for r in records if not r.ok]
    assert bad.error.startswith("content mismatch: sha256")
    assert len(GetRunner(ctx).run(cids, 3, random.Random(4))) == 3


def test_gets_on_one_machine_use_it_and_record_store_failures(fakes, writer, clock, corpus):
    topology = fakes.topology
    laptop_only = dataclasses.replace(
        topology,
        machines={Machine.LAPTOP: topology.machines[Machine.LAPTOP]},
        peers=topology.on(Machine.LAPTOP),
    )
    fakes.cluster.topology = laptop_only
    ctx = context(fakes, writer, clock)
    ingest(ctx, fakes, load_dataset(corpus, TOPIC_QUERIES, docs=2, probes=0).documents)
    missing = sorted(fakes.network.entries)[0]
    del fakes.ipfs.objects[missing]

    records = GetRunner(ctx).run(fakes.network.entries, 5, random.Random(0))

    assert {r.peer for r in records} <= {"L0", "L1", "L2"}
    [failed] = [r for r in records if r.cid == missing]
    assert not failed.ok and "not found" in failed.error

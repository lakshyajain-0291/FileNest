"""Tests of the report: log and trace parsing, aggregations, findings and
the generated page, on handcrafted events and synthetic run directories
(``report_synth.py``)."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from fnharness.records import FaultRecord, OpRecord, RunReader, StatusRecord
from fnharness.report import analysis, flows
from fnharness.report.build import build, main
from fnharness.report.dataset import (
    comparison_groups,
    fold_series,
    page_data,
    phase_spans,
    token_for,
)
from fnharness.report.logs import parse_line, read_log, unquote
from fnharness.report.page import render
from fnharness.report.traces import TraceEvent, TraceIndex, parse_record, run_events


def _load_synth() -> ModuleType:
    """report_synth.py by path (test modules cannot import each other)."""
    path = Path(__file__).with_name("report_synth.py")
    spec = importlib.util.spec_from_file_location("report_synth", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["report_synth"] = module
    spec.loader.exec_module(module)
    return module


synth = _load_synth()
START = synth.START


def ev(t: float, peer: str, msg: str, **attrs: Any) -> TraceEvent:
    """A trace event at START + t (``from_`` stands for ``from``)."""
    if "from_" in attrs:
        attrs["from"] = attrs.pop("from_")
    return TraceEvent(START + t, peer, msg, attrs)


def op(t: float, kind: str = "search", **kw: Any) -> OpRecord:
    defaults: dict[str, Any] = {"peer": "L0", "ok": True, "latency_ms": 10.0}
    defaults.update(kw)
    return OpRecord(START + t, kind, **defaults)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("runs") / "s2-seed7"
    synth.make_run(d)
    return d


# ---------------------------------------------------------------- logs


def test_parse_slog_line_quoting_and_clock_offset() -> None:
    line = (
        "time=2026-10-05T10:01:02.345+05:30 level=WARN "
        'msg="overlay: forward index" cid=bafy123 child=3a7f '
        'err="network: \\"peer\\" unreachable:\\n12D3Koo" empty=""\n'
    )
    rec = parse_line(line, offset=-2.5)
    assert rec.level == "WARN"
    assert rec.msg == "overlay: forward index"
    assert rec.attrs == {
        "cid": "bafy123",
        "child": "3a7f",
        "err": 'network: "peer" unreachable:\n12D3Koo',
        "empty": "",
    }
    # 10:01:02.345 at +05:30 is 04:31:02.345 UTC.
    assert rec.t == pytest.approx(1_791_174_662.345 - 2.5)


def test_plain_and_cut_off_lines_are_plain() -> None:
    assert parse_line("api address: 127.0.0.1:7201").level == ""
    cut = parse_line('time=2026-10-05T10:01:02.345Z level=WARN msg="overlay: forw')
    assert (cut.t, cut.level) == (None, "")
    bad_time = parse_line("time=yesterday level=INFO msg=hi")
    assert (bad_time.t, bad_time.level) == (None, "")


def test_unquote_go_escapes() -> None:
    assert unquote('"a\\tb\\u00e9\\x41\\U0001F600\\\\"') == "a\tbéA\U0001f600\\"
    assert unquote("bare") == "bare"
    assert unquote('"bad \\uZZZZ"') == '"bad \\uZZZZ"'


def test_read_log_numbers_incarnations(tmp_path: Path) -> None:
    path = tmp_path / "S3.log"
    path.write_text(
        "\n".join(
            [
                "p2p address: /ip4/192.0.2.10/tcp/4204/p2p/12D3KooWx",
                "api address: 127.0.0.1:7204",
                'time=2026-10-05T10:00:01.000Z level=WARN msg="overlay: sync" err=x',
                'time=2026-10-05T10:00:02.000Z level=WARN msg="overlay: forw',
                'time=2026-10-05T10:00:09.000Z level=WARN msg="p2p: bootstrap peer unreachable"',
                "p2p address: /ip4/192.0.2.10/tcp/4204/p2p/12D3KooWx",
                "api address: 127.0.0.1:7204",
                'time=2026-10-05T10:00:12.000Z level=ERROR msg="overlay: fetch root view"',
            ]
        ),
        encoding="utf-8",
    )
    log = read_log(path, offset=1.0)
    assert log.starts == 2
    assert [ln.incarnation for ln in log.lines] == [0, 0, 0, 0, 0, 1, 1, 1]
    records = [ln for ln in log.lines if ln.level]
    assert [r.level for r in records] == ["WARN", "WARN", "ERROR"]
    assert records[0].t == pytest.approx(1_791_194_401.0 + 1.0)
    assert read_log(tmp_path / "missing.log").starts == 0


# ---------------------------------------------------------------- traces


def test_parse_record_maps_peers_and_applies_offset() -> None:
    names = {"12D3KooWaaa": "S1", "12D3KooWbbb": "L0"}
    line = json.dumps(
        {
            "time": "2026-10-05T08:00:02.500000123Z",
            "level": "INFO",
            "msg": "replica.failover",
            "peer": "12D3KooWaaa",
            "proto": "/filenest/query/1",
            "key": "ab" * 32,
            "to": "12D3KooWbbb",
            "attempt": 1,
            "err": "context deadline exceeded",
        }
    )
    event = parse_record(line, names, offset=-2.5, fallback_peer="S9")
    assert event is not None
    assert event.peer == "S1"
    assert event.t == pytest.approx(START)
    assert event.attrs["to"] == "L0"
    assert flows.failed_replica(event) == "L0"
    assert flows.proto_label(event.attrs["proto"]) == "query"
    unknown = parse_record(line.replace("12D3KooWbbb", "12D3KooWzzz"), names, 0.0, "S9")
    assert unknown is not None and unknown.attrs["to"] == "12D3KooWzzz"


@pytest.mark.parametrize(
    "line",
    ["not json", "[1, 2]", '{"msg": "query.eval"}', '{"time": "nope", "msg": "x"}'],
)
def test_parse_record_rejects_malformed(line: str) -> None:
    assert parse_record(line, {}, 0.0, "S0") is None


def test_trace_index_from_synthetic_run(run_dir: Path) -> None:
    reader = RunReader(run_dir)
    manifest = reader.manifest()
    index = TraceIndex.collect(run_events(reader, manifest))
    searches = [r for r in reader.records(OpRecord) if r.op == "search" and r.ok]
    assert len(index.queries) == len(searches)
    assert index.counts["query.begin"] == len(searches)
    assert index.failovers and all(f.msg == "replica.failover" for f in index.failovers)
    kinds = {k for k, _, _ in index.edges}
    assert {"QUERY", "RESULT", "INDEX", "INDEXED", "SYNC", "ROOT", "ORIGIN"} <= kinds
    names = {p.name for p in manifest.peers}
    assert all(s in names and r in names for _, s, r in index.edges)
    # Server events were written 2.5 s ahead; on the orchestrator's clock every
    # query begins after its search started.
    starts = sorted(r.t for r in searches)
    begins = sorted(
        next(e.t for e in ev if e.msg == "query.begin") for ev in index.queries.values()
    )
    assert all(b >= s for s, b in zip(starts, begins, strict=True))


# ---------------------------------------------------------------- flows


def _query_events() -> list[TraceEvent]:
    """A two-level query: root A (S1) explores C (S2) and D (S3, after a
    failover, no state); root B is unreachable; C reaches leaf E (S4)."""
    q = {"query": "q1"}
    a, b, c, d, e = ("a" * 64, "b" * 64, "c" * 64, "d" * 64, "e" * 64)
    events = [
        ev(0.000, "L0", "query.begin", **q, explored=2, total=4, radius=0.6),
        ev(0.010, "L0", "query.forward", **q, node=a, depth=1, to="S1", attempts=1, ok=True),
        ev(0.020, "L0", "query.forward", **q, node=b, depth=1, to="", attempts=3, ok=False),
        ev(
            0.030,
            "S1",
            "query.eval",
            **q,
            node=a,
            depth=1,
            client="L0",
            hosted=True,
            explored=2,
            total=3,
            matches=0,
        ),
        ev(0.040, "S1", "query.forward", **q, node=c, depth=2, to="S2", attempts=1, ok=True),
        ev(0.050, "S1", "query.forward", **q, node=d, depth=2, to="S3", attempts=2, ok=True),
        ev(
            0.060,
            "S2",
            "query.eval",
            **q,
            node=c,
            depth=2,
            client="L0",
            hosted=True,
            explored=1,
            total=2,
            matches=0,
        ),
        ev(
            0.061,
            "S3",
            "query.eval",
            **q,
            node=d,
            depth=2,
            client="L0",
            hosted=False,
            explored=0,
            total=0,
            matches=0,
        ),
        ev(0.070, "S2", "query.forward", **q, node=e, depth=3, to="S4", attempts=1, ok=True),
        ev(
            0.080,
            "S4",
            "query.eval",
            **q,
            node=e,
            depth=3,
            client="L0",
            hosted=True,
            explored=0,
            total=0,
            matches=2,
        ),
        ev(0.085, "L0", "query.result", **q, from_="S4", matches=2, credit="1/4", failed=0),
        ev(0.086, "L0", "query.result", **q, from_="S3", matches=0, credit="1/4", failed=0),
        ev(0.090, "L0", "query.done", **q, complete=False, failed=1, results=2, ms=90.0),
    ]
    return events


def _failovers() -> list[TraceEvent]:
    b, d = "b" * 64, "d" * 64
    return [
        ev(0.012, "L0", "replica.failover", proto="/filenest/query/1", key=b, to="S5", attempt=1),
        ev(0.015, "L0", "replica.failover", proto="/filenest/query/1", key=b, to="S6", attempt=2),
        ev(0.045, "S1", "replica.failover", proto="/filenest/query/1", key=d, to="S7", attempt=1),
        ev(0.046, "S1", "replica.failover", proto="/filenest/index/1", key=d, to="S8", attempt=1),
    ]


def test_fanout_tree_multilevel_with_failovers() -> None:
    tree = flows.fanout_tree(_query_events(), _failovers())
    assert tree is not None
    assert (tree["p"], tree["x"], tree["n"], tree["complete"], tree["ms"]) == (
        "L0",
        2,
        4,
        False,
        90.0,
    )
    a, b = tree["c"]
    assert (a["p"], a["d"], a["x"], a["n"], a["k"]) == ("S1", 1, 2, 3, "aaaaaaaa")
    assert b == {
        "k": "bbbbbbbb",
        "d": 1,
        "p": "",
        "t": 20.0,
        "c": [],
        "ok": 0,
        "a": 3,
        "f": ["S5", "S6"],
    }
    c, d = a["c"]
    assert (c["p"], c["x"], c["n"]) == ("S2", 1, 2)
    assert (d["p"], d["h"], d["a"], d["f"]) == ("S3", 0, 2, ["S7"])
    (e,) = c["c"]
    assert (e["p"], e["d"], e["r"], e["n"]) == ("S4", 3, 2, 0)
    assert tree["unlinked"] == 0
    assert flows.tree_stats(tree) == {
        "nodes": 5,
        "leaves": 1,
        "matches": 2,
        "pruned": 4,
        "unreachable": 1,
        "failovers": 3,
    }


def test_fanout_links_forwards_to_the_evaluation_with_children_left() -> None:
    q = {"query": "q2"}
    r1, r2, c1, c2, c3 = ("1" * 64, "2" * 64, "3" * 64, "4" * 64, "5" * 64)
    events = [
        ev(0.00, "L0", "query.begin", **q, explored=2, total=2, radius=0.6),
        ev(0.01, "L0", "query.forward", **q, node=r1, depth=1, to="S1", attempts=1, ok=True),
        ev(0.01, "L0", "query.forward", **q, node=r2, depth=1, to="S1", attempts=1, ok=True),
        ev(0.02, "S1", "query.eval", **q, node=r1, depth=1, hosted=True, explored=1, total=1),
        ev(0.03, "S1", "query.eval", **q, node=r2, depth=1, hosted=True, explored=2, total=2),
        # Both evaluations happened before these forwards: r2 (latest) takes
        # two children, then r1 the third.
        ev(0.04, "S1", "query.forward", **q, node=c1, depth=2, to="S2", attempts=1, ok=True),
        ev(0.04, "S1", "query.forward", **q, node=c2, depth=2, to="S3", attempts=1, ok=True),
        ev(0.05, "S1", "query.forward", **q, node=c3, depth=2, to="S4", attempts=1, ok=True),
    ]
    tree = flows.fanout_tree(events, [])
    assert tree is not None
    first, second = tree["c"]
    assert [x["k"] for x in second["c"]] == ["33333333", "44444444"]
    assert [x["k"] for x in first["c"]] == ["55555555"]


def test_fanout_follows_the_parent_attribute() -> None:
    q = {"query": "q3", "attempts": 1, "ok": True}
    r1, r2, c1, c2 = ("1" * 64, "2" * 64, "3" * 64, "4" * 64)
    events = [
        ev(0.00, "L0", "query.begin", query="q3", explored=2, total=2, radius=0.6),
        ev(0.01, "L0", "query.forward", **q, parent="", node=r1, depth=1, to="S1"),
        ev(0.01, "L0", "query.forward", **q, parent="", node=r2, depth=1, to="S1"),
        ev(
            0.02, "S1", "query.eval", query="q3", node=r1, depth=1, hosted=True, explored=2, total=2
        ),
        ev(
            0.03, "S1", "query.eval", query="q3", node=r2, depth=1, hosted=True, explored=0, total=1
        ),
        # Inference would give these to r2 (the latest evaluation); the
        # parent attribute says both come from r1.
        ev(0.04, "S1", "query.forward", **q, parent=r1, node=c1, depth=2, to="S2"),
        ev(0.04, "S1", "query.forward", **q, parent=r1, node=c2, depth=2, to="S3"),
    ]
    tree = flows.fanout_tree(events, [])
    assert tree is not None
    first, second = tree["c"]
    assert [x["k"] for x in first["c"]] == ["33333333", "44444444"]
    assert second["c"] == []


def test_query_cost_and_visit_table() -> None:
    cost = flows.query_cost(_query_events())
    assert (cost.evals, cost.sends, cost.unreachable, cost.results) == (4, 8, 1, 2)
    assert cost.messages == 10
    assert cost.depths == {1: 1, 2: 2, 3: 1}
    other = flows.QueryCost(evals=2, sends=2, unreachable=0, results=1, depths={1: 1, 3: 1})
    rows = flows.visit_table([cost, other], {1: 4, 2: 8, 3: 8})
    by_depth = {r["depth"]: r for r in rows}
    assert by_depth[0]["size"] == 20 and by_depth[0]["median"] == 3.0
    assert by_depth[0]["share"] == pytest.approx(3 / 20)
    assert by_depth[2]["median"] == 1.0 and by_depth[2]["p90"] == pytest.approx(1.8)
    assert flows.visit_table([], {1: 3}) == []


def test_hierarchy_size_counts_applied_nodes_and_root_view() -> None:
    inserts = {
        "c1": [
            ev(0, "S1", "index.apply", cid="c1", node="a" * 64, depth=1),
            ev(0, "S2", "index.apply", cid="c1", node="b" * 64, depth=2),
        ],
        "c2": [
            ev(1, "S1", "index.apply", cid="c2", node="a" * 64, depth=1),
            ev(1, "S3", "index.apply", cid="c2", node="c" * 64, depth=2),
        ],
    }
    queries = {"q": [ev(2, "L0", "query.begin", query="q", explored=1, total=5)]}
    assert flows.hierarchy_size(inserts, queries) == {1: 5, 2: 2}


def test_insertion_path_with_failover() -> None:
    root, mid, leaf = "r" * 64, "m" * 64, "f" * 64
    c = {"cid": "bafyx"}
    events = [
        ev(0.000, "L0", "index.begin", **c, root=root, create=False),
        ev(
            2.010,
            "S2",
            "index.apply",
            **c,
            node=root,
            depth=1,
            create=False,
            adopted=True,
            from_="L0",
        ),
        ev(2.020, "S2", "index.forward", **c, node=mid, depth=2, create=True, to="S3", attempts=1),
        ev(
            2.030,
            "S3",
            "index.apply",
            **c,
            node=mid,
            depth=2,
            create=True,
            adopted=False,
            from_="S2",
        ),
        ev(
            2.040, "S3", "index.forward", **c, node=leaf, depth=3, create=False, to="S4", attempts=1
        ),
        ev(
            2.050,
            "S4",
            "index.apply",
            **c,
            node=leaf,
            depth=3,
            create=False,
            adopted=False,
            from_="S3",
        ),
        ev(2.060, "S4", "index.stored", **c, node=leaf, origin="L0"),
        ev(2.070, "L0", "index.done", **c, leaf=leaf, ms=2070.0),
    ]
    failovers = [
        ev(
            2.000,
            "L0",
            "replica.failover",
            proto="/filenest/index/1",
            key=root,
            to="S1",
            attempt=1,
            err="context deadline exceeded",
        ),
        ev(
            2.001, "L0", "replica.failover", proto="/filenest/query/1", key=root, to="S1", attempt=1
        ),
    ]
    path = flows.insertion_path(events, failovers)
    assert [s["e"] for s in path["steps"]] == [
        "begin",
        "failover",
        "apply",
        "forward",
        "apply",
        "forward",
        "apply",
        "stored",
        "done",
    ]
    assert (path["hops"], path["failovers"], path["ok"]) == (3, 1, True)
    fo = path["steps"][1]
    assert (fo["p"], fo["to"], fo["k"], fo["t"]) == ("L0", "S1", "rrrrrrrr", 2000.0)
    assert path["steps"][2]["adopted"] == 1 and path["steps"][2]["from"] == "L0"
    assert path["steps"][-1]["ms"] == 2070.0


def test_match_searches_by_client_and_window() -> None:
    queries = {
        "qa": [ev(10.05, "L0", "query.begin", query="qa")],
        "qb": [ev(10.30, "L0", "query.begin", query="qb")],
        "qc": [ev(10.06, "S1", "query.begin", query="qc")],
        "qd": [ev(50.00, "L0", "query.begin", query="qd")],
    }
    searches = [op(10.0, latency_ms=100), op(10.2, latency_ms=200), op(10.0, peer="S1")]
    assert flows.match_searches(searches, queries) == {"qa": 0, "qb": 1, "qc": 2}


def test_machine_matrix_by_direction() -> None:
    edges = Counter(
        {
            ("QUERY", "L0", "S1"): 3,
            ("RESULT", "S1", "L0"): 2,
            ("SYNC", "S1", "S2"): 4,
            ("SYNC", "S1", "S1"): 1,
            ("INDEX", "S1", "X9"): 7,
        }
    )
    m = flows.machine_matrix(edges, {"L0": "laptop", "S1": "server", "S2": "server"})
    assert m["kinds"] == ["QUERY", "RESULT", "INDEX", "SYNC"]
    assert m["cols"] == [
        "laptop→laptop",
        "laptop→server",
        "server→laptop",
        "server→server",
        "same peer",
    ]
    assert m["cells"] == [[0, 3, 0, 0, 0], [0, 0, 2, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 4, 1]]


def test_sample_prefers_priority_and_keeps_order() -> None:
    items = [f"i{n}" for n in range(20)]
    chosen = flows.sample(items, {"i3", "i17"}, 6)
    assert len(chosen) == 6 and {"i3", "i17"} <= set(chosen)
    assert chosen == sorted(chosen, key=items.index)
    assert flows.sample(items[:3], set(), 10) == items[:3]


# ---------------------------------------------------------------- analysis


def test_outcomes_and_summary() -> None:
    ops = [
        op(1, recall=1.0, precision=1.0, complete=True, latency_ms=10),
        op(2, recall=1.0, precision=1.0, complete=False, latency_ms=20),
        op(3, recall=0.5, precision=1.0, complete=False, latency_ms=30),
        op(4, recall=0.8, precision=1.0, complete=True, latency_ms=40),
        op(5, ok=False, error="UNAVAILABLE: refused", latency_ms=5),
        op(6, "index", status="indexed", latency_ms=100),
        op(7, "index", status="duplicate", latency_ms=50),
        op(8, "index", ok=False, error="DEADLINE_EXCEEDED: late", latency_ms=5000),
    ]
    assert [analysis.search_outcome(o) for o in ops[:5]] == [
        "exact",
        "exact",
        "incomplete",
        "silent",
        "failed",
    ]
    faults = [FaultRecord(START + 1.5, "S1", "crash"), FaultRecord(START + 3.5, "S1", "restart")]
    s = analysis.summarize(ops, faults, analysis.down_intervals(faults))
    assert s.outcomes == {"exact": 2, "incomplete": 1, "silent": 1, "failed": 1}
    assert (s.searches, s.complete, s.docs_indexed, s.duplicates, s.index_failed) == (5, 2, 1, 1, 1)
    assert s.mean_recall == pytest.approx(3.3 / 4)
    assert s.search_p50 == pytest.approx(25.0)
    assert s.errors_by_code == {"search UNAVAILABLE": 1, "index DEADLINE_EXCEEDED": 1}
    assert (s.crashes, s.restarts, s.max_down) == (1, 1, 1)
    assert s.exact_frac == pytest.approx(0.4)


def test_down_intervals_steps_and_recall_by_down() -> None:
    faults = [
        FaultRecord(START + 10, "S1", "crash"),
        FaultRecord(START + 12, "S2", "crash"),
        FaultRecord(START + 13, "S1", "crash"),  # already down: ignored
        FaultRecord(START + 20, "S1", "restart"),
        FaultRecord(START + 25, "S3", "restart"),  # was up: ignored
    ]
    intervals = analysis.down_intervals(faults)
    assert [(d.peer, d.start - START, d.end) for d in intervals] == [
        ("S1", 10, START + 20),
        ("S2", 12, None),
    ]
    assert analysis.down_steps(intervals, START, START + 30) == [
        (0.0, 0),
        (10.0, 1),
        (12.0, 2),
        (20.0, 1),
        (30.0, 1),
    ]
    assert analysis.down_at(intervals, START + 15) == 2
    searches = [
        op(5, recall=1.0, precision=1.0, complete=True),
        op(15, recall=0.5, precision=1.0, complete=False),
        op(16, recall=1.0, precision=1.0, complete=True),
        op(21, recall=1.0, precision=1.0, complete=True, peers_down=4),
    ]
    rows = analysis.recall_by_down(searches, intervals)
    assert [(r.down, r.searches) for r in rows] == [(0, 1), (2, 2), (4, 1)]
    assert rows[1].mean_recall == pytest.approx(0.75)
    assert (rows[1].complete, rows[1].exact) == (0.5, 0.5)


def test_percentiles_cdf_histogram_buckets() -> None:
    values = [float(v) for v in range(1, 101)]
    assert analysis.percentile(values, 50) == pytest.approx(50.5)
    assert analysis.percentile([], 50) is None
    pts = analysis.cdf_points(values, points=11)
    assert pts[0] == (1.0, 0.01) and pts[-1] == (100.0, 1.0) and len(pts) == 11
    assert all(a[0] <= b[0] and a[1] < b[1] for a, b in pairwise(pts))
    assert analysis.int_histogram([1, 1, 2, 5]) == [
        (1, 2, 2),
        (2, 3, 1),
        (3, 4, 0),
        (4, 5, 0),
        (5, 6, 1),
    ]
    assert analysis.int_histogram(list(range(100)), max_bins=10)[0] == (0, 10, 10)
    counts = analysis.bucket_counts(
        {"a": [START + 1, START + 11, START + 99]}, START, START + 30, 10
    )
    assert counts == {"a": [1, 1, 1]}
    assert analysis.nice_bucket(600) == 10.0


def test_latest_load_and_connected_series() -> None:
    status = [
        StatusRecord(START + 0, "S1", True, connected_peers=10, hosted_nodes=1, hosted_entries=2),
        StatusRecord(START + 2, "S1", True, connected_peers=12, hosted_nodes=3, hosted_entries=5),
        StatusRecord(START + 4, "S1", False),
        StatusRecord(START + 0.5, "S2", True, connected_peers=20),
        StatusRecord(START + 0.4, "L0", True, connected_peers=4),
    ]
    load = analysis.latest_load(status)
    assert (load["S1"].hosted_nodes, load["S1"].hosted_entries) == (3, 5)
    assert analysis.sampling_interval(status) == 2.0
    series = analysis.connected_series(
        status, {"S1": "server", "S2": "server", "L0": "laptop"}, START
    )
    assert series["server"][0] == (1.0, 10, 15.0, 20)
    assert series["laptop"] == [(1.0, 4, 4.0, 4)]


def test_log_types_replace_peer_ids(run_dir: Path) -> None:
    reader = RunReader(run_dir)
    manifest = reader.manifest()
    logs = {p.name: read_log(reader.log_path(p.name)) for p in manifest.peers}
    names = {p.peer_id: p.name for p in manifest.peers}
    types = analysis.log_types(logs, names)
    by_msg = {t.msg: t for t in types}
    root_view = by_msg["overlay: fetch root view"]
    assert root_view.peers == ["S3"] and root_view.top_err.endswith("S1")
    assert all(t.level in ("WARN", "ERROR") for t in types)
    assert not any(t.msg.startswith('"') for t in types)  # cut-off lines are not records
    assert analysis.label_group("rho=0.9:topic:sci.space:3") == "rho=0.9"
    assert analysis.label_group(None) == "unlabelled"


# ---------------------------------------------------------------- run level


def test_load_run_and_findings(run_dir: Path) -> None:
    (report,) = build([run_dir])
    s = report.summary
    assert s.searches == synth.Spec().queries and s.outcomes["failed"] == 1
    assert report.starts["S3"] == 2 and report.starts["S0"] == 1
    assert report.traced and sum(report.failovers.values()) > 0
    texts = " ".join(f.text for f in report.findings)
    assert "returned exactly the brute-force answer" in texts
    assert "1 search returned an error" in texts
    assert "replica failover" in texts
    assert "The logs show" not in texts  # one restart in logs and in the fault log
    chart = report.chart
    assert chart["trees"] and chart["paths"]
    assert sum(r[1] + r[2] for r in chart["hops"]) == s.docs_indexed
    assert chart["visited"] and chart["hierarchy"] > 0
    assert report.visits[-1]["depth"] == 0
    assert [g["group"] for g in report.groups] == ["topic", "doc"]
    assert len(chart["searches"]["v"]) == s.searches
    assert sum(v is not None for v in chart["searches"]["v"]) == s.searches - 1
    assert chart["down"] and chart["downSteps"][-1][0] == chart["duration"]


def test_phase_spans_and_tokens() -> None:
    from fnharness.records import PhaseRecord

    phases = [
        PhaseRecord(START + 1, "ingest", "start"),
        PhaseRecord(START + 5, "ingest", "end"),
        PhaseRecord(START + 6, "queries", "start"),
    ]
    assert phase_spans(phases, START, START + 9) == [["ingest", 1, 5], ["queries", 6, 9]]
    taken: set[str] = set()
    assert token_for("S2 seed/7", taken) == "s2-seed-7"
    assert token_for("S2 seed/7", taken) == "s2-seed-7-2"
    assert token_for("overview", taken) == "overview-2"


def test_fold_series_and_page_data(tmp_path: Path) -> None:
    assert fold_series({"a": [1, 2], "b": [3, 4], "c": [5, 6]}, ["a"]) == {
        "a": [1, 2],
        "Other": [8, 10],
    }
    a, b = tmp_path / "a", tmp_path / "b"
    synth.make_run(a, synth.Spec(seed=7, k_r=3))
    synth.make_run(b, synth.Spec(seed=8, k_r=1, extra={"note": "k_r=1"}))
    reports = build([a, b])
    (group,) = comparison_groups(reports)
    assert group["runs"] == [r.token for r in reports]
    assert group["diff"]["seed"] == [7, 8]
    assert group["diff"]["k_r"] == [3, 1]
    assert group["diff"]["note"] == [None, "k_r=1"]
    assert "D" not in group["diff"]
    data = page_data(reports)
    assert data["cats"]["ops"] == ["index", "search", "dedup", "get"]
    assert set(data["labels"].values()) == {"S2 · k_r=3 · seed 7", "S2 · k_r=1 · seed 8"}
    assert all(set(r["logs"]) <= {*data["cats"]["logs"], "Other"} for r in data["runs"])


# ---------------------------------------------------------------- the page


@pytest.fixture(scope="module")
def three_runs(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    base = tmp_path_factory.mktemp("page")
    specs = [
        synth.Spec(seed=7),
        synth.Spec(seed=8, groups={"exact": 1.0, "rho=0.9": 0.4}),
        synth.Spec(
            scenario="S0",
            seed=1,
            description="Baseline",
            faults=[],
            traced=False,
            failed_search=None,
        ),
    ]
    dirs = []
    for spec in specs:
        d = base / f"{spec.scenario}-{spec.seed}"
        synth.make_run(d, spec)
        dirs.append(d)
    return dirs


def test_page_contract(three_runs: list[Path]) -> None:
    reports = build(three_runs)
    page = render(reports)
    assert page.startswith("<title>FileNest Fault Lab</title>")
    assert not re.search(r"<!doctype|<html|<head[\s>]|<body|</html>|</body>", page, re.I)
    scripts = re.findall(r"<script[^>]*\bsrc=\"([^\"]+)\"", page)
    assert scripts and all(s.startswith("https://cdnjs.cloudflare.com/") for s in scripts)
    sheets = re.findall(r"<link[^>]*rel=\"stylesheet\"[^>]*href=\"([^\"]+)\"", page)
    assert sheets and all(s.startswith("https://fonts.googleapis.com/") for s in sheets)
    # The library loads before the inline script that uses it.
    assert page.index('src="https://cdnjs') < page.index("<script>\n")
    for word in ("fetch(", "alert(", "confirm(", "prompt(", "window.print", "localStorage"):
        assert word not in page
    for r in reports:
        assert f'<section class="tab" id="{r.token}"' in page
        assert f'id="{r.token}-timeline"' in page
    assert 'id="overview"' in page and 'id="compare"' in page
    assert 'id="s2-seed7-fanout"' in page and 'id="s2-seed7-insert"' in page
    assert "without -trace" in page  # the untraced S0 run says so
    assert "By search group" in page  # S6-style exact vs rho groups
    raw = re.search(r'<script type="application/json" id="fn-data">(.*?)</script>', page, re.S)
    assert raw is not None and "</" not in raw.group(1)
    data = json.loads(raw.group(1))
    assert [r["token"] for r in data["runs"]] == [r.token for r in reports]
    assert data["runs"][0]["trees"] and data["runs"][2]["trees"] == []
    assert data["groups"] == [{"scenario": "S2", "runs": [reports[0].token, reports[1].token]}]
    assert len(page.encode("utf-8")) < 1_500_000
    # Tokens are bare fragment identifiers.
    assert all(re.fullmatch(r"[A-Za-z0-9._~-]+", r.token) for r in reports)
    # Every color the stylesheet uses is a token defined on :root.
    css = page[page.index("<style>") : page.index("</style>")]
    light = css[: css.index("@media")]
    used = set(re.findall(r"var\((--[a-z0-9-]+)\)", page)) - {"--v"}  # --v: cell share
    assert used <= set(re.findall(r"(--[a-z0-9-]+):", light))


def test_standalone_wraps_the_same_content(three_runs: list[Path]) -> None:
    reports = build(three_runs[:1])
    page = render(reports, standalone=True)
    assert page.startswith("<!DOCTYPE html>") and page.rstrip().endswith("</html>")
    assert '<meta charset="utf-8">' in page and "<body>" in page
    assert render(reports).strip() in page


def test_cli_writes_report_and_reports_errors(
    three_runs: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out" / "report.html"
    assert main([str(three_runs[0]), "--out", str(out), "--trees", "3"]) == 0
    assert out.read_text(encoding="utf-8").startswith("<title>")
    assert "wrote" in capsys.readouterr().out
    assert main([str(tmp_path / "nope"), "--out", str(out)]) == 1
    assert "not a run directory" in capsys.readouterr().err

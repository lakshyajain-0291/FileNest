"""fnlogs on synthetic event logs of three nodes (docs/TRACING.md)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fnharness.nodelogs import (
    analyse,
    findings,
    main,
    parse_source,
    read_node,
    render,
    restarts,
)

PA, PB, PC = "12D3KooWAAAAAAAAAAA1", "12D3KooWBBBBBBBBBBB2", "12D3KooWCCCCCCCCCCC3"
CID = "bafkreicid0000000000000000000000000000000000000000000000000"
QUERY = "9f" * 16
WARN_LINE = 'time=2026-10-19T10:00:05.000+05:30 level=WARN msg="adding a file failed" name=x\n'


def rec(second: int, msg: str, peer: str, **attrs: Any) -> str:
    return json.dumps(
        {"time": f"2026-10-19T10:00:{second:02d}+05:30", "level": "INFO", "msg": msg, "peer": peer}
        | attrs
    )


def status(second: int, peer: str, connected: list[str], **over: Any) -> str:
    attrs: dict[str, Any] = {
        "peers": len(connected),
        "connected": connected,
        "roots": 20,
        "hosted_nodes": 3,
        "hosted_entries": 5,
        "library": 1,
        "embedder": "ok",
        "ipfs": "ok",
    }
    return rec(second, "node.status", peer, **(attrs | over))


def add(second: int, peer: str, op: str, status: str, stage: str, err: str = "") -> str:
    steps = {f"{s}_ms": 1.0 for s in ("extract", "store", "dedup", "embed", "index", "anchor")}
    return rec(
        second, "app.add", peer, op=op, name=f"{op}.txt", size=10,
        cid=CID if stage in ("done", "embed") else "", status=status, stage=stage, err=err,
        ms=120.0, **steps,
    )  # fmt: skip


def write_home(root: Path, name: str, lines: list[str], *, rotated: list[str] | None = None,
               text_log: str = "") -> Path:  # fmt: skip
    logs = root / name / "logs"
    logs.mkdir(parents=True)
    (logs / "trace.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if rotated:
        (logs / "trace.jsonl.1").write_text("\n".join(rotated) + "\n", encoding="utf-8")
    if text_log:
        (logs / "filenest.log").write_text(text_log, encoding="utf-8")
    return root / name


def three_nodes(tmp_path: Path) -> list[Path]:
    a = write_home(tmp_path, "A", [
        rec(1, "node.start", PA, version="v", network="lab", addrs=[], public="10.0.0.1",
            relay_service=True, serve_lan=True),
        status(2, PA, [PB, PC]),
        rec(3, "index.begin", PA, op="o1", cid=CID, root="ab" * 32, create=False),
        rec(3, "dedup.check", PA, op="o1", cid=CID, result="miss"),
        add(4, PA, "o1", "indexed", "done"),
        add(5, PA, "o2", "failed", "embed", "embedding the text: rpc error: code = Unavailable"),
        add(5, PA, "o5", "failed", "extract", "unsupported file: cannot index .jpg files"),
        rec(6, "query.begin", PA, op="o3", query=QUERY, explored=2, total=20, radius=0.9),
        rec(7, "query.result", PA, query=QUERY, node="cd" * 32, matches=1, credit="1",
            **{"from": PC}, failed=0, duplicate=False),
        rec(7, "query.done", PA, op="o3", query=QUERY, complete=True, failed=0, results=1, ms=40.0),
        rec(7, "app.search", PA, op="o3", chars=7, threshold=0.4, limit=0, hits=1, complete=True,
            stage="done", err="", embed_ms=30.0, search_ms=45.0, ms=80.0),
        rec(8, "http.request", PA, op="o4", method="GET", route="GET /api/v1/search",
            status=503, client="local", ms=3.0),
        "{not json",
    ])  # fmt: skip
    b = write_home(tmp_path, "B", [
        rec(1, "node.start", PB, version="v", network="lab", addrs=[], public="",
            relay_service=False, serve_lan=False),
        status(2, PB, []),
        rec(3, "index.apply", PB, cid=CID, node="ab" * 32, depth=1, create=False, adopted=False,
            **{"from": PA}),
        rec(6, "query.eval", PB, query=QUERY, node="ab" * 32, depth=1, client=PA, hosted=True,
            explored=1, total=4, matches=0),
    ])  # fmt: skip
    c = write_home(
        tmp_path, "C",
        [
            rec(1, "node.start", PC, version="v", network="lab", addrs=[], public="",
                relay_service=False, serve_lan=False),
            status(2, PC, [PA, "12D3KooWOTHER9999"], embedder="unavailable"),
            rec(3, "index.stored", PC, cid=CID, node="cd" * 32, origin=PA),
            rec(6, "query.eval", PC, query=QUERY, node="cd" * 32, depth=3, client=PA, hosted=True,
                explored=0, total=0, matches=1),
        ],
        rotated=[rec(0, "node.start", PC, version="old", network="lab", addrs=[], public="",
                     relay_service=False, serve_lan=False)],
        text_log=WARN_LINE,
    )  # fmt: skip
    return [a, b, c]


def test_follows_operations_across_nodes(tmp_path: Path) -> None:
    nodes = [read_node(p.name, p) for p in three_nodes(tmp_path)]
    assert [n.peer for n in nodes] == [PA, PB, PC]
    assert [e.s("version") for e in nodes[2].events if e.msg == "node.start"] == ["old", "v"]

    a = analyse(nodes)
    indexed, failed, refused = a.adds
    assert indexed.leaf_nodes == ["C"] and indexed.applied == 1 and indexed.dedup == "miss"
    assert failed.ev.s("stage") == "embed" and failed.leaf_nodes == []
    assert refused.ev.s("stage") == "extract" and refused.leaf_nodes == []
    (search,) = a.searches
    assert search.query == QUERY and search.evaluated_on == {"B", "C"} and search.results == 1
    assert a.name("12D3KooWOTHER9999") == "…ER9999"


def test_findings(tmp_path: Path) -> None:
    nodes = [read_node(p.name, p) for p in three_nodes(tmp_path)]
    texts = {(level, text) for level, text in findings(analyse(nodes))}
    expected = [
        ("critical", "B: connected to no peer at its last status check"),
        ("critical", "C: embedder unavailable at its last status check"),
        ("warn", "adds: 1 of 2 accepted files succeeded (50%): 1 indexed, 0 duplicates, "
                 "1 failed; 1 files refused as input"),
        ("info", "refused x1 (e.g. A op o5): unsupported file: cannot index .jpg files"),
        ("ok", "1 of 1 indexed files reached a leaf in the collected logs (others are stored on "
               "peers whose logs were not given)"),
        ("ok", "every answered search was complete"),
        ("warn", "HTTP API: 1 server errors: A GET /api/v1/search 503 x1"),
        ("info", "C log: WARN adding a file failed x1"),
    ]  # fmt: skip
    for f in expected:
        assert f in texts, f"missing {f}; got {sorted(texts)}"
    assert any(
        level == "critical" and text.startswith("add failed at 'embed' x1 (e.g. A op o2)")
        for level, text in texts
    )
    assert any(text.startswith("searches: 1 of 1 answered (100%)") for _, text in texts)


def test_report_and_cli(tmp_path: Path) -> None:
    homes = three_nodes(tmp_path)
    report = render(analyse([read_node(p.name, p) for p in homes]))
    for heading in ("## Findings", "## Nodes", "## Connectivity", "## Adds", "## Searches",
                    "## HTTP API", "## Operations"):  # fmt: skip
        assert heading in report
    assert "| A | …AAAAAAA1 | server, relay | 1 |" in report

    out = tmp_path / "report.md"
    sources = [f"Server={homes[0]}", str(homes[1]), str(homes[2] / "logs")]
    assert main([*sources, "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "| Server |" in text and "| B |" in text and "| C |" in text


def test_parse_source(tmp_path: Path) -> None:
    assert parse_source(f"N1={tmp_path}") == ("N1", tmp_path)
    assert parse_source(str(tmp_path / "home")) == ("home", tmp_path / "home")
    assert parse_source(str(tmp_path / "home" / "logs")) == ("home", tmp_path / "home" / "logs")


def test_restarts_and_lost_index(tmp_path: Path) -> None:
    home = write_home(tmp_path, "D", [
        rec(1, "node.start", PA, version="v", network="lab", addrs=[], public="",
            relay_service=False, serve_lan=False),
        status(2, PA, [PB], hosted_entries=5),
        rec(3, "node.stop", PA, uptime_s=2.0, err=""),
        rec(4, "node.start", PA, version="v", network="lab", addrs=[], public="",
            relay_service=False, serve_lan=False),
        status(5, PA, [PB], hosted_entries=0, library=3),
        rec(6, "node.start", PA, version="v", network="lab", addrs=[], public="",
            relay_service=False, serve_lan=False),
    ])  # fmt: skip
    node = read_node("D", home)
    assert [(r.clean, r.entries_before, r.entries_after) for r in restarts(node)] == [
        (True, 5, 0),
        (False, 0, -1),
    ]
    texts = findings(analyse([node]))
    assert ("warn", "D: 1 unclean stops (killed or crashed: no node.stop before the next "
                    "node.start)") in texts  # fmt: skip
    assert any(level == "warn" and text.startswith("D: hosted 5 index entries before its restart")
               for level, text in texts)  # fmt: skip
    assert any(level == "critical" and text.startswith("no node hosts any index entry, yet their "
               "libraries list 3 files") for level, text in texts)  # fmt: skip

"""CLI argument parsing and wiring, with fakes injected through Connectors."""

from __future__ import annotations

import math

import pytest
from google.protobuf import json_format

from filenest.api.genesis.v1 import genesis_pb2
from filenest.cli import Connectors, build_parser, main
from filenest.sdk import ServiceError
from filenest.sdk.node import SearchResult

FLAGS = ["--node", "node:1", "--embedder", "embedder:2", "--ipfs-api", "http://ipfs:3"]


@pytest.fixture
def opened() -> dict[str, str]:
    """Service name -> address the CLI opened it with."""
    return {}


@pytest.fixture
def connectors(fake_node, fake_embedder, fake_store, opened) -> Connectors:
    def connector(name, client):
        def connect(address):
            opened[name] = address
            return client

        return connect

    return Connectors(
        node=connector("node", fake_node),
        embedder=connector("embedder", fake_embedder),
        store=connector("store", fake_store),
    )


@pytest.fixture
def run(connectors):
    return lambda *argv: main([*FLAGS, *argv], connectors)


class TestParser:
    @pytest.fixture(autouse=True)
    def clean_environment(self, monkeypatch):
        for name in ("FILENEST_NODE", "FILENEST_EMBEDDER", "FILENEST_IPFS_API"):
            monkeypatch.delenv(name, raising=False)

    def test_defaults(self):
        args = build_parser().parse_args(["status"])
        assert (args.node, args.embedder, args.ipfs_api) == (
            "127.0.0.1:7070",
            "192.0.2.10:50051",
            "http://127.0.0.1:5001",
        )

    def test_environment_then_flags_override_defaults(self, monkeypatch):
        monkeypatch.setenv("FILENEST_NODE", "env-node:1")
        monkeypatch.setenv("FILENEST_EMBEDDER", "env-embedder:2")
        monkeypatch.setenv("FILENEST_IPFS_API", "http://env-ipfs:3")
        args = build_parser().parse_args(["status"])
        assert (args.node, args.embedder, args.ipfs_api) == (
            "env-node:1",
            "env-embedder:2",
            "http://env-ipfs:3",
        )
        assert build_parser().parse_args(["--node", "flag:9", "status"]).node == "flag:9"

    def test_bootstrap_defaults(self, tmp_path):
        args = build_parser().parse_args(
            ["bootstrap", "--corpus", str(tmp_path), "--k", "4", "--beta0-deg", "20"]
        )
        assert (args.k, args.eta, args.beta0_deg, args.depth, args.replication) == (
            4,
            0.95,
            20.0,
            3,
            3,
        )
        assert args.out.name == "genesis.json"

    @pytest.mark.parametrize(
        "argv",
        [
            [],
            ["add"],
            ["search", "q", "--limit", "-1"],
            ["bootstrap", "--k", "4", "--beta0-deg", "20"],
            ["calibrate", "--queries", "q.txt"],
        ],
    )
    def test_usage_errors_exit_2(self, argv):
        with pytest.raises(SystemExit) as exit_info:
            main(argv, Connectors())
        assert exit_info.value.code == 2


def test_add_indexes_each_file(tmp_path, run, opened, fake_node, fake_store, capsys):
    first, second = tmp_path / "a.txt", tmp_path / "b.md"
    first.write_text("first document", encoding="utf-8")
    second.write_text("second document", encoding="utf-8")

    assert run("add", str(first), str(second)) == 0

    lines = capsys.readouterr().out.splitlines()
    assert [line.split("\t") for line in lines] == [
        ["indexed", cid, str(path)]
        for cid, path in zip(fake_store.objects, [first, second], strict=True)
    ]
    assert set(fake_node.entries) == set(fake_store.objects)
    assert opened == {"node": "node:1", "embedder": "embedder:2", "store": "http://ipfs:3"}
    assert fake_node.closed and fake_store.closed


def test_add_reports_duplicates(tmp_path, run, capsys):
    path = tmp_path / "a.txt"
    path.write_text("same", encoding="utf-8")
    run("add", str(path))

    assert run("add", str(path)) == 0
    assert capsys.readouterr().out.splitlines()[-1].startswith("duplicate\t")


def test_add_continues_after_a_failing_file(tmp_path, run, fake_node, capsys):
    bad, good = tmp_path / "paper.pdf", tmp_path / "good.txt"
    bad.write_bytes(b"%PDF")
    good.write_text("fine", encoding="utf-8")

    assert run("add", str(bad), str(good)) == 1

    captured = capsys.readouterr()
    assert f"filenest: error: {bad}: unsupported file type .pdf" in captured.err
    assert captured.out.startswith("indexed\t")
    assert len(fake_node.entries) == 1


def test_incompatible_embedder_is_refused(tmp_path, run, fake_embedder, fake_store, capsys):
    path = tmp_path / "a.txt"
    path.write_text("text", encoding="utf-8")
    fake_embedder.dimension = 16

    assert run("add", str(path)) == 1

    assert "network uses 'test-model' (8 dimensions)" in capsys.readouterr().err
    assert fake_store.added == []


def test_search_prints_ranked_matches(run, fake_node, fake_embedder, capsys):
    for i, text in enumerate(["alpha", "beta", "gamma"]):
        fake_node.index(f"cid-{i}", fake_embedder.vector(text))

    assert run("search", "beta", "--threshold", "-1", "--limit", "2") == 0

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert lines[0] == "1.0000\tcid-1\tpeer-1"
    assert fake_node.searches == [{"threshold": -1.0, "limit": 2, "shrink": ()}]


def test_search_warns_about_partial_answers(run, fake_node, capsys):
    fake_node.search = lambda embedding, **options: SearchResult((), False, 3)

    assert run("search", "anything") == 0

    assert "partial answer, 3 branches unreachable" in capsys.readouterr().err


def test_get_writes_content_to_file(tmp_path, run, opened, fake_store):
    cid = fake_store.add(b"stored bytes", "a.txt")
    out = tmp_path / "out.bin"

    assert run("get", cid, "--out", str(out)) == 0

    assert out.read_bytes() == b"stored bytes"
    assert opened == {"store": "http://ipfs:3"}


def test_get_writes_content_to_stdout(run, fake_store, capsysbinary):
    cid = fake_store.add(b"\x00binary\xff", "b.bin")

    assert run("get", cid) == 0

    assert capsysbinary.readouterr().out == b"\x00binary\xff"


def test_status(run, opened, capsys):
    assert run("status") == 0

    out = capsys.readouterr().out
    assert "peer:            peer-1" in out
    assert "model:           test-model (8 dimensions)" in out
    assert f"alpha (deg):     {math.degrees(1.0):.2f}, {math.degrees(0.5):.2f}" in out
    assert "hosted entries:  0" in out
    assert opened == {"node": "node:1"}


def test_bootstrap_writes_genesis(tmp_path, run, opened, fake_embedder, capsys):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for i in range(6):
        (corpus / f"doc{i}.txt").write_text(f"document number {i}", encoding="utf-8")
    out = tmp_path / "genesis.json"

    argv = ["--corpus", str(corpus), "--k", "2", "--beta0-deg", "1", "--out", str(out)]
    assert run("bootstrap", *argv, "--depth", "2", "--replication", "1") == 0

    genesis = json_format.Parse(out.read_text(encoding="utf-8"), genesis_pb2.Genesis())
    assert genesis.model == genesis_pb2.EmbeddingModel(name="test-model", dimension=8)
    assert len(genesis.roots) == 2
    assert sum(root.count for root in genesis.roots) == 6
    assert genesis.hierarchy.max_depth == 2
    assert genesis.hierarchy.beta0 == pytest.approx(math.radians(1))
    assert genesis.replication == 1
    assert len(fake_embedder.documents) == 6
    assert opened == {"embedder": "embedder:2"}
    assert capsys.readouterr().out.startswith(f"wrote {out}: 2 roots from 6 documents")


def test_bootstrap_reports_invalid_parameters(tmp_path, run, capsys):
    (tmp_path / "only.txt").write_text("one document", encoding="utf-8")

    argv = ["--corpus", str(tmp_path), "--k", "2", "--beta0-deg", "1"]
    assert run("bootstrap", *argv, "--out", str(tmp_path / "g.json")) == 1

    assert "filenest: error: k = 2 roots need 1 <= k <= 1" in capsys.readouterr().err
    assert not (tmp_path / "g.json").exists()


def test_calibrate_prints_factors_and_flag(tmp_path, run, fake_node, fake_embedder, capsys):
    for text in ["alpha", "beta"]:
        fake_node.index(text, fake_embedder.vector(text))
    queries = tmp_path / "queries.txt"
    queries.write_text("alpha\n\nbeta\nunrelated words\n", encoding="utf-8")

    assert run("calibrate", "--queries", str(queries), "--target-recall", "0.9") == 0

    out = capsys.readouterr().out
    assert "queries: 2 used, 1 skipped" in out
    assert "per-depth target recall: 0.9500" in out
    assert "filenestd flag: -shrink 0.0,0.0" in out
    assert fake_embedder.queries == ["alpha", "beta", "unrelated words"]


def test_calibrate_without_queries(tmp_path, run, capsys):
    queries = tmp_path / "queries.txt"
    queries.write_text("\n  \n", encoding="utf-8")

    assert run("calibrate", "--queries", str(queries), "--target-recall", "0.9") == 1
    assert "contains no queries" in capsys.readouterr().err


def test_service_errors_exit_1(run, fake_node, capsys):
    def unavailable():
        raise ServiceError("node at node:1: UNAVAILABLE: connection refused")

    fake_node.status = unavailable

    assert run("status") == 1
    assert capsys.readouterr().err == (
        "filenest: error: node at node:1: UNAVAILABLE: connection refused\n"
    )


def test_missing_file_exit_1(tmp_path, run, capsys):
    assert (
        run("calibrate", "--queries", str(tmp_path / "absent.txt"), "--target-recall", "0.9") == 1
    )
    assert "filenest: error:" in capsys.readouterr().err

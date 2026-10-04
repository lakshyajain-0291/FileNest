"""Genesis construction on synthetic clustered embeddings with known answers."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from google.protobuf import json_format

from filenest.api.genesis.v1 import genesis_pb2
from filenest.bootstrap import build_genesis, genesis_json, read_corpus
from filenest.extract import UnsupportedContentError, default_registry

DIM = 8
SIZES = (20, 30, 50)  # cluster i lies around the basis vector e_i


@pytest.fixture
def corpus() -> np.ndarray:
    rng = np.random.default_rng(7)
    points = [
        np.eye(DIM)[i] + rng.normal(scale=0.05, size=(size, DIM)) for i, size in enumerate(SIZES)
    ]
    return np.concatenate(points) * 3.0  # unnormalised on purpose


def genesis_for(corpus: np.ndarray, **overrides) -> genesis_pb2.Genesis:
    arguments = dict(k=3, eta=0.925, beta0=0.01, max_depth=3, replication=2, model="test-model")
    arguments.update(overrides)
    return build_genesis(corpus, **arguments)


def roots_of(genesis: genesis_pb2.Genesis) -> np.ndarray:
    return np.array([list(root.vector) for root in genesis.roots], dtype=np.float64)


def test_roots_are_unit_cluster_centres_with_cluster_sizes(corpus):
    genesis = genesis_for(corpus)

    roots = roots_of(genesis)
    np.testing.assert_allclose(np.linalg.norm(roots, axis=1), 1.0, atol=1e-6)
    directions = [int(np.argmax(vector)) for vector in roots]
    assert sorted(directions) == [0, 1, 2]
    # each root points at its cluster's direction and counts that cluster
    for vector, direction, root in zip(roots, directions, genesis.roots, strict=True):
        assert math.degrees(math.acos(min(1.0, vector[direction]))) < 5
        assert root.count == SIZES[direction]


def test_alpha1_is_the_eta_quantile_of_nearest_root_angles(corpus):
    genesis = genesis_for(corpus, eta=0.925)

    unit = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
    roots = roots_of(genesis)
    roots /= np.linalg.norm(roots, axis=1, keepdims=True)
    nearest = np.sort(np.arccos(np.clip(unit @ roots.T, -1, 1)).min(axis=1))
    # empirical quantile: the smallest angle with at least eta*n angles <= it
    expected = nearest[math.ceil(0.925 * len(nearest)) - 1]
    assert genesis.hierarchy.alpha1 == pytest.approx(expected, rel=1e-9)


def test_eta_one_takes_the_largest_angle(corpus):
    genesis = genesis_for(corpus, eta=1.0)
    unit = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
    roots = roots_of(genesis)
    roots /= np.linalg.norm(roots, axis=1, keepdims=True)
    largest = np.arccos(np.clip(unit @ roots.T, -1, 1)).min(axis=1).max()
    assert genesis.hierarchy.alpha1 == pytest.approx(largest, rel=1e-9)


def test_network_parameters_are_recorded(corpus):
    genesis = genesis_for(corpus, max_depth=4, replication=3, beta0=0.02)

    assert genesis.model == genesis_pb2.EmbeddingModel(name="test-model", dimension=DIM)
    assert genesis.hierarchy.max_depth == 4
    assert genesis.hierarchy.beta0 == 0.02
    assert genesis.replication == 3
    assert len(genesis.roots) == 3


def test_json_round_trip(corpus):
    genesis = genesis_for(corpus)

    text = genesis_json(genesis)

    assert json_format.Parse(text, genesis_pb2.Genesis()) == genesis
    document = json.loads(text)
    assert document["hierarchy"]["maxDepth"] == 3
    assert document["model"]["name"] == "test-model"


def test_beta0_not_below_alpha1_is_refused_with_advice(corpus):
    with pytest.raises(ValueError, match=r"must exceed beta0 = 57\.30 deg: lower beta0"):
        genesis_for(corpus, beta0=1.0)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"k": 0}, r"1 <= k <= 100"),
        ({"k": 101}, r"1 <= k <= 100"),
        ({"eta": 0.0}, "eta"),
        ({"eta": 1.5}, "eta"),
        ({"beta0": 0.0}, "beta0"),
        ({"beta0": math.pi}, "beta0"),
        ({"max_depth": 0}, "max depth"),
        ({"replication": 0}, "replication"),
        ({"model": ""}, "model"),
    ],
)
def test_invalid_parameters(corpus, overrides, message):
    with pytest.raises(ValueError, match=message):
        genesis_for(corpus, **overrides)


@pytest.mark.parametrize(
    ("embeddings", "message"),
    [
        (np.ones(DIM), "shape"),
        (np.empty((0, DIM)), "shape"),
        (np.array([[1.0, 0.0], [0.0, 0.0]]), "zero vector"),
        (np.array([[1.0, np.nan], [0.0, 1.0]]), "NaN"),
    ],
)
def test_invalid_embeddings(embeddings, message):
    with pytest.raises(ValueError, match=message):
        build_genesis(embeddings, k=1, eta=0.9, beta0=0.01, max_depth=2, replication=1, model="m")


@pytest.mark.filterwarnings("ignore:Number of distinct clusters")
def test_more_roots_than_distinct_embeddings_is_refused():
    embeddings = np.tile([1.0, 2.0, 3.0], (6, 1))
    with pytest.raises(ValueError, match="empty\\); lower k"):
        build_genesis(embeddings, k=2, eta=0.9, beta0=0.01, max_depth=2, replication=1, model="m")


class TestReadCorpus:
    def test_reads_supported_files_in_path_order(self, tmp_path):
        (tmp_path / "sub").mkdir()
        (tmp_path / "b.txt").write_text("second", encoding="utf-8")
        (tmp_path / "a.md").write_text("first", encoding="utf-8")
        (tmp_path / "sub" / "c.txt").write_text("third", encoding="utf-8")
        (tmp_path / "image.png").write_bytes(b"\x89PNG")

        assert read_corpus(tmp_path, default_registry()) == ["first", "second", "third"]

    def test_directory_without_supported_files(self, tmp_path):
        (tmp_path / "image.png").write_bytes(b"\x89PNG")
        with pytest.raises(ValueError, match="no supported files"):
            read_corpus(tmp_path, default_registry())

    def test_missing_directory(self, tmp_path):
        with pytest.raises(ValueError, match="not a directory"):
            read_corpus(tmp_path / "absent", default_registry())

    def test_unreadable_file_names_the_file(self, tmp_path):
        (tmp_path / "empty.txt").write_bytes(b"")
        with pytest.raises(UnsupportedContentError, match=r"empty\.txt: no text"):
            read_corpus(tmp_path, default_registry())

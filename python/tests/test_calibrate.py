"""Recall calibration against a node whose answers depend on the shrink
factors in a known way."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from filenest.calibrate import calibrate, depth_target
from filenest.sdk import ServiceError
from filenest.sdk.node import Match, SearchResult


class ShrinkNode:
    """Query i is the embedding (i, 0). Its exact answer maps each CID to the
    factor each depth needs to keep it: a CID is returned iff
    ``shrink[d] >= need[d]`` at every depth d."""

    def __init__(self, answers: dict[int, dict[str, tuple[float, ...]]]) -> None:
        self.answers = answers
        self.complete = True
        self.calls: list[tuple[int, tuple[float, ...], float | None]] = []

    def search(
        self,
        embedding: np.ndarray,
        *,
        threshold: float | None = None,
        limit: int = 0,
        shrink: Sequence[float] = (),
    ) -> SearchResult:
        assert limit == 0
        query = int(embedding[0])
        self.calls.append((query, tuple(shrink), threshold))
        cids = [
            cid
            for cid, need in self.answers[query].items()
            if all(s >= n for s, n in zip(shrink, need, strict=True))
        ]
        return SearchResult(tuple(Match(cid, 1.0, ()) for cid in cids), self.complete, 0)


def queries(n: int) -> np.ndarray:
    return np.array([[i, 0.0] for i in range(n)], dtype=np.float32)


@pytest.fixture
def node() -> ShrinkNode:
    # D = 2. Query 0: depth 1 needs i/10 for its i-th match. Query 1: depth 1
    # needs 0.3 for all matches, depth 2 needs 0.5 for one of ten. Query 2 has
    # no match and must be skipped.
    return ShrinkNode(
        {
            0: {f"q0-{i}": (i / 10, 0.0) for i in range(10)},
            1: {f"q1-{i}": (0.3, 0.5 if i == 0 else 0.0) for i in range(10)},
            2: {},
        }
    )


def test_binary_search_finds_the_smallest_sufficient_factor(node):
    # rho = 0.88, D = 2: rho_d = 0.94. Depth 1: R(l) = (#{i/10 <= l}/10 +
    # [l >= 0.3]) / 2 reaches 0.95 >= 0.94 first at l = 0.8. Depth 2:
    # R(0) = (1 + 0.9) / 2 = 0.95 already meets the target.
    result = calibrate(node, queries(3), max_depth=2, target_recall=0.88, tolerance=1e-3)

    assert result.depth_target == pytest.approx(0.94)
    assert 0.8 <= result.shrink[0] <= 0.8 + 1e-3
    assert result.shrink[1] == 0.0
    assert result.recall == pytest.approx((0.95, 0.95))
    assert (result.queries, result.skipped) == (2, 1)


def test_references_are_exact_and_other_depths_stay_at_one(node):
    calibrate(node, queries(3), max_depth=2, target_recall=0.88, threshold=0.7)

    references, probes = node.calls[:3], node.calls[3:]
    assert [(query, shrink) for query, shrink, _ in references] == [
        (0, (1.0, 1.0)),
        (1, (1.0, 1.0)),
        (2, (1.0, 1.0)),
    ]
    assert all(sum(factor != 1.0 for factor in shrink) == 1 for _, shrink, _ in probes)
    # the query without a reference answer is skipped after its reference
    assert {query for query, _, _ in probes} == {0, 1}
    assert {threshold for _, _, threshold in node.calls} == {0.7}


def test_target_recall_one_keeps_every_match(node):
    result = calibrate(node, queries(2), max_depth=2, target_recall=1.0)

    assert 0.9 <= result.shrink[0] <= 0.9 + 1e-3
    assert 0.5 <= result.shrink[1] <= 0.5 + 1e-3
    assert result.recall == (1.0, 1.0)


def test_incomplete_answer_is_an_error(node):
    node.complete = False
    with pytest.raises(ServiceError, match="incomplete"):
        calibrate(node, queries(2), max_depth=2, target_recall=0.9)


def test_queries_without_matches_cannot_calibrate():
    node = ShrinkNode({0: {}, 1: {}})
    with pytest.raises(ValueError, match="none of the 2 validation queries has a match"):
        calibrate(node, queries(2), max_depth=1, target_recall=0.9)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"target_recall": 0.0}, "target recall"),
        ({"target_recall": 1.5}, "target recall"),
        ({"max_depth": 0}, "max depth"),
        ({"tolerance": 0.0}, "tolerance"),
    ],
)
def test_invalid_arguments(node, kwargs, message):
    arguments = {"max_depth": 2, "target_recall": 0.9} | kwargs
    with pytest.raises(ValueError, match=message):
        calibrate(node, queries(2), **arguments)


def test_queries_must_be_a_matrix(node):
    with pytest.raises(ValueError, match="shape"):
        calibrate(node, np.zeros(2, dtype=np.float32), max_depth=2, target_recall=0.9)


@pytest.mark.parametrize(
    ("rho", "depth", "expected"), [(0.9, 1, 0.9), (0.9, 2, 0.95), (0.97, 3, 0.99), (1.0, 4, 1.0)]
)
def test_depth_target(rho, depth, expected):
    assert depth_target(rho, depth) == pytest.approx(expected)

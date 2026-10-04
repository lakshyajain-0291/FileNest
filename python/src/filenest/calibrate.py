"""Calibration tool: recall-calibrated shrink factors (paper Section 5.3).

A peer at depth d explores a tagging vector iff
phi(e_q, t) <= beta_q + lambda_d * psi. With every lambda_d = 1 the answer is
exact (Lemma 1); smaller factors prune more and may lose matches. For an
end-to-end recall target rho, each depth gets the target
rho_d = 1 - (1 - rho)/D, which by the union bound yields recall >= rho with
all calibrated factors applied together.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

from filenest.sdk import Float32Array, ServiceError
from filenest.search import SearchNode


@dataclass(frozen=True, slots=True)
class Calibration:
    """Result of a calibration run."""

    shrink: tuple[float, ...]
    """lambda*_d at index d-1: the smallest factor meeting ``depth_target``
    at depth d (to within the search tolerance, never below it)."""
    recall: tuple[float, ...]
    """Empirical recall R_d(lambda*_d) at index d-1."""
    depth_target: float
    """Per-depth target rho_d."""
    queries: int
    """Validation queries used: those whose exact answer is non-empty."""
    skipped: int
    """Validation queries skipped because their exact answer is empty."""


def depth_target(target_recall: float, max_depth: int) -> float:
    """rho_d = 1 - (1 - rho)/D, the per-depth recall that guarantees the
    end-to-end target ``rho`` by the union bound over the D depths."""
    return 1 - (1 - target_recall) / max_depth


def calibrate(
    node: SearchNode,
    queries: Float32Array,
    *,
    max_depth: int,
    target_recall: float,
    threshold: float | None = None,
    tolerance: float = 1e-3,
) -> Calibration:
    """Calibrate lambda*_d = min{lambda in [0, 1] : R_d(lambda) >= rho_d} for
    d = 1..``max_depth`` on the query embeddings ``queries`` ``(n, dim)``.

    Reference answers M(q) come from exact searches (every factor 1); a query
    with an empty reference carries no recall information and is skipped.
    R_d(lambda) is the mean over the remaining queries of
    |M_{d,lambda}(q) & M(q)| / |M(q)|, where M_{d,lambda} uses ``lambda`` at
    depth d and 1 at every other depth. R_d is non-decreasing in lambda, so
    lambda*_d is found by binary search to within ``tolerance``. Every search
    must be complete: a partial answer would understate recall, so it raises
    ``ServiceError``. ``threshold`` is the match threshold (None: the
    network default cos(beta0)).
    """
    if not 0 < target_recall <= 1:
        raise ValueError(f"target recall {target_recall}, want 0 < rho <= 1")
    if max_depth < 1:
        raise ValueError(f"max depth {max_depth}, want >= 1")
    if not 0 < tolerance < 1:
        raise ValueError(f"tolerance {tolerance}, want 0 < tolerance < 1")
    if queries.ndim != 2 or len(queries) == 0:
        raise ValueError(f"queries of shape {queries.shape}, want (n, dim) with n >= 1")

    exact = (1.0,) * max_depth
    references = []
    for query in queries:
        answer = _answer(node, query, threshold, exact)
        if answer:
            references.append((query, answer))
    if not references:
        raise ValueError(
            f"none of the {len(queries)} validation queries has a match at the threshold; "
            "use queries resembling the indexed content or a lower threshold"
        )

    def recall(depth: int, factor: float) -> float:
        shrink = list(exact)
        shrink[depth] = factor
        total = sum(
            len(_answer(node, query, threshold, shrink) & answer) / len(answer)
            for query, answer in references
        )
        return total / len(references)

    target = depth_target(target_recall, max_depth)
    found = [
        _smallest_factor(partial(recall, depth), target, tolerance) for depth in range(max_depth)
    ]
    return Calibration(
        shrink=tuple(factor for factor, _ in found),
        recall=tuple(value for _, value in found),
        depth_target=target,
        queries=len(references),
        skipped=len(queries) - len(references),
    )


def _smallest_factor(
    recall: Callable[[float], float], target: float, tolerance: float
) -> tuple[float, float]:
    """Binary search for the smallest factor in [0, 1] with
    ``recall(factor) >= target``; return it with its recall. The interval
    keeps ``recall(lo) < target <= recall(hi)``, starting from hi = 1, whose
    recall is 1 because the reference answers are the factor-1 answers."""
    at_zero = recall(0.0)
    if at_zero >= target:
        return 0.0, at_zero
    lo, hi, hi_recall = 0.0, 1.0, 1.0
    while hi - lo > tolerance:
        mid = (lo + hi) / 2
        value = recall(mid)
        if value >= target:
            hi, hi_recall = mid, value
        else:
            lo = mid
    return hi, hi_recall


def _answer(
    node: SearchNode, query: Float32Array, threshold: float | None, shrink: Sequence[float]
) -> frozenset[str]:
    """The CIDs a complete search returns."""
    result = node.search(query, threshold=threshold, shrink=shrink)
    if not result.complete:
        raise ServiceError(
            f"node returned an incomplete answer ({result.failed_branches} branches "
            "unreachable); calibration needs complete answers"
        )
    return frozenset(match.cid for match in result.matches)

"""Operations, faults and status samples: summaries and time series.

Pure functions over ``fnharness.records`` values. Series that are drawn
against time return seconds since ``start`` (the run's start), so every
chart of a run shares one x scale.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import numpy as np

from fnharness.records import FaultRecord, OpRecord, StatusRecord
from fnharness.report.logs import PeerLog

Outcome = Literal["exact", "incomplete", "silent", "failed"]
"""How a search ended, judged against the brute-force answer:

* ``exact``: the answer equals the brute-force set (recall and precision 1),
  whether or not every branch reported back;
* ``incomplete``: inexact, and the search said so (``complete`` false);
* ``silent``: inexact although the search reported itself complete;
* ``failed``: the call returned an error.
"""
OUTCOMES: tuple[Outcome, ...] = ("exact", "incomplete", "silent", "failed")

_NICE_STEPS = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600)
_CODE = re.compile(r"[A-Z][A-Z_]+")


def search_outcome(op: OpRecord) -> Outcome:
    """Classify one search (see ``Outcome``)."""
    if not op.ok:
        return "failed"
    if op.recall == 1.0 and op.precision == 1.0:
        return "exact"
    return "incomplete" if op.complete is False else "silent"


def label_group(label: str | None) -> str:
    """A search's group: its label up to the first ``:`` (``exact``,
    ``rho=0.9``, ``topic``, ``doc``), else ``unlabelled``."""
    return label.partition(":")[0] if label and ":" in label else "unlabelled"


def error_code(error: str | None) -> str:
    """The gRPC status code name at the start of an op error, else ``error``."""
    m = _CODE.match(error or "")
    return m.group(0) if m else "error"


def percentile(values: Sequence[float], q: float) -> float | None:
    """The q-th percentile (0-100, linear interpolation); None when empty."""
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def cdf_points(values: Sequence[float], points: int = 120) -> list[tuple[float, float]]:
    """Points of the empirical CDF: (value, fraction of values <= it).

    At most ``points`` order statistics, evenly spaced by rank and always
    including the minimum and the maximum, so the curve is exact at every
    point drawn.
    """
    if not values:
        return []
    ordered = np.sort(np.asarray(values, dtype=float))
    n = len(ordered)
    ranks = np.unique(np.round(np.linspace(0, n - 1, min(points, n))).astype(int))
    return [(float(ordered[i]), (int(i) + 1) / n) for i in ranks]


def int_histogram(values: Sequence[int], max_bins: int = 30) -> list[tuple[int, int, int]]:
    """Counts of integer values in equal-width bins: (low, high exclusive,
    count), at most ``max_bins`` bins from the smallest to the largest value."""
    if not values:
        return []
    lo, hi = min(values), max(values)
    width = max(1, math.ceil((hi - lo + 1) / max_bins))
    counts = Counter((v - lo) // width for v in values)
    return [
        (lo + b * width, lo + (b + 1) * width, counts.get(b, 0))
        for b in range((hi - lo) // width + 1)
    ]


def nice_bucket(duration: float, target: int = 60) -> float:
    """A round bucket width (s) giving about ``target`` buckets over ``duration``."""
    raw = max(duration, 1.0) / target
    return float(next((s for s in _NICE_STEPS if s >= raw), _NICE_STEPS[-1]))


def bucket_counts(
    times: Mapping[str, Sequence[float]], start: float, end: float, bucket: float
) -> dict[str, list[int]]:
    """Counts per key in consecutive ``bucket``-second windows from ``start``
    to ``end``. Times outside the run are clamped into the first or last
    window."""
    n = max(1, math.ceil((end - start) / bucket))
    out: dict[str, list[int]] = {}
    for key, ts in times.items():
        counts = [0] * n
        for t in ts:
            counts[min(n - 1, max(0, int((t - start) // bucket)))] += 1
        out[key] = counts
    return out


@dataclass(frozen=True, slots=True)
class DownInterval:
    """A peer's crash and, if it came back, its restart (absolute times)."""

    peer: str
    start: float
    end: float | None


def down_intervals(faults: Iterable[FaultRecord]) -> list[DownInterval]:
    """Pair every crash with the peer's next restart. A crash of a peer
    already down and a restart of a peer that is up change nothing."""
    open_since: dict[str, float] = {}
    out: list[DownInterval] = []
    for f in sorted(faults, key=lambda f: f.t):
        if f.action == "crash" and f.peer not in open_since:
            open_since[f.peer] = f.t
        elif f.action == "restart" and f.peer in open_since:
            out.append(DownInterval(f.peer, open_since.pop(f.peer), f.t))
    out.extend(DownInterval(peer, t, None) for peer, t in open_since.items())
    return sorted(out, key=lambda d: (d.start, d.peer))


def down_at(intervals: Sequence[DownInterval], t: float) -> int:
    """Number of peers down at time ``t``."""
    return sum(1 for d in intervals if d.start <= t and (d.end is None or t < d.end))


def down_steps(
    intervals: Sequence[DownInterval], start: float, end: float
) -> list[tuple[float, int]]:
    """Peers down as a step function: (seconds since start, count from then
    on), beginning at 0 and ending at the run's end."""
    changes: Counter[float] = Counter()
    for d in intervals:
        changes[d.start] += 1
        if d.end is not None:
            changes[d.end] -= 1
    points, level = [(0.0, 0)], 0
    for t in sorted(changes):
        level += changes[t]
        rel = max(0.0, t - start)
        if points[-1][0] == rel:
            points[-1] = (rel, level)
        else:
            points.append((rel, level))
    points.append((max(points[-1][0], end - start), level))
    return points


def peers_down(op: OpRecord, intervals: Sequence[DownInterval]) -> int:
    """Peers down when ``op`` started: as recorded, else from the faults."""
    return op.peers_down if op.peers_down is not None else down_at(intervals, op.t)


@dataclass(frozen=True, slots=True)
class RecallBucket:
    """Searches that started while ``down`` peers were down."""

    down: int
    searches: int
    mean_recall: float | None
    """Over searches that returned (None if every one failed)."""
    complete: float
    """Fraction reported complete (failed searches count as not complete)."""
    exact: float
    """Fraction whose answer equals the brute-force set."""


def recall_by_down(
    searches: Sequence[OpRecord], intervals: Sequence[DownInterval]
) -> list[RecallBucket]:
    """Search quality grouped by the number of peers down at the start."""
    groups: dict[int, list[OpRecord]] = defaultdict(list)
    for op in searches:
        groups[peers_down(op, intervals)].append(op)
    out = []
    for down in sorted(groups):
        ops = groups[down]
        recalls = [op.recall for op in ops if op.ok and op.recall is not None]
        out.append(
            RecallBucket(
                down=down,
                searches=len(ops),
                mean_recall=sum(recalls) / len(recalls) if recalls else None,
                complete=sum(1 for op in ops if op.ok and op.complete) / len(ops),
                exact=sum(1 for op in ops if search_outcome(op) == "exact") / len(ops),
            )
        )
    return out


@dataclass(frozen=True, slots=True)
class PeerLoad:
    """A peer's latest status sample taken while it was alive."""

    peer: str
    t: float
    hosted_nodes: int | None
    hosted_entries: int | None
    root_vectors: int | None
    connected_peers: int | None


def latest_load(status: Iterable[StatusRecord]) -> dict[str, PeerLoad]:
    """Each peer's last live sample (peers never sampled alive are absent)."""
    out: dict[str, PeerLoad] = {}
    for s in status:
        if s.alive and (s.peer not in out or s.t >= out[s.peer].t):
            out[s.peer] = PeerLoad(
                s.peer, s.t, s.hosted_nodes, s.hosted_entries, s.root_vectors, s.connected_peers
            )
    return out


def sampling_interval(status: Iterable[StatusRecord]) -> float:
    """The median gap between a peer's consecutive samples (s, at least 0.5)."""
    times: dict[str, list[float]] = defaultdict(list)
    for s in status:
        times[s.peer].append(s.t)
    gaps = [b - a for ts in map(sorted, times.values()) for a, b in pairwise(ts) if b > a]
    return max(0.5, round(float(np.median(gaps)), 1)) if gaps else 2.0


def connected_series(
    status: Sequence[StatusRecord], machine_of: Mapping[str, str], start: float
) -> dict[str, list[tuple[float, int, float, int]]]:
    """Connected peers over time per machine: for each sampling window,
    (window centre in s since start, min, median, max) over the machine's
    live peers that reported a count."""
    step = sampling_interval(status)
    windows: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for s in status:
        if s.alive and s.connected_peers is not None and s.peer in machine_of:
            windows[machine_of[s.peer]][int((s.t - start) // step)].append(s.connected_peers)
    return {
        machine: [
            ((w + 0.5) * step, min(v), float(np.median(v)), max(v))
            for w, v in sorted(by_window.items())
        ]
        for machine, by_window in sorted(windows.items())
    }


@dataclass(frozen=True, slots=True)
class RunSummary:
    """The headline numbers of one run."""

    docs_indexed: int
    """Index calls that indexed a new document."""
    duplicates: int
    """Calls whose outcome was ``duplicate``."""
    index_failed: int
    searches: int
    outcomes: dict[str, int]
    """Searches per ``Outcome``."""
    complete: int
    """Searches that returned and reported complete."""
    mean_recall: float | None
    search_p50: float | None
    search_p95: float | None
    index_p50: float | None
    index_p95: float | None
    crashes: int
    restarts: int
    max_down: int
    errors: int
    """Calls of any kind that returned an error."""
    errors_by_code: dict[str, int]
    """``"<op> <code>"`` -> count, most frequent first."""

    @property
    def exact_frac(self) -> float | None:
        """Exact searches over all searches."""
        return self.outcomes["exact"] / self.searches if self.searches else None

    @property
    def complete_frac(self) -> float | None:
        """Complete searches over all searches."""
        return self.complete / self.searches if self.searches else None


def summarize(
    ops: Sequence[OpRecord], faults: Sequence[FaultRecord], intervals: Sequence[DownInterval]
) -> RunSummary:
    """Headline numbers of a run."""
    searches = [op for op in ops if op.op == "search"]
    index_ok = [op for op in ops if op.op == "index" and op.ok]
    recalls = [op.recall for op in searches if op.ok and op.recall is not None]
    search_ms = [op.latency_ms for op in searches if op.ok]
    index_ms = [op.latency_ms for op in index_ok]
    outcomes = Counter(search_outcome(op) for op in searches)
    errors = Counter(f"{op.op} {error_code(op.error)}" for op in ops if not op.ok)
    return RunSummary(
        docs_indexed=sum(1 for op in index_ok if op.status != "duplicate"),
        duplicates=sum(1 for op in ops if op.ok and op.status == "duplicate"),
        index_failed=sum(1 for op in ops if op.op == "index" and not op.ok),
        searches=len(searches),
        outcomes={o: outcomes.get(o, 0) for o in OUTCOMES},
        complete=sum(1 for op in searches if op.ok and op.complete),
        mean_recall=sum(recalls) / len(recalls) if recalls else None,
        search_p50=percentile(search_ms, 50),
        search_p95=percentile(search_ms, 95),
        index_p50=percentile(index_ms, 50),
        index_p95=percentile(index_ms, 95),
        crashes=sum(1 for f in faults if f.action == "crash"),
        restarts=sum(1 for f in faults if f.action == "restart"),
        max_down=max((v for _, v in down_steps(intervals, 0.0, 0.0)), default=0),
        errors=sum(errors.values()),
        errors_by_code=dict(errors.most_common()),
    )


@dataclass(frozen=True, slots=True)
class LogType:
    """Warnings or errors with the same level and message across a run."""

    level: str
    msg: str
    count: int
    peers: list[str]
    """Peers that logged it, most frequent first."""
    first: float
    last: float
    top_err: str
    """The most frequent ``err`` value (peer IDs replaced by names), or empty."""
    top_err_count: int

    @property
    def key(self) -> str:
        """``"<level> <msg>"``, the type's name in the page."""
        return f"{self.level} {self.msg}"


def peer_id_pattern(names: Mapping[str, str]) -> re.Pattern[str] | None:
    """A pattern matching any of the peer IDs in ``names`` (ID -> name)."""
    ids = sorted(names, key=len, reverse=True)
    return re.compile("|".join(re.escape(i) for i in ids)) if ids else None


def log_types(
    logs: Mapping[str, PeerLog],
    names: Mapping[str, str],
    levels: tuple[str, ...] = ("WARN", "ERROR"),
) -> list[LogType]:
    """Group log records at ``levels`` by (level, message), most frequent
    first. ``names`` maps peer IDs to names, to make error texts readable
    and comparable across runs."""
    pattern = peer_id_pattern(names)
    times: dict[tuple[str, str], list[float]] = defaultdict(list)
    peers: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    errs: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for peer, log in logs.items():
        for line in log.lines:
            if line.level not in levels or line.t is None:
                continue
            key = (line.level, line.msg)
            times[key].append(line.t)
            peers[key][peer] += 1
            if err := line.attrs.get("err"):
                errs[key][pattern.sub(lambda m: names[m.group(0)], err) if pattern else err] += 1
    out = []
    for key, ts in times.items():
        top = errs[key].most_common(1)
        out.append(
            LogType(
                level=key[0],
                msg=key[1],
                count=len(ts),
                peers=[p for p, _ in peers[key].most_common()],
                first=min(ts),
                last=max(ts),
                top_err=top[0][0] if top else "",
                top_err_count=top[0][1] if top else 0,
            )
        )
    return sorted(out, key=lambda lt: (-lt.count, lt.key))


def log_times(
    logs: Mapping[str, PeerLog], levels: tuple[str, ...] = ("WARN", "ERROR")
) -> dict[str, list[float]]:
    """Times of the records at ``levels``, by ``"<level> <msg>"``."""
    out: dict[str, list[float]] = defaultdict(list)
    for log in logs.values():
        for line in log.lines:
            if line.level in levels and line.t is not None:
                out[f"{line.level} {line.msg}"].append(line.t)
    return dict(out)

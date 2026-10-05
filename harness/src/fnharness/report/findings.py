"""Plain-language findings, computed from a run's numbers.

Each finding is one sentence with a level: ``ok`` (the system did what the
paper promises), ``info`` (context), ``warn`` (degraded but reported) or
``critical`` (wrong answers or failures). Only findings the data supports
are produced; a run without traces gets no trace-derived findings.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from fnharness.records import OpRecord
from fnharness.report.analysis import (
    DownInterval,
    LogType,
    PeerLoad,
    RunSummary,
    peers_down,
    search_outcome,
)

Level = Literal["ok", "info", "warn", "critical"]


@dataclass(frozen=True, slots=True)
class Finding:
    level: Level
    text: str


def pct(x: float) -> str:
    """A fraction as a percentage with one decimal (``93.3%``)."""
    return f"{x * 100:.1f}%"


def ms(x: float) -> str:
    """Milliseconds, with thousands separators above 100 ms."""
    return f"{x:,.0f} ms" if x >= 100 else f"{x:.1f} ms"


def plural(n: int, word: str, many: str | None = None) -> str:
    """``1 search``, ``3 searches``."""
    return f"{n:,} {word if n == 1 else (many or word + 's')}"


def were_down(n: int) -> str:
    """``1 peer was down``, ``3 peers were down``."""
    return f"{plural(n, 'peer')} {'was' if n == 1 else 'were'} down"


def search_findings(
    summary: RunSummary, searches: Sequence[OpRecord], intervals: Sequence[DownInterval]
) -> list[Finding]:
    """Exactness, completeness and their relation to peers down."""
    out: list[Finding] = []
    n = summary.searches
    if n == 0:
        return out
    exact = summary.outcomes["exact"]
    out.append(
        Finding(
            "ok" if exact == n else "warn",
            f"{exact:,} of {plural(n, 'search', 'searches')} ({pct(exact / n)}) returned exactly "
            "the brute-force answer.",
        )
    )
    by_outcome: dict[str, list[int]] = {}
    for op in searches:
        by_outcome.setdefault(search_outcome(op), []).append(peers_down(op, intervals))
    if downs := by_outcome.get("incomplete"):
        k, low = len(downs), min(downs)
        where = (
            f"all while at least {were_down(low)}"
            if low > 0
            else f"{sum(1 for d in downs if d == 0):,} of them with no peer down"
        )
        out.append(Finding("warn", f"{plural(k, 'search', 'searches')} ended incomplete, {where}."))
    if downs := by_outcome.get("silent"):
        recalls = [
            op.recall for op in searches if search_outcome(op) == "silent" and op.recall is not None
        ]
        mean = f" (mean recall {np.mean(recalls):.2f})" if recalls else ""
        out.append(
            Finding(
                "critical",
                f"{plural(len(downs), 'search', 'searches')} reported complete but missed or added "
                f"answers{mean}; {sum(1 for d in downs if d > 0):,} started with peers down.",
            )
        )
    if downs := by_outcome.get("failed"):
        out.append(
            Finding("critical", f"{plural(len(downs), 'search', 'searches')} returned an error.")
        )
    if summary.max_down > 0:
        out.append(_threshold(searches, intervals))
    return out


def _threshold(searches: Sequence[OpRecord], intervals: Sequence[DownInterval]) -> Finding:
    """The largest number of peers down up to which every search that
    returned was exact (errors are reported on their own)."""
    worst: dict[int, list[OpRecord]] = {}
    for op in searches:
        if op.ok:  # errors are reported on their own
            worst.setdefault(peers_down(op, intervals), []).append(op)
    if not worst:
        return Finding("critical", "No search returned.")
    safe = -1
    for down in sorted(worst):
        if any(search_outcome(op) != "exact" for op in worst[down]):
            break
        safe = down
    beyond = [op for d, ops in worst.items() if d > safe for op in ops]
    if not beyond:
        return Finding(
            "ok", f"Every search was exact with up to {plural(max(worst), 'peer')} down."
        )
    recalls = [op.recall for op in beyond if op.ok and op.recall is not None]
    mean = f"mean recall was {np.mean(recalls):.3f}" if recalls else "no search returned"
    exact = sum(1 for op in beyond if search_outcome(op) == "exact")
    tally = f"{exact:,} of {plural(len(beyond), 'search', 'searches')} were exact"
    if safe < 0:
        lowest = min(worst)
        when = f"while {were_down(lowest)}" if lowest else "with no peer down"
        return Finding("warn", f"Searches were inexact already {when}: {mean}; {tally}.")
    lead = (
        "Every search was exact while no peer was down"
        if safe == 0
        else f"Every search was exact while at most {were_down(safe)}"
    )
    return Finding("warn", f"{lead}; with {safe + 1} or more down, {mean} and {tally}.")


def findings(
    *,
    summary: RunSummary,
    searches: Sequence[OpRecord],
    intervals: Sequence[DownInterval],
    log_types: Sequence[LogType],
    starts: Mapping[str, int],
    failovers: Mapping[str, int],
    traced: bool,
    load: Mapping[str, PeerLoad],
    matrix: Mapping[str, Any],
) -> list[Finding]:
    """Every finding of a run, most important first within each topic.

    ``starts`` is the number of process starts per peer seen in the logs,
    ``failovers`` the trace's failovers per protocol, ``matrix`` the
    ``flows.machine_matrix`` of delivered messages.
    """
    out = search_findings(summary, searches, intervals)
    if summary.docs_indexed or summary.index_failed:
        text = f"{plural(summary.docs_indexed, 'document')} indexed"
        if summary.duplicates:
            text += f", {plural(summary.duplicates, 'duplicate')} detected"
        if summary.index_p95 is not None:
            text += f"; 95% of index calls finished within {ms(summary.index_p95)}"
        out.append(Finding("info", text + "."))
    if summary.errors:
        top = ", ".join(f"{n:,} {code}" for code, n in list(summary.errors_by_code.items())[:3])
        out.append(Finding("critical", f"{plural(summary.errors, 'call')} failed: {top}."))
    if traced:
        if failovers:
            parts = ", ".join(f"{p} {n:,}" for p, n in failovers.items())
            total = sum(failovers.values())
            out.append(
                Finding("info", f"{plural(total, 'replica failover')} in the trace ({parts}).")
            )
        elif summary.crashes:
            out.append(Finding("info", "No replica failover appears in the trace."))
        out.extend(_traffic(matrix))
    if log_types:
        lt = log_types[0]
        text = (
            f"Most frequent {'warning' if lt.level == 'WARN' else 'error'}: “{lt.msg}”, "
            f"{plural(lt.count, 'time')} from {plural(len(lt.peers), 'peer')}"
        )
        if lt.top_err:
            text += f"; most often “{_clip(lt.top_err)}”"
        out.append(Finding("warn" if lt.level == "WARN" else "critical", text + "."))
    seen = sum(max(0, s - 1) for s in starts.values())
    if starts and seen != summary.restarts:
        out.append(
            Finding(
                "warn",
                f"The logs show {plural(seen, 'restart')} but the fault log has "
                f"{summary.restarts:,}.",
            )
        )
    entries = {p: v.hosted_entries for p, v in load.items() if v.hosted_entries is not None}
    if entries:
        busiest = max(entries, key=lambda p: (entries[p], p))
        values = list(entries.values())
        out.append(
            Finding(
                "info",
                f"Hosted entries per peer ranged from {min(values):,} to {max(values):,} "
                f"(median {np.median(values):,.0f}); {busiest} held the most.",
            )
        )
    return out


def _traffic(matrix: Mapping[str, Any]) -> list[Finding]:
    """Share of delivered messages that crossed machines."""
    cols: list[str] = matrix["cols"]
    totals = [sum(row[i] for row in matrix["cells"]) for i in range(len(cols))]
    network = sum(t for c, t in zip(cols, totals, strict=True) if c != "same peer")
    crossed = {
        c: t
        for c, t in zip(cols, totals, strict=True)
        if c != "same peer" and c.split("→")[0] != c.split("→")[1]
    }
    if not network or not crossed:
        return []
    parts = ", ".join(f"{c} {n:,}" for c, n in crossed.items())
    return [
        Finding(
            "info",
            f"{pct(sum(crossed.values()) / network)} of messages between peers crossed "
            f"machines ({parts}).",
        )
    ]


def _clip(text: str, limit: int = 110) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"

"""The HTML page: static text and tables here, charts in ``assets/report.js``.

Everything a reader needs at rest (topology, the runs table, findings,
percentile and log tables) is rendered as HTML, so it shows before or
without the chart library. Charts are placeholders (``<div class="plot"
data-chart=...>``) that the script fills from the embedded JSON.

The default output is page content for a claude.ai Artifact (no doctype,
``html``, ``head`` or ``body``: the host adds them); ``standalone`` wraps the
same content in a full document for opening as a local file.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from html import escape
from importlib.resources import files
from typing import Any

from fnharness.report.dataset import (
    RunReport,
    comparison_groups,
    page_data,
    run_labels,
)
from fnharness.report.findings import Finding

TITLE = "FileNest Fault Lab"
ECHARTS = "https://cdnjs.cloudflare.com/ajax/libs/echarts/5.6.0/echarts.min.js"
FONTS = (
    "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500"
    "&family=IBM+Plex+Sans+Condensed:wght@500;600&family=IBM+Plex+Sans:wght@400;500;600"
    "&display=swap"
)
DASH = "\u2013"
"""En dash: missing values and ranges."""
_LEVEL_LABEL = {"ok": "ok", "info": "note", "warn": "warning", "critical": "critical"}
_ICONS = {
    "ok": '<circle cx="7" cy="7" r="7" fill="var(--ok)"/>'
    '<path d="M3.8 7.3l2.1 2.1 4.3-4.6" stroke="#fff" stroke-width="1.7" fill="none"/>',
    "info": '<circle cx="7" cy="7" r="6.2" fill="none" stroke="var(--muted)" stroke-width="1.6"/>'
    '<path d="M7 6v4.2M7 3.6v.9" stroke="var(--muted)" stroke-width="1.6"/>',
    "warn": '<path d="M7 .6l6.8 12.6H.2z" fill="var(--warn)"/>'
    '<path d="M7 5v4M7 10.4v1.1" stroke="#1d1d1b" stroke-width="1.6"/>',
    "critical": '<rect x="1" y="1" width="12" height="12" rx="2" fill="var(--crit)"/>'
    '<path d="M4.4 4.4l5.2 5.2M9.6 4.4l-5.2 5.2" stroke="#fff" stroke-width="1.7"/>',
}


def asset(name: str) -> str:
    """Text of a file in ``fnharness/report/assets``."""
    return (files("fnharness.report") / "assets" / name).read_text(encoding="utf-8")


def h(value: object) -> str:
    """HTML-escaped text."""
    return escape(str(value), quote=True)


def pct(x: float | None) -> str:
    return DASH if x is None else f"{x * 100:.1f}%"


def num(x: float | None, digits: int = 0) -> str:
    return DASH if x is None else f"{x:,.{digits}f}"


def ms(x: float | None) -> str:
    """Milliseconds without the unit (the column header carries it)."""
    return DASH if x is None else (f"{x:,.0f}" if x >= 100 else f"{x:.1f}")


def duration(seconds: float) -> str:
    """``10 min 12 s``."""
    m, s = divmod(round(seconds), 60)
    return f"{m} min {s} s" if m else f"{s} s"


def clock(t: float) -> str:
    """Unix seconds as a UTC timestamp."""
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%d %H:%M UTC")


def json_script(data: Any) -> str:
    """``data`` as an inert JSON script element (``</`` escaped)."""
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    text = text.replace("</", "<\\/")
    return f'<script type="application/json" id="fn-data">{text}</script>'


def table(head: Sequence[str], rows: Sequence[Sequence[str]], cls: str = "") -> str:
    """A table in its own horizontal scroller. Cells are HTML, wrapped in a
    ``<td>`` unless they already are one; a header starting with ``~`` marks
    a left-aligned text column."""
    classes = ["text" if c.startswith("~") else "" for c in head]
    ths = "".join(
        f'<th scope="col" class="{k}">{h(c.lstrip("~"))}</th>'
        for c, k in zip(head, classes, strict=True)
    )
    trs = "".join(
        "<tr>"
        + "".join(
            c if c.startswith("<td") else f'<td class="{k}">{c}</td>'
            for c, k in zip(r, classes, strict=True)
        )
        + "</tr>"
        for r in rows
    )
    return (
        f'<div class="table-wrap"><table class="{cls}"><thead><tr>{ths}</tr></thead>'
        f"<tbody>{trs}</tbody></table></div>"
    )


def finding_list(items: Sequence[Finding]) -> str:
    """Findings with a status icon and label."""
    if not items:
        return '<p class="empty">Nothing to report: the run recorded no operations.</p>'
    lis = "".join(
        f'<li><svg viewBox="0 0 14 14" aria-hidden="true">{_ICONS[f.level]}</svg>'
        f'<span class="lvl">{_LEVEL_LABEL[f.level]}</span>'
        f'<span class="txt"><span class="sr">{_LEVEL_LABEL[f.level]}: </span>'
        f"{h(f.text)}</span></li>"
        for f in items
    )
    return f'<ul class="findings">{lis}</ul>'


def sparkline(steps: Sequence[Sequence[float]], length: float, label: str) -> str:
    """Peers down over the run as a step line, drawn to scale (width = run
    length, height = 0 to the maximum)."""
    w, ht = 120.0, 22.0
    top = max((s[1] for s in steps), default=0) or 1

    def x(t: float) -> float:
        return round(1 + (w - 2) * t / max(length, 1e-9), 1)

    def y(v: float) -> float:
        return round(ht - 1 - (ht - 2) * v / top, 1)

    d = f"M{x(0)},{y(0)}"
    for t, v in steps:
        d += f"H{x(t)}V{y(v)}"
    d += f"H{x(length)}"
    return (
        f'<svg class="spark" width="{w:.0f}" height="{ht:.0f}" viewBox="0 0 {w:.0f} {ht:.0f}" '
        f'role="img" aria-label="{h(label)}"><path d="M1,{ht - 1}H{w - 1}" stroke="var(--axis)" '
        f'stroke-width="1"/><path d="{d}" fill="none" stroke="var(--ink-2)" '
        'stroke-width="1.5"/></svg>'
    )


def plot(kind: str, run: str = "", **attrs: str) -> str:
    """A chart placeholder the script fills."""
    extra = "".join(f' data-{k}="{h(v)}"' for k, v in attrs.items())
    return f'<div class="plot" data-chart="{kind}" data-run="{h(run)}"{extra}></div>'


def block(anchor: str, title: str, note: str, body: str) -> str:
    """A titled section with an explanation."""
    return (
        f'<section class="block" id="{h(anchor)}"><header><h3>{h(title)}</h3>'
        f'<p class="note">{note}</p></header>{body}</section>'
    )


# ---------------------------------------------------------------- overview


def topology(reports: Sequence[RunReport]) -> str:
    """Machines and peers of the first run, with bootstrap and relay peers
    from the first run whose parameters list them (``bootstrap``,
    ``relays``; runs recorded before those parameters existed lack them)."""
    m = reports[0].manifest
    params = next(
        (r.manifest.parameters for r in reports if "bootstrap" in r.manifest.parameters),
        m.parameters,
    )
    roles = {
        "B": set(params.get("bootstrap") or []),
        "R": set(params.get("relays") or []),
    }
    titles = {"B": "bootstrap", "R": "relay"}
    by_machine: dict[str, list[str]] = {}
    for p in m.peers:
        by_machine.setdefault(p.machine, []).append(p.name)
    cols = []
    for machine, peers in sorted(by_machine.items()):
        chips = "".join(
            f'<span class="chip">{h(p)}'
            + "".join(f'<b title="{titles[r]}">{r}</b>' for r in roles if p in roles[r])
            + "</span>"
            for p in peers
        )
        offset = m.clock_offsets.get(machine)
        clock_note = "" if offset is None else f" · clock offset {offset * 1000:+,.0f} ms"
        sw = machine if machine in ("server", "laptop") else "other"
        cols.append(
            f'<div class="machine"><h3><span class="swatch sw-{sw}"></span>'
            f"{h(machine.title())}</h3>"
            f'<p class="small">{len(peers)} peers{clock_note}</p>'
            f'<div class="chips">{chips}</div></div>'
        )
    if roles["B"] or roles["R"]:
        key = (
            f"<b>B</b> bootstrap peer ({h(', '.join(sorted(roles['B'])) or 'none')})"
            f" · <b>R</b> relay peer ({h(', '.join(sorted(roles['R'])) or 'none')})."
        )
    else:
        key = "Bootstrap and relay peers are not recorded in this run's parameters."
    differs = [
        r.manifest.run_id
        for r in reports[1:]
        if [(p.name, p.machine) for p in r.manifest.peers] != [(p.name, p.machine) for p in m.peers]
    ]
    note = f" Runs {h(', '.join(differs))} used a different set of peers." if differs else ""
    return f'<div class="machines">{"".join(cols)}</div><p class="small">{key}{note}</p>'


def runs_table(reports: Sequence[RunReport], labels: Mapping[str, str]) -> str:
    rows = []
    for r in reports:
        s = r.summary
        steps = r.chart["downSteps"]
        rows.append(
            [
                f'<a href="#{h(r.token)}">{h(labels[r.token])}</a>',
                h(r.manifest.scenario),
                h(r.manifest.seed),
                num(s.docs_indexed),
                num(s.searches),
                pct(s.exact_frac),
                pct(s.complete_frac),
                num(s.mean_recall, 3),
                f"{ms(s.search_p50)} / {ms(s.search_p95)}",
                f"{ms(s.index_p50)} / {ms(s.index_p95)}",
                f"{s.crashes} / {s.restarts}",
                sparkline(steps, r.duration, f"Peers down over the run, at most {s.max_down}")
                + f'<span class="sr">at most {s.max_down} down</span>',
                num(s.errors),
            ]
        )
    head = [
        "~Run",
        "Scenario",
        "Seed",
        "Docs",
        "Queries",
        "Exact",
        "Complete",
        "Mean recall",
        "Search p50 / p95 (ms)",
        "Index p50 / p95 (ms)",
        "Crashes / restarts",
        "~Peers down over time",
        "Failed calls",
    ]
    return table(head, rows)


def overview(reports: Sequence[RunReport], labels: Mapping[str, str]) -> str:
    m = reports[0].manifest
    machines = sorted({p.machine for p in m.peers})
    findings = "".join(
        f'<div><h3><a href="#{h(r.token)}">{h(labels[r.token])}</a>'
        f'<span class="small"> · {h(r.manifest.description or r.manifest.scenario)}</span></h3>'
        f"{finding_list(r.findings)}</div>"
        for r in reports
    )
    return (
        '<section class="tab" id="overview">'
        + block(
            "overview-topology",
            "Topology",
            f"{len(m.peers)} filenestd peers on {len(machines)} machines, each its own process "
            "with its own identity, ports and log. Colors mark the machine in every chart.",
            topology(reports),
        )
        + block(
            "overview-runs",
            "Runs",
            "Exact: the answer equals the brute-force set. Complete: the search reported that "
            "every branch answered. Latencies are over successful calls.",
            runs_table(reports, labels),
        )
        + block(
            "overview-findings",
            "Findings",
            "Computed from each run's records, logs and traces.",
            f'<div class="run-findings">{findings}</div>',
        )
        + "</section>"
    )


# ---------------------------------------------------------------- one run


def params_list(params: Mapping[str, Any]) -> str:
    items = []
    for k, v in params.items():
        text = v if isinstance(v, str) else json.dumps(v, separators=(",", ":"))
        if len(text) > 90:
            text = text[:89] + "…"
        items.append(f"<div><dt>{h(k)}</dt><dd>{h(text)}</dd></div>")
    return f'<dl class="params">{"".join(items)}</dl>' if items else ""


def stat(label: str, value: str, unit: str = "", sub: str = "") -> str:
    u = f'<span class="unit">{h(unit)}</span>' if unit else ""
    return (
        f'<div class="stat"><span class="label">{h(label)}</span>'
        f'<span class="value">{h(value)}{u}</span><span class="sub">{h(sub)}</span></div>'
    )


def run_stats(r: RunReport) -> str:
    s = r.summary
    exact = f"{s.outcomes['exact']:,} of {s.searches:,} searches" if s.searches else "no searches"
    return (
        '<div class="stats">'
        + "".join(
            [
                stat("Exact answers", pct(s.exact_frac), sub=exact),
                stat(
                    "Complete", pct(s.complete_frac), sub=f"{s.outcomes['silent']:,} silent misses"
                ),
                stat("Mean recall", num(s.mean_recall, 3), sub="vs brute force"),
                stat("Search p95", ms(s.search_p95), "ms", f"p50 {ms(s.search_p50)} ms"),
                stat("Index p95", ms(s.index_p95), "ms", f"{s.docs_indexed:,} documents"),
                stat(
                    "Faults",
                    f"{s.crashes}",
                    " crashes",
                    f"{s.restarts} restarts · max {s.max_down} down",
                ),
                stat("Failed calls", f"{s.errors:,}", sub=f"{s.index_failed:,} index"),
            ]
        )
        + "</div>"
    )


def latency_block(r: RunReport) -> str:
    rows = [
        [h(k), num(v["n"]), ms(v["p50"]), ms(v["p95"]), ms(v["p99"]), ms(v["max"])]
        for k, v in r.latency.items()
    ]
    body = '<figure class="chart">' + plot("cdf", r.token) + "</figure>"
    if rows:
        body += table(["~Operation", "Calls", "p50 (ms)", "p95 (ms)", "p99 (ms)", "max (ms)"], rows)
    return block(
        f"{r.token}-latency",
        "Latency by operation",
        "Share of successful calls finished within a given time (log scale).",
        body,
    )


def recall_block(r: RunReport) -> str:
    k_r = r.manifest.parameters.get("k_r")
    rule = (
        f" With k_r = {h(k_r)}, answers should stay exact while no replica set loses all "
        f"{h(k_r)} replicas."
        if k_r
        else ""
    )
    rows = [
        [str(b.down), num(b.searches), num(b.mean_recall, 3), pct(b.complete), pct(b.exact)]
        for b in r.recall
    ]
    body = '<figure class="chart">' + plot("recall", r.token) + "</figure>"
    if rows:
        body += table(["Peers down", "Searches", "Mean recall", "Complete", "Exact"], rows)
    return block(
        f"{r.token}-recall",
        "Search quality by peers down",
        "Searches grouped by how many peers were down when they started." + rule,
        body,
    )


def load_block(r: RunReport) -> str:
    machine = {p.name: p.machine for p in r.manifest.peers}
    rows = [
        [h(p), h(machine.get(p, "")), num(n), num(e), num(rv), num(c)]
        for p, n, e, rv, c in r.chart["load"]
    ]
    details = ""
    if rows:
        details = (
            "<details><summary>Show the numbers</summary>"
            + table(
                ["~Peer", "~Machine", "Hosted nodes", "Entries", "Root vectors", "Connected"],
                rows,
            )
            + "</details>"
        )
    return block(
        f"{r.token}-load",
        "Load per peer",
        "Each peer's latest status sample while alive, sorted by hosted entries. Every tagging "
        "vector is held by k_r peers, so the totals are k_r times the hierarchy.",
        '<figure class="chart">' + plot("load", r.token) + "</figure>" + details,
    )


def logs_block(r: RunReport) -> str:
    start = r.manifest.started
    rows = [
        [
            h(lt.level),
            f'<td class="wrap mono">{h(lt.msg)}</td>',
            num(lt.count),
            h(", ".join(lt.peers[:6]) + (f" +{len(lt.peers) - 6}" if len(lt.peers) > 6 else "")),
            f"{lt.first - start:,.0f}{DASH}{lt.last - start:,.0f}",
            f'<td class="wrap"><span class="mono">{h(lt.top_err)}</span>'
            + (f" ({lt.top_err_count:,} times)" if lt.top_err else "")
            + "</td>",
        ]
        for lt in r.log_types
    ]
    body = '<figure class="chart">' + plot("logs", r.token) + "</figure>"
    if rows:
        body += table(
            ["~Level", "~Message", "Count", "~Peers", "Seen (s)", "~Most frequent error"], rows
        )
    return block(
        f"{r.token}-logs",
        "Warnings and errors in peer logs",
        f"Warning and error records across all peers, by message, per {r.chart['bucket']:g} s. "
        "Messages beyond the five most frequent in the report are summed as Other.",
        body,
    )


def traffic_blocks(r: RunReport) -> str:
    t = r.token
    if not r.traced:
        return block(
            f"{t}-traffic",
            "Protocol traffic",
            "This run has no trace records (filenestd ran without -trace), so message flows, "
            "fan-out trees and insertion paths are not available.",
            "",
        )
    q = r.query_cost
    tiles = ""
    if q:
        share = f"{pct(q['share'])} of the hierarchy" if "share" in q else ""
        tiles = (
            '<div class="tiles">'
            + "".join(
                [
                    stat("Nodes visited", num(q["evals"]), sub=share or "median per query"),
                    stat("QUERY sends", num(q["sends"]), sub="median, retries included"),
                    stat("RESULTs", num(q["results"]), sub="median per query"),
                    stat("Messages", num(q["messages"]), sub=f"median · max {q['max']:,.0f}"),
                ]
            )
            + "</div>"
        )
    depth_rows = [
        [
            "all" if v["depth"] == 0 else str(v["depth"]),
            num(v["size"]),
            num(v["median"], 1),
            num(v["p90"], 1),
            pct(v["share"]),
        ]
        for v in r.visits
    ]
    depth_table = (
        table(
            ["Depth", "Tagging vectors", "Visited per query (median)", "p90", "Share (median)"],
            depth_rows,
        )
        if depth_rows
        else ""
    )
    visited = block(
        f"{t}-visited",
        "Nodes visited per query",
        "Tagging vectors each query evaluated (one query.eval each), against the hierarchy "
        "built by the run's insertions. Covering-radius pruning keeps this a small share of "
        "the hierarchy; shrink factors below 1 lower it further.",
        tiles
        + '<div class="duo"><figure class="chart"><h3>Distribution</h3>'
        + plot("visited", t)
        + '</figure><figure class="chart"><h3>Recall against nodes visited</h3>'
        + plot("tradeoff", t)
        + "</figure></div>"
        + depth_table
        + group_table(r),
    )
    hops = block(
        f"{t}-hops",
        "INDEX hops per insertion",
        "INDEX deliveries from root to leaf, one per depth when nothing fails; insertions "
        "that needed a failover on the way are stacked on top.",
        '<figure class="chart">' + plot("hops", t) + "</figure>",
    )
    failovers = block(
        f"{t}-failovers",
        "Failovers over time",
        f"Each time a sender got no acknowledgment from one replica and tried the next, by "
        f"protocol, per {r.chart['bucket']:g} s. Red lines mark crashes.",
        '<figure class="chart">' + plot("failovers", t) + "</figure>",
    )
    mx = r.matrix
    rows = []
    for kind, cells in zip(mx["kinds"], mx["cells"], strict=True):
        total = max(1, sum(cells))
        tds = [
            f'<td class="cell">{c:,}<span class="bar" style="--v:{c / total:.3f}"></span>'
            f'<span class="sr"> ({pct(c / total)} of the row)</span></td>'
            for c in cells
        ]
        rows.append([h(kind), *tds, f"{sum(cells):,}"])
    heat = table(["~Message", *mx["cols"], "Total"], rows, cls="heat")
    matrix = block(
        f"{t}-matrix",
        "Messages between machines",
        "Messages delivered between peers by kind and direction, each counted once from the "
        "trace; the bar under each count is its share of the row. Same peer: deliveries a "
        "peer made to itself because it is in the key's replica set.",
        heat if mx["kinds"] else '<p class="empty">No delivered messages in the trace.</p>',
    )
    return (
        visited
        + f'<div class="duo">{hops}{failovers}</div>'
        + matrix
        + fanout_block(r)
        + path_block(r)
    )


def group_table(r: RunReport) -> str:
    """Searches by label prefix, when a run has more than one group (S6
    labels exact searches ``exact:`` and calibrated ones ``rho=0.9:``)."""
    if len(r.groups) < 2:
        return ""
    rows = [
        [
            f'<span class="mono">{h(g["group"])}</span>',
            num(g["searches"]),
            pct(g["exact"]),
            pct(g["complete"]),
            num(g["recall"], 3),
            ms(g["p50"]),
            num(g["visited"]),
            pct(g["share"]),
            num(g["messages"]),
        ]
        for g in r.groups
    ]
    head = [
        "~Search group",
        "Searches",
        "Exact",
        "Complete",
        "Mean recall",
        "p50 (ms)",
        "Nodes visited",
        "Share",
        "Messages",
    ]
    return (
        '<h3>By search group</h3><p class="note">Searches grouped by the prefix of their '
        "label; nodes visited, share of the hierarchy and messages are medians over the "
        "searches matched to a trace.</p>" + table(head, rows)
    )


def fanout_block(r: RunReport) -> str:
    t = r.token
    trees = r.chart["trees"]
    if not trees:
        return block(f"{t}-fanout", "Query fan-out", "No traced query to show.", "")
    options = "".join(
        f'<option value="{i}">{h(_tree_label(x))}</option>' for i, x in enumerate(trees)
    )
    legend = (
        '<div class="legend-line"><span><span class="swatch sw-server"></span>server peer</span>'
        '<span><span class="swatch sw-laptop"></span>laptop peer</span>'
        "<span>◆ reached after a failover</span>"
        '<span><span class="swatch" style="background:var(--crit)"></span>'
        "no replica acknowledged</span>"
        '<span><span class="swatch" style="border:2px solid var(--axis)"></span>'
        "peer held no state</span>"
        "</div>"
    )
    body = (
        f'<div class="controls"><label for="{t}-tree-select">Query</label>'
        f'<select id="{t}-tree-select" data-trees="{h(t)}" data-summary="{t}-tree-summary">'
        f"{options}</select></div>"
        f'<div class="summary-line" id="{t}-tree-summary"></div>{legend}'
        f'<div class="plot-wide">{plot("tree", t, select=f"{t}-tree-select")}</div>'
    )
    return block(
        f"{t}-fanout",
        "Query fan-out",
        f"Client, then roots, children and leaves, for {len(trees)} sampled queries (those "
        "that went wrong first). Labels give the peer and explored/total children, or matches "
        "at a leaf. Click a node to fold or unfold it.",
        body,
    )


def _tree_label(x: Mapping[str, Any]) -> str:
    parts = [f"{x['t']:,.0f} s", str(x["client"]), x["label"] or f"query {x['id']}"]
    if x["o"]:
        parts.append(
            {
                "exact": "exact",
                "incomplete": "incomplete",
                "silent": "silent miss",
                "failed": "error",
            }[x["o"]]
        )
    if x["stats"]["failovers"]:
        parts.append(f"{x['stats']['failovers']} failovers")
    return " · ".join(parts)


def path_block(r: RunReport) -> str:
    t = r.token
    paths = r.chart["paths"]
    if not paths:
        return block(f"{t}-insert", "Insertion path", "No traced insertion to show.", "")

    def label(p: Mapping[str, Any]) -> str:
        state = (
            "not acknowledged"
            if not p["ok"]
            else (f"{p['failovers']} failovers" if p["failovers"] else "indexed")
        )
        return f"{p['t']:,.0f} s · {p['origin']} · {p['cid'][:14]}… · {state}"

    options = "".join(f'<option value="{i}">{h(label(p))}</option>' for i, p in enumerate(paths))
    body = (
        f'<div class="controls"><label for="{t}-path-select">Insertion</label>'
        f'<select id="{t}-path-select" data-paths="{h(t)}" data-list="{t}-path" '
        f'data-summary="{t}-path-summary">{options}</select></div>'
        f'<div class="summary-line" id="{t}-path-summary"></div>'
        f'<ol class="path" id="{t}-path"></ol>'
    )
    return block(
        f"{t}-insert",
        "Insertion path",
        f"Every step of one insertion from origin to leaf and back, for {len(paths)} sampled "
        "insertions (failed and failed-over ones first). Times are ms after the first step.",
        body,
    )


def run_section(r: RunReport, label: str) -> str:
    m = r.manifest
    t = r.token
    phases = ", ".join(f"{p[0]} {p[1]:,.0f}{DASH}{p[2]:,.0f} s" for p in r.chart["phases"])
    timeline_note = (
        "Top: the scenario's phases, then each crashed peer, shaded from crash to restart "
        "(or the end of the run). Then the number of peers down, the recall of every search "
        "at its start time (color and shape give the outcome), and the latency of every "
        "call. Drag the slider to zoom." + (f" Phases: {h(phases)}." if phases else "")
    )
    meta = (
        f'<div class="meta"><span>run <code>{h(m.run_id)}</code></span>'
        f"<span>started {h(clock(m.started))}</span><span>{h(duration(r.duration))}</span>"
        f"<span>{len(m.peers)} peers</span></div>"
    )
    return (
        f'<section class="tab" id="{h(t)}" hidden>'
        f'<div class="run-head"><p class="eyebrow">{h(label)}</p>'
        f"<h2>{h(m.description or m.scenario)}</h2>{meta}{params_list(m.parameters)}</div>"
        + run_stats(r)
        + finding_list(r.findings)
        + block(
            f"{t}-timeline",
            "Faults and search quality over time",
            timeline_note,
            '<figure class="chart">' + plot("timeline", t) + "</figure>",
        )
        + f'<div class="duo">{latency_block(r)}{recall_block(r)}</div>'
        + load_block(r)
        + '<div class="duo">'
        + block(
            f"{t}-connected",
            "Connected peers",
            "Open connections per peer, by machine: the line is the median over the machine's "
            "live peers, the band runs from the minimum to the maximum.",
            '<figure class="chart">' + plot("connected", t) + "</figure>",
        )
        + "</div>"
        + logs_block(r)
        + traffic_blocks(r)
        + "</section>"
    )


# ---------------------------------------------------------------- comparison


def compare_section(reports: Sequence[RunReport], labels: Mapping[str, str]) -> str:
    by_token = {r.token: r for r in reports}
    groups = comparison_groups(reports)
    if not groups:
        body = (
            '<p class="empty">Each scenario here has a single run. Pass two or more runs of the '
            "same scenario (different seeds, genesis or code) to compare them side by side.</p>"
        )
        return f'<section class="tab" id="compare" hidden>{body}</section>'
    parts = []
    for gi, g in enumerate(groups):
        runs = [by_token[t] for t in g["runs"]]
        head = ["~", *[labels[r.token] for r in runs]]
        rows: list[list[str]] = [
            ["Run ID", *[f"<code>{h(r.manifest.run_id)}</code>" for r in runs]]
        ]
        for key, values in g["diff"].items():
            rows.append([h(key), *[f'<span class="mono">{h(_value(v))}</span>' for v in values]])
        metrics: list[tuple[str, Any]] = [
            ("Docs indexed", lambda r: num(r.summary.docs_indexed)),
            ("Searches", lambda r: num(r.summary.searches)),
            ("Exact answers", lambda r: pct(r.summary.exact_frac)),
            ("Complete", lambda r: pct(r.summary.complete_frac)),
            ("Silent misses", lambda r: num(r.summary.outcomes["silent"])),
            ("Mean recall", lambda r: num(r.summary.mean_recall, 3)),
            ("Search p50 (ms)", lambda r: ms(r.summary.search_p50)),
            ("Search p95 (ms)", lambda r: ms(r.summary.search_p95)),
            ("Index p95 (ms)", lambda r: ms(r.summary.index_p95)),
            ("Crashes / restarts", lambda r: f"{r.summary.crashes} / {r.summary.restarts}"),
            ("Max peers down", lambda r: num(r.summary.max_down)),
            ("Failed calls", lambda r: num(r.summary.errors)),
            ("Replica failovers", lambda r: num(sum(r.failovers.values())) if r.traced else DASH),
            ("Nodes visited per query", lambda r: num(r.query_cost.get("evals"))),
            ("Share of hierarchy visited", lambda r: pct(r.query_cost.get("share"))),
            ("Messages per query", lambda r: num(r.query_cost.get("messages"))),
        ]
        for name, f in metrics:
            rows.append([h(name), *[f(r) for r in runs]])
        parts.append(
            block(
                f"compare-{gi}",
                f"{g['scenario']}: {len(runs)} runs",
                "Parameters that differ between the runs come first, then the outcomes. "
                "Nodes visited and messages are medians per traced query.",
                table(head, rows)
                + '<div class="duo"><figure class="chart"><h3>Search latency</h3>'
                + plot("cmp-cdf", group=str(gi))
                + '</figure><figure class="chart"><h3>Exact answers by peers down</h3>'
                + plot("cmp-recall", group=str(gi))
                + "</figure></div>",
            )
        )
    return f'<section class="tab" id="compare" hidden>{"".join(parts)}</section>'


def _value(v: Any) -> str:
    return DASH if v is None else v if isinstance(v, str) else json.dumps(v)


# ---------------------------------------------------------------- page


def render(
    reports: Sequence[RunReport], *, standalone: bool = False, generated: datetime | None = None
) -> str:
    """The report page for ``reports`` (at least one)."""
    if not reports:
        raise ValueError("render needs at least one run")
    generated = generated or datetime.now(UTC)
    labels = run_labels(reports)
    peers = {(p.name, p.machine) for r in reports for p in r.manifest.peers}
    machines = {m for _, m in peers}
    tabs = ['<a href="#overview" data-tab="overview" aria-current="true">Overview</a>']
    tabs += [
        f'<a href="#{h(r.token)}" data-tab="{h(r.token)}">{h(labels[r.token])}</a>' for r in reports
    ]
    tabs.append('<a href="#compare" data-tab="compare">Compare</a>')
    content = "\n".join(
        [
            f"<title>{TITLE}</title>",
            '<link rel="preconnect" href="https://fonts.googleapis.com">',
            '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>',
            f'<link rel="stylesheet" href="{h(FONTS)}">',
            f"<style>\n{asset('report.css')}</style>",
            '<div class="page">',
            '<header class="masthead"><p class="eyebrow">FileNest · distributed fault injection</p>'
            "<h1>Fault Lab</h1>"
            f'<p class="lede">{len(reports)} {"run" if len(reports) == 1 else "runs"} · '
            f"{len({n for n, _ in peers})} peers on {len(machines)} machines · "
            f"generated {h(generated.strftime('%Y-%m-%d %H:%M UTC'))}</p></header>",
            f'<nav class="tabs" aria-label="Report sections">{"".join(tabs)}</nav>',
            "<main>",
            overview(reports, labels),
            *(run_section(r, labels[r.token]) for r in reports),
            compare_section(reports, labels),
            "</main>",
            "</div>",
            json_script(page_data(reports)),
            f'<script src="{ECHARTS}"></script>',
            f"<script>\n{asset('report.js')}</script>",
        ]
    )
    if standalone:
        return (
            '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" '
            'content="width=device-width, initial-scale=1, viewport-fit=cover">'
            f"\n</head>\n<body>\n{content}\n</body>\n</html>\n"
        )
    return content + "\n"

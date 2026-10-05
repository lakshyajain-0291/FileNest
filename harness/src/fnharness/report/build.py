"""``fnreport RUN_DIR [RUN_DIR ...] --out PATH [--standalone]``.

Reads each run directory (``fnharness.records``), analyses it and writes one
self-contained HTML report. Without ``--standalone`` the file is page
content for a claude.ai Artifact (the host adds the document skeleton);
with it, a complete HTML document to open locally.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from fnharness.records import RunReader
from fnharness.report.dataset import Limits, RunReport, load_run, token_for
from fnharness.report.page import render


def build(directories: Sequence[Path], limits: Limits | None = None) -> list[RunReport]:
    """Analyse run directories, in the order given."""
    taken: set[str] = set()
    reports = []
    for d in directories:
        if not (d / "run.json").exists():
            raise FileNotFoundError(f"{d} is not a run directory (no run.json)")
        run_id = RunReader(d).manifest().run_id
        reports.append(load_run(d, token_for(run_id, taken), limits))
    return reports


def main(argv: Sequence[str] | None = None) -> int:
    defaults = Limits()
    parser = argparse.ArgumentParser(
        prog="fnreport", description="Build the HTML report of FileNest experiment runs."
    )
    parser.add_argument("runs", nargs="+", type=Path, metavar="RUN_DIR", help="run directories")
    parser.add_argument("--out", required=True, type=Path, help="HTML file to write")
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="write a complete HTML document instead of Artifact page content",
    )
    parser.add_argument(
        "--trees", type=int, default=defaults.trees, help="fan-out trees embedded per run"
    )
    parser.add_argument(
        "--paths", type=int, default=defaults.paths, help="insertion paths embedded per run"
    )
    args = parser.parse_args(argv)
    try:
        reports = build(args.runs, Limits(trees=args.trees, paths=args.paths))
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"fnreport: {e}", file=sys.stderr)
        return 1
    html = render(reports, standalone=args.standalone)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    size = len(html.encode("utf-8"))
    print(f"fnreport: wrote {args.out} ({size / 1e6:.2f} MB, {len(reports)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

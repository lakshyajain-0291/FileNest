"""The ``fnharness`` command line: run a scenario, deploy peers, list scenarios.

``fnharness run --topology T --scenario S2 --seed 7`` starts the topology's
peers, runs the scenario and writes ``<runs-dir>/<run id>/`` (see
``fnharness.records``); the run directory is printed first, so it can be
followed while the run is in progress. Progress is logged to stderr.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from fnharness.scenarios import DESCRIPTIONS, Workload, build, run_scenario
from fnharness.topology import Topology
from fnharness.workload import DATA_DIR, TOPIC_QUERIES, Connectors, load_dataset


def main(argv: Sequence[str] | None = None, connectors: Connectors | None = None) -> int:
    """Run the CLI with ``argv`` (default ``sys.argv[1:]``) and return the
    exit status: 0 on success, 2 on a usage error. A failing run raises (its
    traceback is the most useful report) after recording what it can."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    command: Callable[[argparse.Namespace, Connectors], int] = args.command
    return command(args, connectors or Connectors())


def build_parser() -> argparse.ArgumentParser:
    """The argument parser."""
    parser = argparse.ArgumentParser(
        prog="fnharness", description="Multi-machine fault-injection experiments for FileNest."
    )
    commands = parser.add_subparsers(title="commands", metavar="COMMAND", required=True)
    defaults = Workload()

    run = commands.add_parser("run", help="run a scenario on a fresh cluster")
    run.add_argument("--topology", type=Path, required=True, help="topology TOML file")
    run.add_argument(
        "--scenario", required=True, choices=sorted(DESCRIPTIONS), help="scenario to run"
    )
    run.add_argument("--seed", type=int, required=True, help="seed of every random choice")
    run.add_argument(
        "--genesis", type=Path, help="genesis file replacing the topology's (S7: k_r = 1 vs 3)"
    )
    run.add_argument(
        "--runs-dir", type=Path, default=Path("runs"), help="parent of run directories"
    )
    run.add_argument(
        "--docs", type=_positive_int, default=1000, help="posts to index (default %(default)s)"
    )
    run.add_argument(
        "--queries",
        type=_non_negative_int,
        default=200,
        help="document probes besides the 60 topical queries (default %(default)s)",
    )
    run.add_argument(
        "--workers",
        type=_positive_int,
        default=defaults.workers,
        help="concurrent ingest and search calls (default %(default)s)",
    )
    run.add_argument(
        "--topic-threshold",
        type=float,
        default=defaults.topic_threshold,
        help="similarity threshold of topical queries (default %(default)s)",
    )
    run.add_argument(
        "--probe-threshold",
        type=float,
        default=defaults.probe_threshold,
        help="similarity threshold of document probes (default %(default)s)",
    )
    run.add_argument(
        "--data", type=Path, default=DATA_DIR, help="corpus directory (default %(default)s)"
    )
    run.set_defaults(command=_run)

    deploy = commands.add_parser("deploy", help="install filenestd and Kubo setup on machines")
    deploy.add_argument("--topology", type=Path, required=True, help="topology TOML file")
    deploy.add_argument(
        "--linux-binary", type=Path, required=True, help="filenestd built for linux/amd64"
    )
    deploy.set_defaults(command=_deploy)

    listing = commands.add_parser("list", help="list the scenarios")
    listing.set_defaults(command=_list)
    return parser


def run_id(scenario: str, seed: int, now: datetime) -> str:
    """``<UTC yyyymmdd-HHMMSS>-<scenario>-s<seed>``: sorts by start time and
    names what ran."""
    return f"{now.astimezone(UTC):%Y%m%d-%H%M%S}-{scenario}-s{seed}"


def _run(args: argparse.Namespace, connectors: Connectors) -> int:
    topology = Topology.load(args.topology)
    if args.genesis is not None:
        if not args.genesis.is_file():
            print(f"fnharness: genesis file {args.genesis} not found", file=sys.stderr)
            return 2
        topology = dataclasses.replace(topology, genesis=args.genesis.resolve())
    scenario = build(args.scenario, topology, args.seed)
    dataset = load_dataset(args.data, TOPIC_QUERIES, docs=args.docs, probes=args.queries)
    identifier = run_id(args.scenario, args.seed, datetime.now(UTC))
    directory = args.runs_dir / identifier
    if directory.exists():
        print(f"fnharness: run directory {directory} exists", file=sys.stderr)
        return 2
    print(directory, flush=True)

    from fnharness.processes import ProcessCluster

    run_scenario(
        scenario,
        cluster=ProcessCluster(topology),
        directory=directory,
        run_id=identifier,
        seed=args.seed,
        dataset=dataset,
        workload=Workload(
            workers=args.workers,
            topic_threshold=args.topic_threshold,
            probe_threshold=args.probe_threshold,
        ),
        connectors=connectors,
    )
    return 0


def _deploy(args: argparse.Namespace, connectors: Connectors) -> int:
    from fnharness.processes import install

    install(Topology.load(args.topology), args.linux_binary)
    return 0


def _list(args: argparse.Namespace, connectors: Connectors) -> int:
    for name, description in DESCRIPTIONS.items():
        print(f"{name}  {description}")
    return 0


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value} is not a positive integer")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{value} is negative")
    return value

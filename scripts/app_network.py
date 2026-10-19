#!/usr/bin/env python3
"""A FileNest network of app nodes on one machine: try the app, read its logs.

Each node is its own ``filenest start`` process with its own home directory,
ports, identity and managed IPFS, so the nodes are logically separate
machines. Node S1 plays a server (``--public <this machine's LAN IP>
--relay-service --serve-lan``); L1..Ln play laptops that join through its invitation. Every
node keeps its event log in ``<home>/logs/trace.jsonl`` (docs/TRACING.md).

Usage (from the repository root; needs Go, and the embedding service named
by --embedder):

    python scripts/app_network.py up [--laptops 3] [--ipfs-bin PATH]
    python scripts/app_network.py exercise        # add, deduplicate, search, open, churn
    python scripts/app_network.py report          # fnlogs over every node -> report.md
    python scripts/app_network.py down

``exercise`` adds documents of the 20-newsgroups sample in data/docs (two
topics per node, a few duplicates across nodes and one unsupported file),
searches each topic from every node, opens files added elsewhere, tries the
server's HTTP API from the LAN with and without a token, then stops one
laptop, searches again and restarts it. It prints what it saw and writes
``exercise.json``; ``report`` turns the nodes' logs into ``report.md``.
Everything lives under --dir (default var/appnet).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
EXE = ".exe" if os.name == "nt" else ""
BIN = REPO / "bin" / f"filenest{EXE}"
# Node i's ports are BASE + i, clear of the defaults (4001, 4401, 5001,
# 7070, 7080) so that a real node on this machine is not disturbed.
PORTS = {"p2p": 4110, "ipfs": 4510, "ipfs-api": 5110, "grpc": 7110, "ui": 7190}
TOPICS = {
    "sci.space": "NASA space shuttle launches, orbits and missions",
    "rec.sport.hockey": "NHL hockey playoffs, goalies and teams",
    "sci.med": "medical symptoms, doctors and the treatment of disease",
    "comp.graphics": "3D graphics rendering, image formats and software",
    "rec.autos": "car engines, dealers and buying a new automobile",
    "sci.crypt": "encryption keys, the clipper chip and privacy",
    "talk.politics.mideast": "Israel, Palestine and Arab politics in the Middle East",
    "rec.motorcycles": "riding motorcycles, bikes and helmets",
}
DOCS_PER_TOPIC = 8
START_TIMEOUT = 180  # seconds; the first start of a node may download IPFS


def names(laptops: int) -> list[str]:
    return ["S1", *(f"L{i}" for i in range(1, laptops + 1))]


def run(home: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run ``filenest --home HOME ARGS`` and return its output."""
    p = subprocess.run(
        [str(BIN), "--home", str(home), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if check and p.returncode != 0:
        sys.exit(
            f"filenest {' '.join(args)} ({home.name}): exit {p.returncode}\n{p.stderr}{p.stdout}"
        )
    return p


def info(home: Path) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(run(home, "info", "--json").stdout)
    return result


def port_flags(i: int) -> list[str]:
    return [
        arg for name, base in PORTS.items() for arg in (f"--{name}-port", str(base + i))
    ]


def launch(home: Path, i: int, extra: list[str]) -> None:
    """Start a node in the background (it outlives this script) and wait
    until its HTTP API answers."""
    (home / "logs").mkdir(parents=True, exist_ok=True)
    out = (home / "logs" / "console.log").open("a")
    flags: dict[str, Any] = (
        {
            "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_NO_WINDOW
        }
        if os.name == "nt"
        else {"start_new_session": True}
    )
    subprocess.Popen(
        [str(BIN), "--home", str(home), "start", "--headless", *port_flags(i), *extra],
        stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, **flags,
    )  # fmt: skip
    deadline = time.time() + START_TIMEOUT
    while time.time() < deadline:
        if info(home)["running"]:
            print(f"  {home.name} running at {info(home)['uiURL']}")
            return
        time.sleep(1)
    sys.exit(f"{home.name} did not start; see {home / 'logs'}")


def stop(home: Path) -> None:
    """Stop a node with ``filenest stop``, which shuts it down as Ctrl+C does;
    terminate its process only if that fails (on Windows that ends it
    outright, without a node.stop event)."""
    i = info(home)
    if not i["running"]:
        return
    p = run(home, "stop", check=False)
    if p.returncode != 0 and i["pid"]:
        print(
            f"  {home.name}: filenest stop failed ({p.stderr.strip()}); terminating it"
        )
        try:
            os.kill(i["pid"], signal.SIGTERM)
        except (ProcessLookupError, OSError):
            pass
    deadline = time.time() + 30
    while time.time() < deadline and info(home)["running"]:
        time.sleep(0.5)
    print(f"  {home.name} stopped")


def cmd_up(args: argparse.Namespace) -> None:
    root: Path = args.dir
    root.mkdir(parents=True, exist_ok=True)
    print("building filenest")
    subprocess.run(
        ["go", "build", "-o", str(BIN), "./cmd/filenest"], cwd=REPO / "node", check=True
    )
    homes = [root / n for n in names(args.laptops)]
    for home in homes:
        if args.ipfs_bin and not (home / "bin" / f"ipfs{EXE}").exists():
            (home / "bin").mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.ipfs_bin, home / "bin" / f"ipfs{EXE}")

    server, bundle, invite = homes[0], root / "appnet.fnet", root / "invite.fnet"
    if not bundle.exists():
        run(server, "network", "create", "--genesis", str(args.genesis), "--embedder", args.embedder,
            "--name", "appnet", "--default-threshold", str(args.threshold), "--out", str(bundle))  # fmt: skip
    if not info(server)["joined"]:
        run(server, "join", str(bundle))
    print("starting the server node")
    if not info(server)["running"]:
        launch(server, 0, ["--public", lan_ip(), "--relay-service", "--serve-lan"])
    run(server, "network", "invite", "--out", str(invite))
    print("starting the laptop nodes")
    for i, home in enumerate(homes[1:], start=1):
        run(home, "join", str(invite))
        if not info(home)["running"]:
            launch(home, i, [])


def homes_of(root: Path) -> list[Path]:
    homes = sorted(
        (p for p in root.iterdir() if (p / "config.json").exists()),
        key=lambda p: (p.name[0] != "S", p.name),
    )
    if not homes:
        sys.exit(f"no nodes under {root}; run `up` first")
    return homes


def cmd_down(args: argparse.Namespace) -> None:
    for home in homes_of(args.dir):
        stop(home)


# -- exercise ------------------------------------------------------------------


def api(
    url: str, token: str = "", timeout: float = 60
) -> tuple[int, Any, dict[str, str]]:
    """GET url; returns status, decoded JSON (or bytes length) and headers."""
    req = urllib.request.Request(
        url, headers={"Authorization": f"Bearer {token}"} if token else {}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            ctype = resp.headers.get("Content-Type", "")
            return (
                resp.status,
                json.loads(body) if "json" in ctype else len(body),
                dict(resp.headers),
            )
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            return e.code, json.loads(body), dict(e.headers)
        except json.JSONDecodeError:
            return e.code, body.decode(errors="replace"), dict(e.headers)


def lan_ip() -> str:
    """This machine's address on its network (no packet is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))
        return str(s.getsockname()[0])


def search_all(
    homes: list[Path], cids_by_topic: dict[str, set[str]], label: str
) -> list[dict[str, Any]]:
    rows = []
    for home in homes:
        base = info(home)["uiURL"]
        for topic, query in TOPICS.items():
            q = urllib.parse.urlencode({"q": query, "limit": "50"})
            status, body, headers = api(f"{base}/api/v1/search?{q}")
            row: dict[str, Any] = {"phase": label, "node": home.name, "topic": topic, "status": status,
                                   "op": headers.get("X-FileNest-Op", "")}  # fmt: skip
            if status == 200:
                hits = [h["cid"] for h in body["hits"]]
                relevant = cids_by_topic.get(topic, set())
                row |= {
                    "hits": len(hits),
                    "complete": body["complete"],
                    "found": len(relevant & set(hits)),
                    "relevant": len(relevant),
                    "ms": body.get("tookMs", 0),
                }
            else:
                row["error"] = body
            rows.append(row)
    return rows


def print_searches(rows: list[dict[str, Any]]) -> None:
    ok = [r for r in rows if r["status"] == 200]
    print(
        f"  {len(ok)}/{len(rows)} searches answered, {sum(r['complete'] for r in ok)} complete"
    )
    if ok:
        found, hits = sum(r["found"] for r in ok), sum(r["hits"] for r in ok)
        recall = found / max(1, sum(r["relevant"] for r in ok))
        print(
            f"  {hits} hits, {found} of them relevant ({found / max(1, hits):.0%} precision); "
            f"{recall:.0%} of the relevant documents found"
        )
    for r in rows:
        if r["status"] != 200:
            print(
                f"  {r['node']} {r['topic']}: HTTP {r['status']} {r.get('error')} (op {r['op']})"
            )


def cmd_exercise(args: argparse.Namespace) -> None:
    root: Path = args.dir
    homes = homes_of(root)
    rng = random.Random(7)
    with (REPO / "data" / "docs.csv").open(encoding="utf-8") as f:
        by_topic: dict[str, list[str]] = {}
        for row in csv.DictReader(f):
            by_topic.setdefault(row["topic"], []).append(row["file"])
    topics = list(TOPICS)
    record: dict[str, Any] = {"nodes": [h.name for h in homes]}

    print("adding files")
    files_root = root / "files"
    shutil.rmtree(files_root, ignore_errors=True)
    topic_of: dict[str, str] = {}
    for i, home in enumerate(homes):
        folder = files_root / home.name
        folder.mkdir(parents=True)
        for topic in topics[2 * i % len(topics) : 2 * i % len(topics) + 2]:
            for name in rng.sample(by_topic[topic], DOCS_PER_TOPIC):
                shutil.copy2(REPO / "data" / "docs" / name, folder / name)
                topic_of[name] = topic
    # Duplicates: the first laptop also adds three of the server's files;
    # and one file no extractor reads.
    for name in sorted(os.listdir(files_root / homes[0].name))[:3]:
        shutil.copy2(
            files_root / homes[0].name / name, files_root / homes[1].name / name
        )
    (files_root / homes[1].name / "photo.jpg").write_bytes(
        b"\xff\xd8\xff\xe0 not really a photo"
    )
    adds: dict[str, dict[str, Any]] = {}
    for home in homes:
        t0 = time.time()
        p = run(home, "add", str(files_root / home.name), check=False)
        lines = p.stdout.strip().splitlines()
        summary = lines[-1] if lines else p.stderr.strip()
        adds[home.name] = {
            "exit": p.returncode,
            "summary": summary,
            "s": time.time() - t0,
        }
        print(f"  {home.name}: {summary} ({time.time() - t0:.0f} s)")
    record["adds"] = adds

    cids_by_topic: dict[str, set[str]] = {}
    origin_of: dict[str, str] = {}
    for home in homes:
        _, lib, _ = api(f"{info(home)['uiURL']}/api/v1/files")
        for f in lib["files"]:
            if f["name"] in topic_of and f["status"] in ("indexed", "duplicate"):
                cids_by_topic.setdefault(topic_of[f["name"]], set()).add(f["cid"])
                origin_of.setdefault(f["cid"], home.name)

    print("letting the root view settle")
    time.sleep(5)
    print("searching every topic from every node")
    rows = search_all(homes, cids_by_topic, "all up")
    print_searches(rows)

    print("opening files added on other nodes")
    opens = []
    cids = sorted(origin_of)
    for i, home in enumerate(homes):
        others = [c for c in cids if origin_of[c] != home.name]
        for cid in rng.sample(others, min(2, len(others))):
            base = info(home)["uiURL"]
            ps, _, ph = api(f"{base}/api/v1/files/{cid}/preview")
            cs, size, ch = api(f"{base}/api/v1/files/{cid}/content", timeout=60)
            opens.append({"node": home.name, "cid": cid, "from": origin_of[cid], "preview": ps, "content": cs,
                          "bytes": size if cs == 200 else 0, "ops": [ph.get("X-FileNest-Op"), ch.get("X-FileNest-Op")]})  # fmt: skip
            print(f"  {home.name} <- {origin_of[cid]}: preview {ps}, content {cs}")
    record["opens"] = opens

    print("thin client on the LAN")
    ip, server = lan_ip(), homes[0]
    lan_url = info(server)["uiURL"].replace("127.0.0.1", ip)
    s_no, _, _ = api(f"{lan_url}/api/v1/status")
    created = run(
        server, "token", "create", "--name", f"exercise-{int(time.time())}"
    ).stdout
    token = created.split("\n\n")[
        1
    ].strip()  # the token is shown alone, between blank lines
    s_tok, _, _ = api(f"{lan_url}/api/v1/status", token=token)
    print(f"  {lan_url}: without a token HTTP {s_no}, with one HTTP {s_tok}")
    record["thin_client"] = {"url": lan_url, "without_token": s_no, "with_token": s_tok}

    churned = homes[-1]
    print(f"stopping {churned.name} and searching again")
    stop(churned)
    up = [h for h in homes if h != churned]
    rows_down = search_all(up, cids_by_topic, f"{churned.name} down")
    print_searches(rows_down)
    print(f"restarting {churned.name}")
    launch(churned, homes.index(churned), [])
    time.sleep(5)
    rows_back = search_all(homes, cids_by_topic, f"{churned.name} back")
    print_searches(rows_back)
    record["searches"] = rows + rows_down + rows_back
    (root / "exercise.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"wrote {root / 'exercise.json'}")


def cmd_report(args: argparse.Namespace) -> None:
    homes = homes_of(args.dir)
    out = args.dir / "report.md"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "fnharness.nodelogs",
            *(f"{h.name}={h}" for h in homes),
            "--out",
            str(out),
        ],
        check=True,
    )
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--dir", type=Path, default=REPO / "var" / "appnet", help="where the nodes live"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("up", help="build filenest and start the nodes")
    up.add_argument("--laptops", type=int, default=3)
    up.add_argument("--genesis", type=Path, default=REPO / "data" / "genesis.json")
    up.add_argument("--embedder", default="192.0.2.10:50051")
    up.add_argument("--threshold", type=float, default=0.4)
    up.add_argument(
        "--ipfs-bin",
        type=Path,
        help="an ipfs executable to copy into each home (skips downloads)",
    )
    sub.add_parser("exercise", help="add, search, open and churn across the nodes")
    sub.add_parser("report", help="analyse every node's logs into report.md")
    sub.add_parser("down", help="stop the nodes")
    args = p.parse_args()
    {"up": cmd_up, "exercise": cmd_exercise, "report": cmd_report, "down": cmd_down}[
        args.cmd
    ](args)


if __name__ == "__main__":
    main()

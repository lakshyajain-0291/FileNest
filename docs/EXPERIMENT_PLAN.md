# Distributed fault-injection experiment — plan

## Context

FileNest v2 passes its unit tests and a loopback e2e run, but has never run
as a real multi-machine network with the real model, real IPFS and failures.
Goal: run 10 peers on the laptop and 35 on the GPU server as independent
processes, drive realistic workloads through several scenarios with seeded,
randomized crash faults injected **from outside** (no core-code hooks),
collect logs and metrics, visualize them in a **separate** report, find what
breaks, fix it in the code that is actually wrong (with tests), and rerun to
show the fix.

## Current state (2026-10-05)

| Component | State |
|---|---|
| `filenestd` peers | none running |
| Embedding service, 192.0.2.10:50051 | running (Qwen3-Embedding-0.6B, GPU) |
| IPFS (Kubo) | not installed (`go install` refuses Kubo's replace directives) |
| Corpus | `data/corpus-c0/` 1,500 and `data/docs/` 1,000 posts (20 Newsgroups, topic labels in CSV) |
| Laptop (192.0.2.20, Wi-Fi) → server (192.0.2.10) | open; server firewall (ufw) disabled |
| Server → laptop | **blocked** (no NAT, Windows Firewall on in all profiles) |

## Topology

```
 laptop 192.0.2.20                         server 192.0.2.10 (256 cores, 125 GB)
 ┌──────────────────────────────┐            ┌─────────────────────────────────────┐
 │ orchestrator (python -m      │── ssh ────▶│ peerctl.sh (start / kill -9 / logs) │
 │ harness.run) + fault injector│── tunnel ─▶│ APIs 127.0.0.1:7201-7235            │
 │ L0..L9 filenestd             │◀── p2p ───▶│ S0..S34 filenestd   (S0,S1 bootstrap)│
 │   p2p :4101-4110, API :71xx  │            │   p2p 0.0.0.0:4201-4235             │
 │ Kubo (private swarm) :4401   │◀── p2p ───▶│ Kubo (private swarm) :4401          │
 │                              │── gRPC ───▶│ embedder :50051                     │
 └──────────────────────────────┘            └─────────────────────────────────────┘
```

* Every peer is its own process with its own identity key, ports, data
  directory and log file. Server peers use a cross-compiled
  `GOOS=linux` binary; nothing needs Go or sudo on the server.
* Server peer APIs stay on loopback and are reached through **one** SSH
  connection carrying all port forwards (laptop :172xx → server :72xx).
* IPFS: one Kubo per machine, joined in a **private swarm** (swarm key, no
  public bootstrap), so test content is never announced publicly and
  `filenest get` works across machines. Each origin uses its own machine's
  Kubo.
* Genesis: `D = 3`, `k_r = 3`, `η = 0.95`; `K` and `β₀` chosen from an
  analysis of the real Qwen3 similarity distributions on `C₀` and sample
  queries (doc–doc vs query–doc angles), then `filenest bootstrap`.

## Harness (new, outside core code)

New top-level `harness/` Python package depending on the `filenest` SDK; no
change to `node/` or `python/src/filenest` for testing purposes.

| Module | Responsibility | Reuses |
|---|---|---|
| `harness/cluster.py` | `PeerSpec`, `LocalHost` / `RemoteHost` (ssh), `Cluster`: start, crash (SIGKILL / `taskkill /F`), restart with same identity, liveness | `filenestd` flags, `p2p address:` / `api address:` lines |
| `harness/remote/peerctl.sh` | server-side start / kill / status / log tail, PID files under `~/filenest/harness/` | — |
| `harness/faults.py` | `FaultPlan` (seeded): crash rate, max concurrently down, downtime distribution, target set, restart or crash-stop; `FaultInjector` executes it and logs every action | `Cluster` |
| `harness/workload.py` | ingest driver (`Ingestor` + `KuboStore` + recording embedder that keeps each CID's vector), query driver (`NodeClient.search` at random live peers), ground truth (brute force over recorded vectors), `get` driver | `filenest.ingest.Ingestor`, `filenest.sdk.*` |
| `harness/metrics.py` | JSONL recorders: operations, faults, periodic `GetStatus` samples; log collection (scp server logs) and slog-line parser | — |
| `harness/scenarios.py` | scenario definitions (below) | all of the above |
| `harness/run.py` | `python -m harness.run --scenario S2 --seed 7` → `runs/<id>/` | — |
| `harness/report/` | **separate** visualizer: reads `runs/<id>/` only, writes self-contained HTML (one page per scenario + overview); published as a private Artifact | — |

## Scenarios

All on the same 45-peer network unless noted; every run is seeded and
reproducible; queries are 60 hand-written topical queries plus 200
"document-as-query" probes from held-out posts.

| # | Scenario | Faults | What it shows |
|---|---|---|---|
| S0 | Baseline: ingest 1,000 posts via the full pipeline from random origins, then queries | none | exactness vs brute force (Lemma 1), latency, load per peer, cross-machine `get` |
| S1 | Deduplication: re-add 200 posts from other peers | none | duplicate detection, origin lists grow, no re-embedding |
| S2 | Crash-stop during queries | random SIGKILL, ≤ 2 down at a time, no restart | §5.1 failover: answers stay exact while ≤ `k_r − 1` replicas of a set are down |
| S3 | Crash during ingestion | random SIGKILL while indexing | index failover, failed-insert rate, everything acknowledged stays findable |
| S4 | Crash–restart churn | crash then restart after 10–60 s (same identity) | effect of restarted peers with empty state (known gap, ARCHITECTURE §7) |
| S5 | Correlated failure | kill all 10 laptop peers; separately kill both bootstrap peers | machine loss, completeness flag, joining without bootstrap peers |
| S6 | Recall-calibrated pruning | none | `filenest calibrate`, recall vs fan-out vs λ on real data (§5.3) |
| S7 | Replication A/B | S2's fault plan on a `k_r = 1` network vs `k_r = 3` | value of replication |

## Metrics and logs

* Per operation: type, origin peer/machine, start, latency, outcome or error
  code; for searches `complete`, `failed_branches`, result size, recall and
  precision vs brute force, missing/extra CIDs; topic precision@10.
* Faults: time, peer, machine, action, downtime.
* Every 2 s per live peer: connected peers, root vectors, hosted nodes,
  hosted entries.
* Peer logs (all 45, collected after each run): parsed warnings and errors by
  type over time (`forward index`, `return query result`, `sync`, …).

## Visualization (separate report)

Overview (topology, peers per machine, scenario summary table) and one page
per scenario: fault timeline overlaid on recall / completeness / latency;
latency CDFs per operation; recall vs number of peers down; load
distribution (hosted nodes and entries per peer); warning/error events over
time by type; S6 recall–fan-out curve; before/after-fix comparison for every
fix.

## Analyze → fix → rerun

After each run: read the report, trace every incomplete or inexact answer and
every error class to a cause in the logs, fix it where it is wrong (with a
regression test), rerun the same seed, compare before/after. Expected
findings, to confirm or refute:

1. **Restarted peers answer as empty subtrees** (S4): a restarted replica has
   no state yet stays in replica sets → silent misses with `complete = true`.
   Likely fix: "not hosted" reply so senders fail over, plus state hand-off
   from surviving replicas (Phase 3 W8).
2. **Per-hop Kademlia lookups** dominate index latency at 45 peers across
   machines; possible `τ` timeouts. Likely fix: short-lived `ClosestPeers`
   cache in p2p (W10).
3. **Server → laptop delivery** (RESULT / INDEXED / SYNC to laptop peers)
   fails without inbound connectivity → see prerequisite 1.
4. Dedup records lost when all replicas of a dedup key crash (S3).

## Prerequisites that need you

1. **Inbound to the laptop**: allow server → laptop on the FileNest ports
   (one admin PowerShell command, limited to the server's subnet), or choose
   an alternative.
2. **Kubo**: download the official v0.43.1 release binaries from GitHub
   (`github.com/ipfs/kubo/releases`): `kubo_v0.43.1_windows-amd64.zip`
   (42.2 MB) and `kubo_v0.43.1_linux-amd64.tar.gz` (55.6 MB, copied to the
   server). `dist.ipfs.tech` is unreachable from this network.

## Execution order

1. Prerequisites; Kubo on both machines in a private swarm.
2. Data analysis → genesis (`filenest bootstrap`); cross-compile and upload
   `filenestd`; `peerctl.sh`.
3. Build `harness/` with unit tests for `faults` (seeded plans are
   deterministic) and the log parser; smoke-run a 3 + 3 peer network.
4. S0, S1 → report → fix → rerun.
5. S2–S5 → report → fix → rerun.
6. S6, S7 → final report published as an Artifact; findings and fixes
   summarised in `docs/EXPERIMENTS.md`.

Estimated run time 2–3 hours of experiments plus fixing.

## Cleanup

All server state lives under `~/filenest/harness/` and `~/filenest/kubo/`;
every peer and the server Kubo are stopped at the end (the embedder keeps
running). The laptop firewall rule is removed with the command given when it
is added.

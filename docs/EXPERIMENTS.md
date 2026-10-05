# Distributed fault-injection experiments

Plan: [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md). Harness: `harness/`
(`fnharness run`, `fnreport`). Raw runs: `runs/v1` … `runs/v4` (not in
git); the published report shows every run.

## Setup

| | |
|---|---|
| Peers | 45 independent `filenestd` processes: 10 on the laptop (Windows, behind Windows Firewall, reachable only through circuit relays S0–S3), 35 on the GPU server (Linux, 192.0.2.10) |
| Network | real libp2p over the campus network; private Kademlia DHT; GossipSub |
| Storage | two Kubo (IPFS) nodes in a private swarm, one per machine |
| Embedding | `Qwen/Qwen3-Embedding-0.6B` on the server GPU (1024 dimensions) |
| Corpus | 20 Newsgroups: 1,500 posts bootstrap `C_0`, 1,000 posts indexed from random origins through the full pipeline (IPFS → dedup → embed → index) |
| Queries | 60 hand-written topical queries (threshold 0.40) and 200 document probes (threshold 0.60) per pass |
| Genesis | K = 20, η = 0.95 ⇒ α₁ = 62.5°, β₀ = 50°, D = 3, k_r = 3 (`k_r = 1` for S7's other half) |
| Hierarchy reached | 66 / 572 / 848 tagging vectors at depths 1 / 2 / 3; a search visits ≈ 170 of the 1,486 (12%) |
| Faults | seeded external crashes (SIGKILL / TerminateProcess), never from inside `filenestd`; seed 1 hits laptop and server replicas |
| Ground truth | every answer is compared with the brute-force set over everything acknowledged (`sim ≥ θ`) |

A search is *exact* when it equals the brute-force set, *incomplete* when it
says so (`complete = false`), and a **silent miss** when it claims to be
complete but is not — the failure that matters most.

## What the campaigns found and fixed

| # | Found in | Symptom | Cause | Fix |
|---|---|---|---|---|
| 1 | v1 S0 | search p50 3.9 s, p95 6.7 s (deadline 10 s) | every hop ran an iterative Kademlia lookup for the next replica set (0.6–0.9 s) | `ClosestPeers` answers cached 30 s, concurrent lookups shared, unreachable peers evicted (`0dfa623`) |
| 2 | v1 S2–S7 | silent misses in every fault scenario (S2 111 of 764; S5 recall 0.75 after recovery; k_r = 3 *worse* than k_r = 1) | after a crash or restart the DHT names a new replica-set member without state, which answered as an empty subtree | lazy re-replication: a peer pulls a node from the other replicas before acting on a node it does not hold (`ff80a20`, `d0c6f06`) |
| 3 | v2 S2 | one silent miss | the pull's replica-set lookup ran inside its 1 s request budget on a cold cache | lookup outside the budget; ask k_r + 2 peers (`fc663b9`) |
| 4 | v2 S7 k_r = 1 | 629 silent misses | a subtree lost with all its replicas looked empty | a node no replica holds is a failed branch unless it is an untouched genesis root (`c7fbc75`) |
| 5 | v3 S2/S4 | searches incomplete at the deadline, 144 / 825 "credit exceeds the outstanding" | a late acknowledgment made the sender retry, two replicas evaluated one node, the client rejected the duplicate credit and discarded genuine RESULTs with it | RESULTs name the evaluated node; duplicates are ignored (`db8201e`) |
| H | v3 (aborted) | runs broken mid-way | the laptop's network reset the SSH tunnel and SSH commands | harness retries SSH, reopens the tunnel (`2face78`) |

Each fix has a regression test that fails without it (memnet for the
overlay, unit tests for p2p and the harness). No acknowledgment arrived late
during v4, so fix 5 was exercised by its unit test rather than by the run;
v4 shows it introduces no regression.

## Results by campaign

Same seed, same data, same faults in every campaign; only the code changed.
Search latencies vary with the campus network (the final campaign ran during
a slower period; S0 has no faults and still moved). Campaign v3 is the "final" one; an earlier attempt, broken by network resets (fix H), is kept apart as `runs/v3-aborted`.

| Scenario | v1 (original) | v2 (fixes 1–2) | v3 (fixes 1–4) | v4 (fixes 1–5) |
|---|---|---|---|---|
| S0 baseline | 100% exact, p50 3.9 s | 100%, p50 0.29 s | 100%, p50 0.42 s | — |
| S1 dedup | 100%; 200/200 duplicates | 100%; 200/200 | — | — |
| S2 crash-stop (2 down) | 84.4% exact, **111 silent** | 99.97%, 1 silent | 99.90%, **0 silent**, 12 incomplete | **100%** (5,163 of 5,163), 0 incomplete |
| S3 crash during ingest | 96.9%, 8 silent | 100% | 100% | — |
| S4 crash-restart churn | 81.4%, **168 silent** | 99.92%, 3 silent | 99.92%, **0 silent**, 25 incomplete | **100%** (5,786 of 5,786), 0 incomplete |
| S5 correlated failure | 73.4%, **415 silent**; recall 0.75 after recovery | 98.8%, 17 silent | 99.81%, **0 silent** | — |
| S7 k_r = 1 | 92.1%, 54 silent | 91.9%, 629 silent | 91.9%, **0 silent** (4,145 honestly incomplete) | — |
| S7 k_r = 3 | 82.0%, 164 silent | 100% | 100% | — |

## Further observations

* **Exactness.** With every shrink factor 1 and at most k_r − 1 replicas
  of any set down, the final code returned no silent misses in ~22,000
  fault-time searches. Lemma 1 holds on the real network once replica-set
  changes are handled.
* **Honest incompleteness.** With k_r = 1, two crashes lose ≈ 4% of the
  tagging vectors' only copies; a search visits ≈ 170 nodes, so 90% of
  searches touch a lost subtree. They now all say so; 374 of them actually
  missed matches, and every search that claimed completeness was exact.
* **Pruning on a real model.** Qwen3's query–document angles are large
  (useful thresholds ≈ 0.40, β ≈ 66°, above α₁ = 62.5°), so the hierarchy is
  wide (most leaves hold one post) and a search visits ≈ 12% of tagging
  vectors. Recall-calibrated pruning (S6) cut median search latency to
  0.05 s and messages roughly in half, but λ\* was calibrated on only 15
  topical validation queries (43 of 50 probes had empty answers and were
  skipped), and held-out recall for topical queries at ρ = 0.9 was 0.81 —
  the calibration did not generalise from so small a set.
* **Load.** Hosted tagging vectors per peer range 37–260 (max 2.8× the
  median): Kademlia's XOR responsibility is uneven with 45 peers and no
  virtual nodes.
* **Cross-machine traffic.** 33% of peer messages cross machines; 21% go
  server → laptop, all through the relays.
* **Deduplication.** All re-added posts were recognised (DHT record), the
  origin registered at the leaf, and nothing re-embedded (≈ 125 ms each).

## Remaining limitations

* Lazy re-replication repairs a node only when an operation touches it;
  more than k_r − 1 departures from one replica set before that loses it.
* A node created partially (no replica reachable during the pull) stays
  partial.
* INDEX retries after a late acknowledgment may absorb an embedding twice
  (counts drift; the covering invariant holds).
* Calibration needs a validation set large enough per query kind.

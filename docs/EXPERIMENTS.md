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

## Default search threshold

A separate experiment from the fault-injection campaigns above: what
similarity threshold should a network on `Qwen/Qwen3-Embedding-0.6B` use
for searches that set none (`filenest network create --default-threshold`,
0.4 so far)? Script: `scripts/threshold_sweep.py` (run 2026-10-19, about
75 s per corpus against the GPU embedder).

**Method.** Every post of `data/docs` (1,000 posts, 20 newsgroups) is
embedded on the document side, one per request, as the node does when it
indexes a file. 192 queries are embedded on the query side:

* 120 written for the sweep: 2 per topic in each of three styles (short
  keywords, a descriptive sentence, a question).
* The harness's 60 topical queries (`harness/queries/topics.tsv`).
* 12 off-topic queries (cooking, gardening, fashion, pets, yoga) that no
  post answers.

Search is exact, so the answer at threshold θ is every post with
sim ≥ θ, best first. It is scored against the topic labels.
*Family precision* also counts a hit in a neighbouring newsgroup as relevant:
the five `comp.*` groups, the three religion groups, the three politics
groups, the two sports, autos and motorcycles. `data/corpus-c0` (1,500
other posts) is the validation set. Batching does not matter: with 32 inputs
per request instead of 1, every similarity, recall and precision figure
moved by at most 0.01.

**Similarities are low.** A relevant post's median similarity to its query
is 0.30 (keywords, harness queries) to 0.35 (descriptions). A quarter of
relevant posts score below 0.23–0.28. Posts of other topics have a median of
0.11–0.14, and 1% of them score above 0.35–0.39. At 0.40 a search misses
three quarters of the relevant posts.

`data/docs`, all 192 queries. *First 10 / 20*: relevant results and results
shown on the first page (`filenest search` shows 10, the web UI 20):

| θ | recall | precision | family precision | F1 | first 10 | first 20 | hits per off-topic query |
|---|---|---|---|---|---|---|---|
| ranking only | 1.00 | 0.05 | 0.14 | 0.10 | 7.7 / 10.0 | 14.3 / 20.0 | 1000 |
| 0.25 | 0.73 | 0.44 | 0.71 | 0.50 | 7.7 / 10.0 | 14.1 / 19.7 | 3.3 |
| 0.275 | 0.65 | 0.51 | 0.77 | 0.51 | 7.7 / 9.9 | 14.0 / 19.5 | 1.8 |
| **0.30** | **0.56** | **0.58** | **0.83** | **0.51** | **7.6 / 9.8** | **13.5 / 18.8** | **0.8** |
| 0.325 | 0.47 | 0.64 | 0.87 | 0.48 | 7.5 / 9.6 | 12.9 / 17.9 | 0.2 |
| 0.35 | 0.39 | 0.70 | 0.89 | 0.44 | 7.2 / 9.3 | 12.2 / 16.5 | 0.2 |
| 0.40 (today) | 0.23 | 0.78 | 0.92 | 0.32 | 6.2 / 7.9 | 9.4 / 12.5 | 0.1 |
| 0.45 | 0.12 | 0.80 | 0.92 | 0.19 | 4.5 / 5.7 | 5.9 / 7.7 | 0.0 |
| 0.50 | 0.06 | 0.84 | 0.94 | 0.10 | 2.7 / 3.3 | 3.0 / 3.6 | 0.0 |

Topical queries with no hit at all: none up to 0.35, 1% at 0.40, 12% at
0.45, 27% at 0.50.

By query style, recall / precision (`data/docs`) and the threshold with the
highest F1 on each corpus:

| style | best F1 at (docs / c0) | θ = 0.30 | θ = 0.40 |
|---|---|---|---|
| keywords | 0.270 / 0.255 | 0.51 / 0.64 | 0.19 / 0.78 |
| description | 0.315 / 0.315 | 0.67 / 0.55 | 0.30 / 0.75 |
| question | 0.305 / 0.290 | 0.58 / 0.54 | 0.26 / 0.75 |
| harness queries | 0.270 / 0.275 | 0.49 / 0.59 | 0.20 / 0.80 |
| all | **0.285 / 0.285** | 0.56 / 0.58 | 0.23 / 0.78 |

The validation corpus agrees. On `data/corpus-c0` at 0.30: recall 0.55,
precision 0.57, F1 0.50, first 10 holds 8.0 relevant of 10.0, and an
off-topic query gets 1.7 hits. At 0.40: 0.22 / 0.76 / 0.31, 7.2 of 8.8,
and 0.1 hits.

* **The ranking does most of the work.** With no threshold, 7.7 of the
  first 10 results are on topic. At 0.30 a page still holds 7.6; at 0.40 it
  holds 6.2, and the page is not even full (7.9 shown). For the web UI's
  page of 20, 0.30 shows 13.5 relevant posts and 0.40 shows 9.4, out of a
  possible 14.3. The threshold decides where the list ends and what a query
  with no good answer returns.
* **F1 peaks at 0.285 on both corpora**: 0.255–0.315 by style.
  Descriptive queries score higher similarities and tolerate a higher
  threshold.
* **Unanswerable queries.** The best match of an off-topic query has a
  median similarity of 0.26–0.36. At 0.30, half of these queries return a
  weak hit or two. The rate grows with the collection: 0.8 hits per query
  on 1,000 posts, 1.7 on 1,500. At 0.325 it is 0.2 and 1.1. These hits rank
  like any other. The strongest of them are partly on subject: in
  `data/docs`, *How do I teach my dog to sit?* matches a `rec.motorcycles`
  post about dogs chasing riders at 0.43.
* **Strict precision is limited by the labels.** Neighbouring newsgroups
  share vocabulary (family precision 0.83 at 0.30), and many posts are short
  replies. Per-topic recall at 0.30 ranges from 0.17 for `sci.med` (generic
  health queries against posts about specific conditions) to 0.93 for
  `comp.windows.x`. The earlier 8-topic test on 64 posts (precision 97% at
  0.30) had no such neighbours.

**Recommendation.**

* **Default 0.30 for networks on `Qwen/Qwen3-Embedding-0.6B`.** Compared
  with 0.40, recall rises 2.4× (0.23 → 0.56) and F1 from 0.32 to 0.51 (the
  best is 0.52), and the first page is nearly full (9.8 of 10 shown, up
  from 7.9). In exchange, precision falls
  0.78 → 0.58 (family precision 0.92 → 0.83), with the weakest matches last
  in a ranked list. The conservative alternative is 0.325 (recall 0.47,
  off-topic hits 0.2 per query per 1,000 posts) if noise on unanswerable
  queries matters more than recall.
* **`filenest network create` (proposed, not changed here).** The flag
  defaults to 0.4 (`node/cmd/filenest/network.go`). Proposal: make 0.3 the
  default, and have the help text name the model it was measured for and
  point other models to this script. The `--default-threshold 0.4` example
  in `docs/APP_PLAN.md` would become 0.3.
* **Existing networks keep their bundle's value** (the lab network: 0.4).
  Any single search can already ask for 0.3: `filenest search … --threshold
  0.3`, **Advanced** in the web UI, or `threshold=0.3` in the HTTP API. To
  change a node's default, set `network.defaultThreshold` in `config.json`
  in its home directory and restart the node. Invites it writes later
  (`filenest network invite`) carry the new value. Each query carries its
  own threshold, so nodes with different defaults work together and the
  change can roll out one node at a time. Today a node keeps its index only
  in memory, so a restart loses that node's part of the index until it is
  rebuilt.
* **Measure the cost before switching the lab network.** A lower threshold
  widens the match radius β = arccos θ from 66.4° (0.40) to 72.5° (0.30), so
  the pruning test φ ≤ β + λψ admits more subtrees. At 0.40 a search
  visits ≈ 12% of the tagging vectors (above). Count the `query.eval`
  events per search (TRACING.md) at both thresholds with the harness.
* **Other models need their own measurement.** The script reports the
  served model's name; for another model, serve it and run the script
  again.

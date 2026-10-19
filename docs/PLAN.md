# FileNest v2 — Development Plan

The plan is API-first: every boundary between workstreams is a contract that
exists before its implementation (see `ARCHITECTURE.md` §2). Workstreams
touch disjoint paths and depend on each other only through those contracts,
so they can be built by independent agents in parallel.

```
Phase 0  W0 foundation (contracts, hierarchy, memnet)          ── done
Phase 1  W1 p2p │ W2 overlay │ W3 daemon │ W4 embedder │ W5 client   ── done
Phase 2  W6 integration: e2e on real libp2p, CI                ── done
         embedder deployed to 192.0.2.10 (GPU, port 50051)      ── done
Phase 3  evaluation harness, churn re-replication, persistence (W9 done)
```

## Rules for every workstream

1. **Stay in your paths.** Do not edit contract files or another
   workstream's paths. If a contract is wrong or insufficient, work around it
   internally if you can, otherwise stop and report; do not change it.
   Contract files: everything under `proto/`, `node/gen/`,
   `python/src/filenest/api/`, `node/internal/network/{network.go,nettest/}`,
   `node/internal/network/memnet/`, `node/internal/hierarchy/`,
   `node/internal/overlay/{api.go,protocols.go}`, the exported signatures in
   `node/internal/overlay/node.go` and `node/internal/network/p2p/p2p.go`,
   `python/pyproject.toml`.
2. **No version-control writes.** No `git add/commit/stash/checkout/reset`.
   The lead reviews and commits.
3. **Dependencies.** Go: `go mod tidy` in `node/` is allowed; adding a new
   module is not without reporting why. Python: use the repo venv
   (`.venv/Scripts/python` on Windows); do not add dependencies beyond
   `python/pyproject.toml`.
4. **No dead or speculative code.** Every function is used or is part of a
   specified API and tested. No TODO stubs, no features beyond the spec, no
   copy-pasted logic (reuse `hierarchy`, the generated code, shared helpers).
5. **Quality gates.** Go: `gofmt`, `go vet ./...`, `go test -race` for your
   packages. Python: `ruff check`, `ruff format --check`, `mypy` (strict),
   `pytest` for your modules. All must pass.
6. **Style.** Match the existing code: doc comments on every exported
   identifier that explain behaviour and reasons; small types with one
   responsibility; dependencies passed in (constructor injection), never
   created inside business logic; interfaces declared by their consumer.
7. **Report.** Finish with: files created, test output summary, any
   deviation from this plan and why, open issues.

## W0 — Foundation (lead, done)

Protobuf contracts and generated code; `network` contract, conformance suite
and `memnet`; `hierarchy` (all of paper §4's math, property-tested);
exported surfaces of `overlay` and `p2p`; Python package skeleton.

## W1 — libp2p network (Go)

**Paths:** `node/internal/network/p2p/`.
**Implements:** `network.Network` and the frozen `p2p.Config`, `p2p.New`,
`(*Host).Addrs`.

* Host: `go-libp2p` with default transports and security; identity is an
  Ed25519 key loaded from / created at `Config.IdentityPath` (mode 0600,
  parent directories created), ephemeral when empty.
* DHT: `go-libp2p-kad-dht` in `ModeServer` with `ProtocolPrefix("/filenest")`
  (a private DHT, never the public IPFS one). Connect to `Config.Bootstrap`,
  bootstrap the DHT, and return from `New` once the routing table is non-empty
  (bounded wait) when bootstrap peers were given. Wrap the host with the
  routed host so `Request` can reach a peer known only by its ID (a leaf
  replying to a client it has never met).
* `ClosestPeers`: `GetClosestPeers`, add the local peer as a candidate, sort
  by XOR distance to `kbucket.ConvertKey(string(key))`, truncate to `count`.
  A short-lived cache is allowed (the contract tolerates staleness). With an
  empty routing table return just the local peer.
* `Request`/`Handle`: one stream per request. Frame:
  request = `uvarint(len) ‖ payload`, then close-write; response =
  `status byte (0 ok, 1 handler error) ‖ uvarint(len) ‖ payload or error
  text`. Enforce `network.MaxMessageSize` on both sides. Map
  protocol-not-supported to `ErrNoHandler`, dial failures to
  `ErrUnreachable`, a status-1 response to `*RemoteError`; honour ctx
  (deadline on the stream, reset on cancel) and cancel the handler's ctx when
  the stream is reset or the host closes. A request to `Self()` is served
  locally. Recover handler panics into an error response.
* Pub/sub: GossipSub; join each topic once; do not deliver the local peer's
  own messages.
* `Close` is idempotent; afterwards operations return `ErrClosed`.

**Tests:** `nettest.Run` with a factory that starts `n` hosts on
`/ip4/127.0.0.1/tcp/0`, bootstraps hosts 2..n from host 1 and waits until
every routing table holds the other `n-1` peers; identity persistence
(same file ⇒ same `Self()`); request to a peer not directly connected
(A–B, B–C connected, A requests C).

## W2 — Overlay engine (Go)

**Paths:** `node/internal/overlay/` except `api.go` and `protocols.go`.
**Implements:** the frozen `overlay.Node` method set on top of `hierarchy`,
`network` (interfaces only) and `wire.v1`. Suggested files: `codec.go` (wire
⇄ domain conversion and validation), `store.go` (hosted nodes, per-node
lock), `rootview.go`, `replicas.go`, `index.go`, `query.go`, `sync.go`,
`dedup.go`.

Behaviour (normative; see `ARCHITECTURE.md` §4 and `wire.proto`):

* **Config:** `New` validates: `Dimension > 0`; `Replication >= 1`;
  `ReadWeights` empty or `Replication` non-negative weights with positive sum;
  `Shrink` empty or `D` values in `[0,1]`; roots valid vectors of `Dimension`
  with radius 0. Zero `AckTimeout`/`RootPublishInterval` mean 2 s. Root keys
  are `DeriveKey(root, 1)`. Errors wrap `ErrInvalidArgument`.
* **Replica sets:** `R(t) = ClosestPeers(key, Replication)`. Write order
  `r_1..r_k`; read order starts at `r_j`, `j ~ π`, then wraps around. Each
  attempt waits `AckTimeout`; the next replica is tried on any error.
* **Index(cid, e)** at the origin: validate (`hierarchy.Validate`, non-empty
  CID) → `Decide(1, e, rootView)`; on create, add the new root to the local
  view and publish a `RootUpdate` immediately → send `IndexRequest` (target =
  the root's state as in the local view, `create` accordingly) in write order
  → wait for the matching `IndexedNotice` (keyed by CID) or ctx → record
  `H_p[cid]` and publish the `DedupRecord` to the replica set of
  `SHA-256(utf8(cid) ‖ "dedup")` (best effort) → return the leaf key.
  If no replica acknowledges, return an error.
* **INDEX handler**, under the node's lock: create the node from
  `target` on `create` (reject if `target.ref.key != DeriveKey(e, d)`); adopt
  `target` if the node is unknown; then `self = self.Absorb(e)` except on
  create. Depth `d < D`: `Decide(d+1, e, children)`; assign ⇒ child =
  `child.Absorb(e)`, forward with target = the child's state *before* the
  absorb; create ⇒ child = `NewCentroid(e)` with key `DeriveKey(e, d+1)`,
  forward with `create`. Depth `D`: add the entry (union origins if the CID
  exists). Release the lock, acknowledge, then asynchronously: `SYNC` the
  delta to `R(t) \ {self}` (one attempt each), forward `INDEX` in write order
  (log if every replica fails) or, at the leaf, send `IndexedNotice` to the
  origin. Depth-1 nodes are marked dirty for root gossip.
* **Root view:** genesis roots, merged with a `RootView` snapshot from up to
  three connected peers at `Start`, and with `RootUpdate` gossip. Merge rule:
  unknown key ⇒ insert; known ⇒ replace if the incoming count is higher (equal
  count: keep the larger radius). Every `RootPublishInterval`, publish dirty
  depth-1 nodes this peer applied writes to and apply them to its own view.
* **Search(q)**: validate embedding, threshold (`MatchRadius`), shrink
  (`D` values in `[0,1]`; nil ⇒ config) → roots passing
  `Explore(e_q, β, λ_1, root)`; none ⇒ complete empty result → random 16-byte
  query id, register a collector, split credit 1 evenly (`math/big.Rat`,
  wire form `RatString`) and send `QueryRequest`s in read order; an
  unreachable root returns its credit as a failed branch → wait until the
  recovered credit is exactly 1 or ctx is done → merge matches by CID (max
  similarity, union of origins), sort by similarity descending (CID
  ascending on ties), apply `Limit`. `Complete` = credit 1 and no failed
  branch.
* **QUERY handler**: validate, acknowledge, then asynchronously: unknown node
  ⇒ return the credit; leaf ⇒ `Matches` over the entries, return matches and
  credit; routing node ⇒ children passing `Explore(e_q, β, λ_{d+1}, child)`;
  none ⇒ return the credit; else forward with credit/|A| each in read order
  and return the credit of unreachable children with their count in
  `failed_branches`. Never hold a node lock across network calls.
* **RESULT handler**: deliver to the collector of `query_id`; ignore unknown
  ids. Reject malformed or out-of-range credit.
* **SYNC handler**: merge last-writer-wins by count (node state and child);
  union entry origins; create the node if unknown.
* **Deduplicate(cid)**: `H_p` hit ⇒ duplicate (send `AddOrigin` to the leaf's
  replica set if the local peer is not yet an origin); else `DedupGet` in read
  order over the dedup key's replica set; record found ⇒ cache in `H_p`,
  `AddOrigin` at the leaf (write order), return true; otherwise false.
* **ORIGIN / DEDUP-GET / DEDUP-PUT / ROOTVIEW handlers** as in `wire.proto`
  (dedup put: first record per CID wins; origin at an unknown leaf or CID is an
  error so the sender tries the next replica; a successful origin change is
  `SYNC`ed).
* **Status**: counts from the store and root view; `Parameters` from config.
* **Close**: unregister handlers (`Handle(p, nil)`), cancel the subscription
  and background goroutines, wait for them.

**Tests** (on `memnet`, deterministic seeds, `-race`):
1. *Exactness (Lemma 1):* 16 peers, `D = 3`, 4 genesis roots, dim 32,
   `k_r = 1`; index ≥ 400 clustered embeddings from random origins; after
   root views converge, ≥ 40 queries return exactly the brute-force set
   (`hierarchy.Matches` over everything indexed) with `Complete`.
2. *Failover:* same with `k_r = 3`; after `SYNC` settles, close three peers
   (not the querying one); queries remain exact and complete; indexing still
   succeeds.
3. *Shrink:* `λ = 0` answers ⊆ `λ = 1` answers; `λ = 1` equals brute force.
4. *Dedup:* index CID at A; `Deduplicate` at B is true and the CID's origins
   become {A, B} in search results; unknown CID is false.
5. *Root creation:* an embedding far from every root creates a depth-1
   vector that appears in every peer's root view.
6. *Validation:* bad dimension, NaN, threshold, shrink, config ⇒
   `ErrInvalidArgument`.
7. Unit tests for credit accounting and the result collector.

## W3 — Node daemon (Go)

**Paths:** `node/internal/api/`, `node/internal/config/`,
`node/cmd/filenestd/`.

* `api`: `type Service interface { Deduplicate; Index; Search; Status }`
  (the subset of `*overlay.Node` it uses, declared here, its consumer);
  `NewServer(Service, Options) *Server` implementing
  `nodev1.NodeServiceServer`; proto ⇄ overlay conversion; error mapping
  (`overlay.ErrInvalidArgument` ⇒ `InvalidArgument`, deadline ⇒
  `DeadlineExceeded`, cancel ⇒ `Canceled`, otherwise `Internal`). Search
  context: a default timeout when the caller set none, and when it did, end
  the search slightly before the caller's deadline so partial results
  (`complete = false`) are still delivered. Tests over `bufconn` with a fake
  `Service`.
* `config`: load the genesis JSON with `protojson` (unknown fields are an
  error), validate it, and build `overlay.Config` from genesis + peer-local
  options (`hierarchy.NewSchedule`, roots). Tests with temp files, including
  invalid genesis files.
* `cmd/filenestd`: flags `-genesis` (required), `-identity`
  (`filenest.key`), `-listen` (repeatable, `/ip4/0.0.0.0/tcp/4001`),
  `-bootstrap` (repeatable), `-api` (`127.0.0.1:7070`), `-ack-timeout` (2s),
  `-shrink`, `-read-weights` (comma lists), `-root-publish-interval` (2s),
  `-search-timeout` (10s), `-log-level`. Composition root: `p2p.New` →
  `overlay.New` → `Start` → gRPC server; print the p2p addresses; graceful
  shutdown on SIGINT/SIGTERM. Keep `main` a thin wrapper over a testable
  `run(ctx, args, stdout) error`.

## W4 — Embedding service (Python)

**Paths:** `python/src/filenest/embedder/`, `python/tests/embedder/`,
`deploy/embedder/`.

* `encoder.py`: `Encoder` ABC — `model_name`, `dimension`,
  `max_input_tokens`, `modalities`, `encode_texts(texts, kind) -> np.ndarray`
  (float32, `(n, dim)`, L2-normalised). `SentenceTransformerEncoder` wraps a
  loaded model (injected; `from_pretrained(name, device, max_seq_length,
  batch_size)` performs the lazy import and download). Queries use the
  model's `"query"` prompt when the model defines one; documents use none.
* `service.py`: `EmbedderServicer(encoder)` implementing
  `EmbedderServiceServicer`; `INVALID_ARGUMENT` for unspecified kind, empty
  batch, batch above a cap, missing or empty text.
* `server.py`: `serve(encoder, address, ...) -> grpc.Server` and `main()`
  (`filenest-embedder`): `--address` (`0.0.0.0:50051`), `--model`
  (`$FILENEST_EMBEDDER_MODEL`, default `Qwen/Qwen3-Embedding-0.6B`),
  `--device`, `--max-seq-length` (8192), `--batch-size`; generous message
  size limits; graceful shutdown on SIGTERM.
* Tests with a deterministic fake `Encoder` over an in-process gRPC server,
  and prompt selection with a stub model (no downloads in tests).
* `deploy/embedder/`: `install.sh` (on the server: venv, `pip install
  ".[embedder]"`, CUDA wheel index override), a systemd **user** unit,
  `deploy.sh` (from a dev machine: copy `python/`, run `install.sh`, restart
  the unit; SSH key authentication only, no credentials in files) and a
  README with the steps.

## W5 — Python client: SDK, CLI, bootstrap, calibration

**Paths:** `python/src/filenest/{sdk/,extract.py,ingest.py,search.py,
bootstrap.py,calibrate.py,cli.py}`, `python/tests/` except
`python/tests/embedder/`.

* `sdk/embedder.py` `EmbedderClient`: `embed_documents`, `embed_query`
  (numpy float32), `model_info`; client-side batching.
* `sdk/node.py` `NodeClient`: `deduplicate`, `index`, `search` (threshold,
  limit, shrink, timeout), `status`; returns frozen dataclasses, not protos.
* `sdk/storage.py`: `ContentStore` protocol (`add(data, name) -> cid`,
  `cat(cid) -> bytes`) and `KuboStore` (Kubo RPC `/api/v0/add?cid-version=1`,
  `/api/v0/cat`, via `httpx`).
* `extract.py`: registry from file suffix to text extractor (`.txt`, `.md`
  for now); unsupported content raises before anything is uploaded.
* `ingest.py` `Ingestor(store, embedder, node, extractor)`: read → extract →
  `store.add` → `node.deduplicate` → (if new) `embed_documents` →
  `node.index`; returns a result with status `indexed`/`duplicate`.
* `search.py` `Searcher(embedder, node)`.
* Compatibility guard: refuse to run when the embedder's model or dimension
  differ from the node's `Parameters`.
* `bootstrap.py`: `build_genesis(embeddings, k, eta, beta0, max_depth,
  replication, model)`: spherical k-means (scikit-learn on normalised
  vectors, centroids renormalised, counts = cluster sizes),
  `alpha1 = Q_eta(min angle to T_1)`, validation `beta0 < alpha1 < pi` with
  an actionable message; JSON output via `json_format`.
* `calibrate.py`: per-depth binary search for
  `λ*_d = min{λ : R̂_d(λ) ≥ ρ_d}`, `ρ_d = 1 − (1 − ρ)/D`, reference answers
  from exact (`λ = 1`) searches, queries with empty answers skipped.
* `cli.py` (`filenest`): `add PATH...`, `search TEXT`, `status`,
  `bootstrap`, `calibrate`; `--node` (`$FILENEST_NODE`, `127.0.0.1:7070`),
  `--embedder` (`$FILENEST_EMBEDDER`, `192.0.2.10:50051`), `--ipfs-api`
  (`$FILENEST_IPFS_API`, `http://127.0.0.1:5001`). Thin: parsing and wiring
  only.
* Tests with in-memory fakes for the three ports, in-process fake gRPC
  servicers for the SDK clients, `httpx.MockTransport` for Kubo, synthetic
  data with known answers for bootstrap and calibration.

## W6 — Integration (lead)

Done: `scripts/e2e_local.py` builds `filenestd`, starts several peers on
loopback (real libp2p), indexes from every peer through the Python SDK and
checks every answer against brute force plus deduplication; it runs in CI
next to buf lint + generated-code drift check, Go vet/test -race and
Python ruff/mypy/pytest. The embedding service runs on 192.0.2.10
(`Qwen/Qwen3-Embedding-0.6B` on the RTX PRO 6000, systemd user unit,
`deploy/embedder/deploy.sh`). Remaining: a first network bootstrapped from
a real corpus with the real model and IPFS.

## Phase 3 — next workstreams

Each is independent of the others and builds on the existing contracts.

* **W7 Evaluation harness** (`node/cmd/fnsim`, memnet): many logical peers
  in one process; messages per query and per insertion, recall vs `λ`, load
  per peer, effect of `D`, `K`, `(η, β₀)` — the data for paper §6.
* **W8 Churn re-replication** (overlay): when `ClosestPeers(key, k_r)` of a
  hosted node changes, push its state to new members; a "not hosted" reply
  for QUERY so an empty newcomer is not mistaken for an empty subtree.
* **W9 Persistence** (overlay store behind an interface): hosted nodes,
  `H_p` and dedup records survive restarts. **Done**: `overlay.stateStore`
  with a bbolt state file selected by `overlay.Config.StatePath`
  (`overlay.db` in the app's home), the root view persisted too, restored
  nodes pulled from their replicas on start; see `ARCHITECTURE.md` §4
  (Persistence). New dependency: `go.etcd.io/bbolt` (pure Go, one file,
  crash-safe transactions; SQLite would need cgo or a much larger
  translation of it).
* **W10 Lookup cache** (p2p): short-lived `ClosestPeers` cache; every hop
  currently pays a full Kademlia lookup.
* **W11 Content types** (python `extract`): PDF and other formats; images
  once a multimodal model is chosen (`Content` oneof in embedder.v1).

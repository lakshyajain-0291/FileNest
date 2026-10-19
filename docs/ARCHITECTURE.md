# FileNest v2 — Architecture

FileNest is a peer-to-peer semantic search system over content stored in an
external content-addressed store (IPFS). This document maps the paper
*FileNest: Distributed Semantic Retrieval over Decentralized Data* onto code.
Section numbers (§) refer to the paper.

## 1. Layers

```
 ┌─────────────────────── application layer (Python) ───────────────────────┐
 │  filenest CLI / SDK            bootstrap tool        calibration tool     │
 │  add: file → IPFS → CID → dedup → E(f) → Index                           │
 │  search: text → E(q) → Search                                            │
 └───────┬───────────────────────────┬──────────────────────────┬──────────┘
         │ gRPC  node.v1             │ gRPC  embedder.v1        │ HTTP (Kubo RPC)
         ▼                           ▼                          ▼
 ┌──────────────────── filenestd (Go) ───────┐  ┌─ embedder (Python) ─┐  ┌──────┐
 │ api       gRPC adapter (node.v1)          │  │ E: text → R^n        │  │ IPFS │
 │ overlay   FileNest protocol engine        │  │ GPU server 192.0.2.10 │  └──────┘
 │           index / query / sync / dedup /  │  └──────────────────────┘
 │           root view, replica selection    │
 │ hierarchy pure math of §4 (no I/O)        │
 │ network   contract: Messenger, Locator,   │
 │           Broadcaster                     │
 │   ├─ p2p     libp2p + Kademlia + GossipSub│
 │   └─ memnet  in-process (tests, simulation)│
 └───────────────────────────────────────────┘
```

Language split, as agreed: **Go** for everything that speaks the
peer-to-peer protocol; **Python** for linear workflows and third-party APIs
(IPFS, the embedding model, scikit-learn).

Dependency rule: arrows point down only. `overlay` imports `hierarchy` and
the `network` *interfaces*; it never imports `p2p` or `memnet`. Only
`cmd/filenestd` (the composition root) knows which network implementation
runs. The Go node never sees files, text, IPFS or the model; the Python
layer never sees tagging vectors, keys or peers' routing state.

## 2. Contracts (API-first)

All cross-component interfaces are written before their implementations.

| Contract | Location | Between |
|---|---|---|
| Overlay wire protocol | `proto/filenest/api/wire/v1/wire.proto`, `node/internal/overlay/protocols.go` | peer ↔ peer |
| Node local API | `proto/filenest/api/node/v1/node.proto` | Python ↔ filenestd |
| Embedding service | `proto/filenest/api/embedder/v1/embedder.proto` | Python ↔ embedder |
| Genesis file | `proto/filenest/api/genesis/v1/genesis.proto` (JSON) | bootstrap tool → every peer |
| Network layer | `node/internal/network/network.go` + conformance suite `network/nettest` | overlay ↔ network impl |
| Overlay engine | `node/internal/overlay/api.go`, `node.go` method set | api/cmd ↔ overlay |

Generated code (`node/gen`, `python/src/filenest/api`) is committed and
regenerated with `scripts/gen-proto.sh`; never edit it by hand.

## 3. Network layer

`network.Network` exposes exactly what the paper needs from the substrate:

* `Messenger` — request/response on a named protocol. An empty response is
  an acknowledgment; it drives the timeout-and-retry of §5.1.
* `Locator.ClosestPeers(key, k)` — `DHTLookup_k` of §5.1. `k = 1` is the
  `DHTLookup` of §4.3. The local peer is a candidate.
* `Broadcaster` — best-effort dissemination; used for the replicated
  depth-1 view `T_1`.

`p2p` implements it with go-libp2p: one stream per request
(length-prefixed frames), go-libp2p-kad-dht in server mode with a private
protocol prefix (`/filenest`) for `ClosestPeers`, and GossipSub for topics.
`memnet` implements it in-process with an exact XOR-distance lookup; it is
used by overlay tests and for simulating many logical peers on one machine
(§1: "multiple logical peer instances may be executed on a single physical
device"). Both pass the same conformance suite.

Peers that cannot be dialled directly (behind a firewall or NAT) join
through circuit relays (`-relay`): they hold a reservation on peers running
`-relay-service` and advertise `…/p2p/<relay>/p2p-circuit` addresses, so
every protocol, the DHT and GossipSub reach them over the relay. The relay
service runs without per-connection limits (FileNest traffic is not
bootstrap-only), and libp2p's per-IP connection limits are lifted because
many logical peers may share one machine.

DHT key-value storage is deliberately *not* part of the contract: dedup
records are stored by the overlay at the responsible peers of their key,
the same way tagging-vector state is, so there is one placement and
replication mechanism instead of two.

## 4. Overlay engine

### State held by a peer (paper Fig. "State and messages of a single peer")

* **Root view** `T_1`: `key → (t, c, ψ)` for every depth-1 vector, at every
  peer. Initialised from genesis, merged from a connected peer's snapshot on
  start, kept current by gossip (`RootUpdate`, last-writer-wins by count).
* **Hosted nodes**, for each tagging vector the peer is in the replica set
  of: its own state `(t, c, ψ)` and either the **children table**
  `key → (t, c, ψ)` (depth < D) or the **leaf entries**
  `cid → (embedding, origins)` (depth = D).
* **Dedup state**: the local table `H_p` and the dedup records whose key it
  is responsible for.

**Persistence** (an engineering addition; the paper assumes peers keep
their state). All of the above survives a restart when the node is given a
state file (`overlay.Config.StatePath`; `filenest start` uses
`overlay.db` in its home, `filenestd` and tests keep state in memory). The
in-memory maps stay the working copy that operations read; every change
(INDEX applied, SYNC or pulled state merged, origin added, dedup record or
`H_p` entry stored, root view merged) is written through under the lock
that orders it, and before the request that caused it is acknowledged, so
a replica never acknowledges what it would forget. The file is a bbolt
database: one file, atomic durable transactions, so a kill leaves the last
completed write and never part of one. Records are `wire.v1` messages
decoded by the same validating codec as peer messages, and the file is
bound to its network (a digest of the genesis parameters), so a damaged or
foreign file stops the node instead of being loaded. `Start` restores the
state before registering any handler, merges each hosted root's own state
into the root view and gossips it (writes are gossiped only once per
publish interval, so the last ones may never have left the peer), and then
pulls every restored node from its other replicas in the background to
merge the writes it missed while down. The root view is persisted too:
after the whole network restarted, a root that indexing created is in no
genesis, and gossip alone would not reliably bring it back to every peer;
a peer missing it would leave it out of searches and still report them
complete.

The routing state of a child lives in its parent's children table, because
both the creation rule and the pruning test consult it there; the child's
responsible peer keeps the same values as its own state (and is the
authority for depth-1 vectors, which have no parent peer).

### Indexing (§4.5, §4.6)

1. Origin applies the creation rule at depth 1 against its root view:
   assign to the nearest root within `α_1`, or create a new root (gossiped).
2. `INDEX` goes to the replica set of the chosen vector, primary first,
   next replica after `τ` without acknowledgment.
3. The receiver, under the node's lock: absorbs `e` into its own state; at
   depth `d < D` applies the creation rule over its children (absorbing into
   or creating a child) and forwards `INDEX` one depth down; at depth `D`
   stores the entry and sends `INDEXED` to the origin. It acknowledges after
   applying, and replicates the change to the rest of the replica set with
   `SYNC` asynchronously.

An `INDEX` carries the target's state as the sender knows it, so a replica
that has no state for the node (failover before the first `SYNC` arrived,
or a genesis root seen for the first time) adopts it instead of failing.

### Query (§4.7, §5.3)

The client tests `T_1` locally with `φ(e_q, t) ≤ β_q + λ_1 ψ` and sends
`QUERY` to every passing root (replica chosen by `π`, §5.1). Each reached
node tests its children with `λ_{d+1}` and forwards; leaves return matches
directly to the client in `RESULT`.

**Termination** (an engineering addition the paper leaves open): each
`QUERY` carries an exact rational credit. The client starts with 1, a node
divides its credit evenly among the children it forwards to, and any node
that does not forward all of it (leaf, all children pruned, unreachable
child) returns the remainder in a `RESULT`. The query is complete when the
client has recovered credit 1 (weight-throwing termination detection).
Only leaves and dead ends send `RESULT`, as in the paper.

With `λ = 1` the answer equals the brute-force set `M(q)` (Lemma 1); the
overlay test suite checks exactly this.

### Replication (§5.1)

`R(t) = ClosestPeers(k(t,d), k_r)`. Writes go to `r_1` then fail over in
order; queries start at `r_j, j ~ π`. The peer that applies a write sends
`SYNC` deltas (own state + changed child or entry) to the others, which merge
last-writer-wins by count, so deltas are idempotent and order-tolerant.

Replica sets change when peers leave or join: the DHT then names a new
member that holds no state for the node (as is a peer restarted without a
state file). Such a peer must not answer as an empty subtree. Whenever it has to act on a node it does not hold (QUERY,
INDEX, SYNC, ORIGIN), it first pulls the node's full state from the other
members of the replica set (`/filenest/node/1`) and merges it: lazy
re-replication. Dedup lookups likewise ask further replicas when one has no
record.

### Deduplication (§5.2)

`Deduplicate(cid)` checks `H_p`, then the dedup record at
`SHA-256(cid ‖ "dedup")`. On a hit the local peer is added to the entry's
origins at the leaf (`ORIGIN`) and indexing is skipped. After a successful
`Index`, the origin records the CID in `H_p` and publishes the record (CID,
leaf, first origin) to the key's replica set.

## 5. Embedding service

`E` is a black box behind `embedder.v1`. Default model:
**`Qwen/Qwen3-Embedding-0.6B`** — 0.6B parameters (≈1.2 GB in fp16, runs on
one GPU or, slowly, on CPU), 1024-dimensional output, long context,
multilingual, Apache-2.0, strong on retrieval benchmarks, and
instruction-aware: queries are encoded with its `query` prompt and documents
without, which is why the API distinguishes `INPUT_KIND_QUERY` from
`INPUT_KIND_DOCUMENT`. The model is configuration
(`FILENEST_EMBEDDER_MODEL`); a smaller model such as
`BAAI/bge-small-en-v1.5` can be substituted on weak hardware. Every network
is bound to one model through its genesis file, and the CLI refuses to index
or search if the embedder serves a different model or dimension.

The `Content` oneof in the API is the extension point for further
modalities (§4.1 allows jointly trained image/text encoders).

## 6. Paper → code

| Paper | Code |
|---|---|
| `sim`, `φ`, triangle inequality | `hierarchy.Cosine`, `hierarchy.Angle` |
| `k(t,d) = H(bytes(t⁽¹⁾) ‖ d)` | `hierarchy.DeriveKey` |
| `α_d` schedule `(η, β₀, D)` | `hierarchy.NewSchedule`; `α_1` from `filenest bootstrap` |
| creation rule, ties by key | `hierarchy.Schedule.Decide` |
| centroid + covering radius update | `hierarchy.Centroid.Absorb` |
| pruning test, Lemma 1, `λ_d` | `hierarchy.Explore` |
| leaf test `sim ≥ θ_q` | `hierarchy.Matches` |
| `DHTLookup_k` | `network.Locator.ClosestPeers` |
| INDEX / QUERY / RESULT / SYNC | `overlay` handlers, `wire.v1` |
| replicated responsibility, `τ`, `π` | `overlay` replica selection, `Config.AckTimeout/ReadWeights` |
| pre-indexing dedup, `H_p` | `overlay` dedup, `Node.Deduplicate` |
| `T_1` bootstrap from `C_0`, `K` | `filenest bootstrap` (spherical k-means) → genesis |
| `λ*_d` calibration | `filenest calibrate` (binary search, `ρ_d = 1-(1-ρ)/D`) |
| storage layer, `CID(f)` | `filenest.sdk.storage` (Kubo RPC) |

## 7. Known limitations

* **Churn.** Re-replication is lazy: a new replica-set member pulls a
  node when an operation first touches it. If more than `k_r − 1` members
  of a set leave before that happens, the node is lost; a node created
  partially (when no replica could be reached during the pull) stays
  partial.
* **Persistence.** A restarted peer serves the state it had until the
  background pull of its nodes has merged what it missed; a node created
  while it was down reaches it only lazily, when an operation touches it.
* **Lookup cost.** Every hop performs a Kademlia lookup for the replica
  set; no cache yet.
* **At-least-once delivery.** INDEX retries after a lost acknowledgment can
  absorb an embedding twice (counts drift up, the covering invariant still
  holds); RESULT, SYNC and `IndexedNotice` get a single attempt, so a lost
  RESULT ends a search incomplete at its deadline.
* **Root view size.** A `RootView` snapshot must fit `MaxMessageSize`
  (4 MiB): about 1000 roots at 1024 dimensions.
* **Security.** Peers are trusted: no authentication of overlay messages,
  and the embedding service is plaintext gRPC without authentication.
* Not implemented from the paper: radius tightening from children (§4.6,
  optional), load-distributed writes (§5.1, future work), chunk-level
  dedup, non-text modalities.

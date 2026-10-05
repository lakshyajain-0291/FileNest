# Protocol tracing

`filenestd -trace FILE` writes one JSON object per line for every protocol
step of the overlay engine (`overlay.Config.Trace`, a `*slog.Logger` with a
JSON handler). Tracing is off by default and changes no behaviour. It exists
for diagnostics and for the experiment harness (`harness/`), whose report
reconstructs message flows from it.

## Record format

Every record is a `log/slog` JSON record:

```json
{"time":"2026-10-05T10:01:02.345678+05:30","level":"INFO","msg":"query.eval","peer":"12D3Koo…","query":"9f…","node":"3a…","depth":2,"explored":1,"total":4,"hosted":true}
```

* `msg` is the event name below; `peer` is the local peer ID and appears
  on every record.
* Keys of tagging vectors (`node`, `root`, `leaf`, `key`) are full lowercase
  hex (64 characters); query IDs (`query`) are lowercase hex (32
  characters); peers are peer-ID strings.
* `ms` is a duration in milliseconds (float); `err` is an error message;
  `credit` is an exact rational string as on the wire (`"1"`, `"1/12"`).
* `to` always names the remote peer a message went to (or was attempted
  to); `attempts` counts attempts made, including when all failed.
* Attributes not listed for an event are never emitted; listed attributes
  are always emitted.

## Events

### Indexing (paper §4.5)

| Event | Emitted by | Attributes |
|---|---|---|
| `index.begin` | origin, before sending INDEX | `cid`, `root`, `create` |
| `index.apply` | receiver of INDEX, after applying it | `cid`, `node`, `depth`, `create`, `adopted` (state taken from the sender because neither this peer nor, after a `node.pull`, any other replica held the node), `from` |
| `index.forward` | routing node, once a child replica acknowledged | `cid`, `node` (child), `depth` (child), `create`, `to`, `attempts` |
| `index.stored` | leaf, after storing the entry | `cid`, `node`, `origin` |
| `index.done` | origin, on the leaf's notice | `cid`, `leaf`, `ms` |
| `index.fail` | origin or routing node, when no replica acknowledged or the wait ended | `cid`, `node`, `depth`, `err` |

### Query (paper §4.7, §5.3)

| Event | Emitted by | Attributes |
|---|---|---|
| `query.begin` | client | `query`, `explored` (roots passing the test), `total` (roots in view), `radius` (β_q, radians) |
| `query.eval` | node receiving QUERY | `query`, `node`, `depth`, `client`, `hosted` (false: neither this peer nor, after a `node.pull`, any other replica holds the node; credit returned), `explored`, `total` (children; 0 at a leaf), `matches` (leaf; 0 otherwise) |
| `query.forward` | client or node, per child or root sent to | `query`, `parent` (the evaluating node; empty at the client), `node`, `depth`, `to` (acknowledging peer, empty if none), `attempts`, `ok` |
| `query.result` | client, per RESULT received | `query`, `node` (the evaluated node), `from`, `matches`, `credit`, `failed`, `duplicate` (a second RESULT for the node, ignored) |
| `query.done` | client, when Search returns | `query`, `complete`, `failed`, `results`, `ms` |

### Replication (paper §5.1)

| Event | Emitted by | Attributes |
|---|---|---|
| `replica.failover` | sender, when an attempt fails and another replica is tried | `proto`, `key`, `to` (the replica that failed), `attempt` (1-based), `err` |
| `sync.send` | primary, per replica | `node`, `depth`, `to`, `ok` |
| `sync.apply` | replica, after merging | `node`, `depth`, `from` |
| `node.pull` | peer about to act on a node it holds no state for (QUERY, INDEX without create, SYNC of a node with count above 1, ORIGIN), once it has asked the other replicas of the node's key for their state; concurrent needs of one node share one pull | `node`, `depth`, `found` (some replica held the node), `from` (number of replicas whose state was merged), `children`, `entries` (held after merging), `ms` |

### Depth-1 view and deduplication (paper §4.2, §5.2)

| Event | Emitted by | Attributes |
|---|---|---|
| `root.publish` | peer gossiping a depth-1 state | `root`, `count` |
| `root.merge` | peer receiving a RootUpdate or snapshot | `root`, `from`, `accepted` |
| `dedup.check` | origin, per Deduplicate | `cid`, `result` (`local-hit`; `remote-hit`; `miss`: every replica that answered had no record; `lookup-failed`: none answered) |
| `dedup.origin` | leaf, after adding an origin | `cid`, `leaf`, `origin` |

# App on a four-node network: what works and what does not (2026-10-19)

Method: `scripts/app_network.py` ran four `filenest start` nodes on one
Windows machine, each with its own home, ports, identity and IPFS: **S1**,
a server (`--public <LAN IP> --relay-service --serve-lan`), and laptops
**L1–L3** that joined through its invitation. The network used
`data/genesis.json` (Qwen3-Embedding-0.6B, 1024 dimensions, depth 3,
3 replicas, 20 roots) and the embedding service on 192.0.2.10. `exercise`
added 16 newsgroup posts per node (two topics each), 3 duplicates and one
unsupported file, searched 8 topics from every node, opened files across
nodes, used S1 from the LAN as a thin client, and stopped and restarted
L3. The desktop app was run against L2 and L3. Every node's event log
(docs/TRACING.md) was merged with `fnlogs`; search answers were compared
with brute force over the same files.

## Works

| Area | Evidence |
|---|---|
| Network formation | All four nodes connected to all others; laptops reached S1 through the invitation; the root view converged (20 → 26 roots) on every node. |
| Adding | 80 of 80 accepted files indexed, median 91 ms each (embedding 48 ms on the GPU, IPFS 23 ms, overlay 5 ms); every one reached a leaf (`index.stored`) and was applied on 3 replicas. 3 of 3 duplicates were recognised across nodes; the unsupported file was refused before upload. |
| Search | 159 of 159 searches answered and complete, median 65 ms (55 ms is embedding the query; the network part has a median of 9 ms). Every node returns the same answer, and no match above the threshold was missed compared with brute force (32 searches at threshold 0.3). |
| Opening files | 22 of 22 previews and downloads of files added on other nodes, through IPFS. |
| Relay copies | Laptops' relay (S1) acknowledges keep-a-copy requests in under 1 ms and pins in the background. |
| Thin clients | From the LAN, S1 answers 401 without a token and 200 with one. |
| One node down | With L3 stopped, every search stayed complete (replication 3). |
| Desktop app | Attaches to a running node and leaves it alone on quit; starts a stopped node detached and shows its UI in about 3 s; a crashed app leaves its node running; Quit stops the node it started. The Windows installer builds and bundles `filenest`. |

## Does not work (most serious first)

1. **Fixed (2026-10-19): the index did not survive restarts.** After every
   node restarted, no node hosted any entry and searches returned nothing,
   yet still said *complete*; the libraries still listed 67 files. With W9
   each node keeps what it hosts in its home: on a fresh four-node network
   stopped and started again, every node came back with its entries (43–57)
   and searches returned the same answers, complete. Still open (PLAN W8):
   nothing re-replicates state to a node that joins later (a fifth node
   hosted nothing) or away from one that leaves for good. The lab server's
   node runs a build from before W9: its index is still in memory only.
2. **The default threshold 0.4 hides most relevant files.** With this model
   and descriptive queries, relevant posts have a median similarity of
   about 0.31; only 17 % reach 0.4 (precision 100 %). At 0.3: 56 % recall,
   97 % precision; ranking is good (95 % of the brute-force top 5 are
   relevant). The lab bundle also uses 0.4. *Calibrate the threshold on a
   real corpus and lower the bundle's default.* Calibrated on all 1,000
   posts and 192 queries in [EXPERIMENTS.md](EXPERIMENTS.md#default-search-threshold):
   0.30 is recommended. Recall rises from 0.23 to 0.56 and precision falls
   from 0.78 to 0.58 against strict 20-topic labels. Changing the bundle
   and the `network create` default is still open.
3. **Searches slow down while a node is down.** With L3 stopped, searches
   took 1–9 s instead of about 65 ms: each hop first tried the dead replica
   and waited the full 2 s acknowledgement timeout before failing over.
   *Fail fast for peers known to be disconnected (or remember recent
   failures), PLAN W10.*
4. **Fixed (2026-10-19): a node could not be stopped cleanly from outside
   on Windows.** The desktop app's Stop and Quit, and `app_network.py down`,
   terminated the process: no `node.stop` record, the routing table not
   saved, IPFS killed with it. Now `filenest stop` asks the node to shut
   down over its loopback API (`POST /api/v1/node/stop`), as Ctrl+C does,
   and waits until it has freed its ports; the app and the script use it
   and terminate the process only if it fails. On Windows a stop takes
   about 0.5 s, leaves `node.stop` with an empty `err`, and the node can
   be started again at once.
5. **Search results from other nodes show a CID, not a name.** Names are
   kept only in the adding node's library, not in the index.
6. **Embeddings depend on batching.** The same file embedded alone or in a
   batch differs by up to 0.02 in cosine similarity, so files right at the
   threshold may appear or not. In aggregate the effect is small: embedding
   1,000 posts 32 per request instead of singly moved recall and precision
   by at most 0.01 ([EXPERIMENTS.md](EXPERIMENTS.md#default-search-threshold)).

## Reproduce

```bash
python scripts/app_network.py up
python scripts/app_network.py exercise
python scripts/app_network.py report      # var/appnet/report.md
python scripts/app_network.py down
```

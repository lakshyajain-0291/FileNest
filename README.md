# FileNest

Peer-to-peer semantic search over decentralized, content-addressed storage.
No peer holds the whole index: content embeddings are organised in a
hierarchy of tagging vectors whose routing state is spread over the peers by
a DHT, and queries are pruned with covering radii so that pruning never drops
a match. When part of the network does not answer, a search says so
(`complete=false`) instead of returning a silently partial answer.

Status: research prototype. This code accompanies the preprint *FileNest:
Rethinking Index Placement for Fault-Tolerant Decentralized Semantic Search*
(link to follow).

* Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
* Development plan and workstreams: [docs/PLAN.md](docs/PLAN.md)
* Set up a server and laptops: [docs/SETUP.md](docs/SETUP.md); using FileNest: [docs/USER_GUIDE.md](docs/USER_GUIDE.md)

| Directory | Contents |
|---|---|
| `proto/` | API contracts (protobuf): overlay wire protocol, node API, embedder API, genesis |
| `node/` | `filenestd`, the Go peer: libp2p network layer, overlay engine, local gRPC API |
| `python/` | embedding service, client SDK and `filenest` CLI |
| `desktop/` | the desktop app (Electron): runs the node in the background, shows its web UI |
| `deploy/` | deployment of the embedding service |
| `scripts/` | code generation and local tooling |

## Quick start

Requirements: Go ≥ 1.26, Python ≥ 3.10; for real content, an IPFS (Kubo)
daemon and the embedding service (`deploy/embedder/README.md`).

```bash
python -m venv .venv && .venv/bin/pip install -e "./python[dev,bootstrap]"
(cd node && go test -race ./...)        # Go unit and network tests
(cd python && pytest)                   # Python tests
python scripts/e2e_local.py             # 5 real peers on loopback, answers vs brute force
```

Starting a network:

```bash
# 1. Once per network: genesis from a representative corpus (needs the embedder)
filenest bootstrap --corpus corpus/ --k 16 --beta0-deg 15 --depth 3 --out genesis.json

# 2. Every peer: the first starts the network, the others join through it
(cd node && go build -o ../bin/filenestd ./cmd/filenestd)
bin/filenestd -genesis genesis.json -listen /ip4/0.0.0.0/tcp/4001
bin/filenestd -genesis genesis.json -bootstrap /ip4/<ip>/tcp/4001/p2p/<peer-id>

# 3. Use it (talks to the local peer, the embedder and IPFS)
filenest add notes/*.md
filenest search "decentralised search without a central index"
filenest get <cid> --out result.md
filenest status
```

`filenestd` prints its `p2p address:` lines (use one for `-bootstrap`) and
its `api address:`. The CLI reads `FILENEST_NODE`, `FILENEST_EMBEDDER` and
`FILENEST_IPFS_API` (defaults `127.0.0.1:7070`, `127.0.0.1:50051`,
`http://127.0.0.1:5001`).

## Authors

FileNest is written by Aradhya Mahajan ([@Aradhya2708](https://github.com/Aradhya2708))
and Lakshya Jain ([@lakshyajain-0291](https://github.com/lakshyajain-0291)) at IIT Jodhpur.
MIT licensed; see [LICENSE](LICENSE).

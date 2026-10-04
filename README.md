# FileNest

Peer-to-peer semantic search over decentralized, content-addressed storage.
No peer holds the whole index: content embeddings are organised in a
hierarchy of tagging vectors whose routing state is spread over the peers by
a DHT, and queries are pruned with covering radii so they never miss a match.

This branch (`filenest-v2`) is a from-scratch implementation of the paper
*FileNest: Distributed Semantic Retrieval over Decentralized Data*.

* Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
* Development plan and workstreams: [docs/PLAN.md](docs/PLAN.md)

| Directory | Contents |
|---|---|
| `proto/` | API contracts (protobuf): overlay wire protocol, node API, embedder API, genesis |
| `node/` | `filenestd`, the Go peer: libp2p network layer, overlay engine, local gRPC API |
| `python/` | embedding service, client SDK and `filenest` CLI |
| `deploy/` | deployment of the embedding service |
| `scripts/` | code generation and local tooling |

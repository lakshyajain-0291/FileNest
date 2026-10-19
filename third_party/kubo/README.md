# Kubo (IPFS)

FileNest ships the `ipfs` executable of [Kubo](https://github.com/ipfs/kubo)
next to `filenest` in its release archives and desktop app, so that nothing
else needs installing; `node/internal/kubo` runs it as the node's private
IPFS. The version is `kubo.Version` (node/internal/kubo/install.go);
`go run ./cmd/fetch-kubo` (from node/) downloads it from the official
release and checks its published checksum.

Kubo is dual-licensed under MIT and Apache-2.0; the license files here are
those of its release archive.

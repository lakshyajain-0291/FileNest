# FileNest app — plan

Goal: anyone on the lab network can run FileNest from one executable, index
and search files from a browser or a terminal, and either take part as a
peer or use a nearby peer as a thin client. Nodes run the same executable on
Windows, Linux or macOS, with or without a screen.

Decisions (2026-10-05): one Go binary; a local web UI plus a CLI; every
install can be a full peer, and thin clients use a peer's web UI or HTTP API
with an access token.

## User journeys

**Create a network (once, by an operator).**

```
filenest bootstrap …                      # Python tool, as today → genesis.json
filenest network create --genesis genesis.json --embedder 192.0.2.10:50051 \
    --default-threshold 0.4 --name lab --out lab.fnet
```

`lab.fnet` is the *network bundle*: genesis, embedding service, a fresh IPFS
private-swarm key, and (once the first server runs) bootstrap and relay
addresses. It contains a secret (the swarm key): share it like an invitation.

**Run a server node (Linux or Windows, headless).**

```
filenest join lab.fnet
filenest start --headless --public 192.0.2.10 --relay-service --serve-lan
filenest network invite --out lab-invite.fnet   # bundle + this node as bootstrap/relay
filenest token create --name alice              # for thin clients
```

**Join from a laptop (full peer).** Download `filenest.exe` and
`lab-invite.fnet`, then

```
filenest join lab-invite.fnet
filenest start          # opens http://127.0.0.1:7080 in the browser
```

Drop files in the browser (or `filenest add notes/`), search with
`filenest search "…"` or the search box.

**Thin client (no node).** Open `http://<node>:7080` in a browser and enter a
token, or use the CLI against a remote node:

```
filenest --node http://192.0.2.10:7080 --token <token> search "space shuttle"
```

## Architecture

```
filenest (one binary)
 ├─ cmd/filenest           CLI: network create|invite, join, start, add, search,
 │                          get, status, token create|list|revoke
 ├─ internal/app           home directory, config, tokens, library file
 ├─ internal/bundle        network bundle format (.fnet)
 ├─ internal/kubo          managed IPFS (Kubo) process: shipped binary (or download), private swarm, run
 ├─ internal/service       the application service: add (extract → IPFS →
 │                          dedup → embed → index), search, preview, open, status
 │   ├─ storage            Kubo RPC client  (port: Store)
 │   ├─ embedding          embedder gRPC client (port: Embedder)
 │   └─ extract            text extraction by file type
 ├─ internal/httpapi       REST API (api/openapi/filenest-v1.yaml) + token auth
 │   └─ ui/                web UI (static, embedded with go:embed, no CDN)
 ├─ internal/daemon        composition shared with filenestd: p2p → overlay → APIs
 └─ (existing) overlay, hierarchy, network/p2p (+ mDNS discovery), api (gRPC)
```

`filenestd` (bare daemon used by the experiment harness) and `filenest start`
compose the node through the same `internal/daemon`; nothing is duplicated.
The Python SDK/CLI stay for research (bootstrap, calibration, harness).

Ports (defaults): p2p 4001, web UI/HTTP API 7080 (loopback; `--serve-lan`
binds all interfaces and then requires a token from non-loopback clients),
gRPC 7070 (loopback, for the Python SDK), managed Kubo API 5001 and swarm
4401 (loopback API; swarm on the p2p interface).

Discovery: bootstrap/relay addresses from the bundle, plus mDNS on the local
network. Laptops use the bundle's relays (they may be firewalled); servers
started with `--public` listen on that address and may serve as relays.

Anchoring (`node/internal/anchor`, protocol `/filenest/anchor/1`): IPFS
does not use the libp2p relays, so a firewalled laptop's content could
not be fetched by another firewalled laptop. After indexing a *new* file
(not a duplicate) a laptop asks each of its relays to keep a copy; a relay
node (`--public` with `--relay-service`) acknowledges at once and pins the
CID in its own Kubo in the background, fetching it over the connection the
laptop's Kubo keeps to it. Best effort: the file is indexed either way.

## Contracts (written first)

| Contract | File |
|---|---|
| HTTP API | `api/openapi/filenest-v1.yaml` |
| Application service | `node/internal/service/service.go` |
| Network bundle | `node/internal/bundle/bundle.go` |
| Managed IPFS | `node/internal/kubo/kubo.go` |
| mDNS discovery | `p2p.Config.MDNS` |

## Workstreams (parallel)

* **U1 service** (`internal/service/**`): Store (Kubo RPC), Embedder (gRPC),
  text extraction, local library record, the Service implementation over
  `overlay.Node`; unit tests with fakes.
* **U2 web** (`internal/httpapi/**`): the OpenAPI server over `service.Service`,
  bearer-token auth with loopback trust, the web UI (search, add files with
  drag-and-drop, library, network status, token entry for thin clients).
* **U3 app** (`internal/app`, `internal/bundle`, `internal/daemon`,
  `cmd/filenest`, `cmd/filenestd` refactor): bundle create/join/invite,
  home directory and config, tokens, `start` composing daemon + Kubo +
  service + HTTP API, CLI commands (local or remote over the HTTP API).
* **U4 platform** (`internal/kubo`, p2p mDNS, `scripts/release.sh`,
  `deploy/node/`, `docs/USER_GUIDE.md`): managed Kubo (download from GitHub
  releases with checksum verification on first run, private-swarm repo,
  start/stop), mDNS discovery, cross-platform release builds, systemd unit
  and Windows notes, the user guide.

## Done when

Two laptops and the server form one network from `lab-invite.fnet`: files
added on one laptop are found from the other laptop's browser and from a
thin client's browser with a token, opened from IPFS, and the network keeps
answering when one node stops. Every workstream's tests pass; release builds
exist for windows/amd64, linux/amd64, linux/arm64, darwin/arm64.

## U5 — Desktop app and event logs (2026-10-19)

Decisions:

* **The desktop app is a shell, not a second implementation.** `desktop/`
  (Electron) runs and supervises the same `filenest` executable and shows
  the node's own web UI in its window. Everything a person does goes
  through the node's HTTP API (the web UI) or its CLI (`filenest add` for
  folders), so the UI and the shell change without touching the node, and
  a server runs the very same node without them
  (`filenest start --headless`, systemd, Task Scheduler).
* **Background node.** Closing the window leaves the app in the tray and
  the node running. *Start at login* starts the node with no window. Quit
  stops the node only if the app started it; a node started from a
  terminal or a service manager is left alone.
* **Discovery contract.** The shell never reads the home directory: it asks
  `filenest info --json` for the home, the joined network, the web UI URL,
  whether a node is running (its HTTP API answers) and the log paths.
* **Nothing else to install.** The release archives and the desktop
  installer ship Kubo's `ipfs` next to `filenest` (`node/cmd/fetch-kubo`
  fetches and verifies it at build time); `filenest start` runs that one
  and downloads only when none is shipped. IPFS is configured on the
  node's first start, since its private swarm key comes with the network
  invitation; the desktop app joins when an invitation is opened.
* **Folders from every client.** `filenest add DIR` (also against a remote
  node with a token), the web UI (*Choose a folder*, or drop one) and the
  desktop app add a folder with every file below it, skipping hidden ones.
* **Event logs on every node.** `filenest start` always writes
  `logs/trace.jsonl` (docs/TRACING.md): the protocol records plus
  application events, stamped with operation IDs that the HTTP API returns
  in `X-FileNest-Op`. `fnlogs` (harness) merges the logs of any number of
  nodes, local homes or copies fetched from other machines, follows each
  operation across them and reports what worked and what failed.

```
desktop/ (Electron: tray, window, supervisor)
   │  filenest info | join | start | add        (CLI)
   ▼
filenest node ── HTTP API + web UI ◄── the window, browsers, thin clients, CLI
   └─ logs/filenest.log, logs/trace.jsonl ──► fnlogs (one report for many nodes)
```

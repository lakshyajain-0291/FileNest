# FileNest desktop app

A tray app that keeps this machine's FileNest node running in the
background and shows the node's own web UI in a window
(docs/APP_PLAN.md, U5). It is a shell, not a second implementation:

```
desktop/ (Electron)                       node/ (Go, the core)
  src/main.js        window, tray, menus     filenest start   the node: overlay, IPFS,
  src/supervisor.js  ──── filenest CLI ────►                  HTTP API + web UI
                     info --json | join | start | add
  the window ───────────── HTTP ──────────► web UI (node/internal/httpapi/ui)
```

* Everything a person does happens in the node, through its HTTP API (the
  web UI in the window) or its CLI (`filenest add` for folders). Improving
  the interface means editing the web UI's static files; the shell and the
  node's logic do not change.
* The shell learns where things are from `filenest info --json` (home,
  network, web UI URL, whether the node answers, log paths) and never reads
  the home directory itself.
* Servers do not need the app: `filenest start --headless` runs the same
  node (deploy/node/README.md).

Behaviour: opening an invitation (`.fnet`) with the app, by double-click
(the installer registers the type) or as an argument, joins its network;
without one, the first start asks for it. The app then starts the node
detached (`filenest start --no-browser`, its
terminal output in `logs/start-output.log`) unless one already runs.
Closing the window keeps the app in the tray and the node running;
`--background` (used by *Start FileNest when I log in*) starts with no
window; *Quit* stops the node only if this app started it. Stopping asks
the node to shut down (`filenest stop`); only if that fails is its process
terminated.

## Develop

```bash
npm install
npm test                                  # supervisor tests (node:test, no Electron)
go build -C ../node -o ../bin/ ./cmd/filenest
npm start                                 # uses ../bin/filenest(.exe)
```

`FILENEST_BIN` points the app at another `filenest` executable and
`FILENEST_HOME` at another home directory, e.g. a node of
`scripts/app_network.py`:

```bash
FILENEST_HOME=../var/appnet/L2 npm start
```

`npm run icons` re-renders `assets/` from the web UI's mark
(`node/internal/httpapi/ui/favicon.svg`).

## Package

```bash
npm run dist      # builds ../bin/filenest, then dist/FileNest-Setup-<version>.exe
```

`build:node` builds `../bin/filenest(.exe)` and fetches Kubo's
`ipfs(.exe)` next to it (`node/cmd/fetch-kubo`, checksum-verified);
electron-builder ships both in `resources/bin/`, where the packaged app looks
first and where `filenest` finds its IPFS, plus Kubo's licences. People
install nothing besides the app. Build on each target platform for its
installer (NSIS on Windows, AppImage on Linux, dmg on macOS); the builds
are unsigned.

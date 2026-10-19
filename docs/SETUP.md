# Setting up FileNest: one server and three laptops

The whole picture, in the order to do it. Detail lives in the guides this
links to: [deploy/embedder](../deploy/embedder/README.md) (embedding
service), [deploy/node](../deploy/node/README.md) (server node),
[desktop](../desktop/README.md) (desktop app) and
[USER_GUIDE.md](USER_GUIDE.md) (everyone).

```
                 GPU machine 192.0.2.10
                 ├─ embedding service      :50051  (every node embeds through it)
                 └─ FileNest server node   :4001 p2p, :4401 IPFS, :7080 web UI
                        ▲   invitation, relay, keeps copies of laptops' files
          ┌─────────────┼─────────────┐
      laptop 1      laptop 2      laptop 3        desktop app (or CLI) each:
                                                  a full node with its own IPFS
```

Every machine runs the same `filenest` node; IPFS ships with it, so nobody
installs anything else. The server differs only in how it is started
(`--public <IP> --relay-service --serve-lan`).

## 0. Get or build the release

Released versions are on
[GitHub releases](https://github.com/lakshyajain-0291/FileNest/releases):
download the installer or archive for each machine and skip to step 1. To
build one yourself, on a development machine:

Needs Go 1.26+, Node.js 20+, Git Bash or a Unix shell, and access to GitHub
(Kubo's releases):

```bash
VERSION=v0.1.0 scripts/release.sh            # dist/filenest_<v>_<os>_<arch>.zip|tar.gz + SHA256SUMS
cd desktop && npm ci && npm run dist          # desktop/dist/FileNest-Setup-0.1.0.exe (on Windows)
```

To publish instead, push a tag (`git tag -a v0.2.0 -m v0.2.0 && git push
origin v0.2.0`): `.github/workflows/release.yml` builds the same files on
GitHub and attaches them to a GitHub release (tags `v0.*` are marked as
pre-releases).

Each archive holds `filenest`, `ipfs` (Kubo, checksum-verified), the user
guide and the licences; the desktop installer holds the app, `filenest` and
`ipfs`. Build the desktop installer on each laptop platform you need
(Windows: NSIS installer; Linux: AppImage; macOS: dmg).

## 1. The embedding service (once)

Already running on 192.0.2.10 (`Qwen/Qwen3-Embedding-0.6B`, port 50051,
systemd user unit `filenest-embedder`). Elsewhere:
`deploy/embedder/deploy.sh user@<gpu-host>`. Every node, laptops
included, must reach this port: adding and searching embed text there.

## 2. Create the network (once, on any machine with `filenest`)

The genesis file fixes the model and the top of the index. Reuse
`data/genesis.json` (built from the 20-newsgroups sample) or bootstrap one
from a representative corpus with the Python tool (`filenest bootstrap`,
see python/README.md). Then:

```bash
filenest network create --genesis genesis.json --embedder 192.0.2.10:50051 \
    --name lab --default-threshold 0.3 --out lab.fnet
```

0.3 is the threshold calibrated for this model
([EXPERIMENTS.md](EXPERIMENTS.md#default-search-threshold)); 0.4 misses
most relevant files. `lab.fnet` holds the network's secret key: give it
only to machines that should join.

## 3. The server (192.0.2.10, Linux)

From `filenest_<v>_linux_amd64.tar.gz` ([deploy/node](../deploy/node/README.md)
has every step, and the Windows variant):

```bash
tar -xzf filenest_<v>_linux_amd64.tar.gz
sudo mkdir -p /opt/filenest && sudo cp -r filenest_<v>_linux_amd64/. /opt/filenest/
sudo ln -sf /opt/filenest/filenest /usr/local/bin/filenest
sudo useradd --system --create-home --home-dir /var/lib/filenest --shell /usr/sbin/nologin filenest
sudo install -m 0600 -o filenest -g filenest lab.fnet /var/lib/filenest/lab.fnet
sudo -u filenest filenest --home /var/lib/filenest join /var/lib/filenest/lab.fnet
sudo cp /opt/filenest/filenest.service /etc/systemd/system/
sudo systemctl edit filenest        # [Service] Environment=FILENEST_PUBLIC_IP=192.0.2.10
sudo systemctl daemon-reload && sudo systemctl enable --now filenest
sudo ufw allow from 192.0.2.0/24 to any port 4001,4401,7080 proto tcp
```

Then write the invitation the laptops join with, and tokens for anyone who
will use the server from a browser without installing FileNest:

```bash
sudo -u filenest filenest --home /var/lib/filenest network invite --out lab-invite.fnet
sudo -u filenest filenest --home /var/lib/filenest token create --name alice
```

Check it with `sudo -u filenest filenest --home /var/lib/filenest status`
(embedder and IPFS `ok`). The node keeps its share of the index in its home
and survives restarts and upgrades (`systemctl restart filenest`).

**The lab node already running on 192.0.2.10** (started by hand from
`/home/user/filenest/app`, network `lab`) is an older build that keeps its
index in memory only. Replacing it with the service above loses that index
(4 entries on 2026-10-19): stop it, set the service up with the same
`lab.fnet` (or a new network as in step 2), and have the laptops add their
files again; their libraries still list them. The `lab` bundle's default
threshold stays 0.4: pass `--threshold 0.3`, or set it under **Advanced**,
until the network is recreated.

## 4. The three laptops

Give each laptop `FileNest-Setup-<v>.exe` and `lab-invite.fnet`. On each:

1. Run the installer. It is not signed: on "Windows protected your PC",
   choose *More info*, *Run anyway*.
2. Double-click `lab-invite.fnet` (or start FileNest and choose it). The
   app joins the network, starts the node in the background and opens the
   window. If Windows asks about the firewall, allow FileNest and IPFS on
   **private networks**.
3. Add files: **Add files** in the window (files, a whole folder with
   **Choose a folder**, or drop either on the window), or **Add a folder…**
   in the tray menu. Folders are added with everything inside them.
4. Optionally tick **Start FileNest when I log in** in the tray menu.

Closing the window keeps the node running in the tray; **Quit FileNest**
stops it. Without the app (Linux or macOS laptops, or a terminal), unpack
the archive for the platform and run:

```bash
filenest join lab-invite.fnet
filenest start                 # web UI at http://127.0.0.1:7080
filenest add ~/Documents/notes # a folder, recursively
```

Someone with no FileNest at all opens `http://192.0.2.10:7080` and enters a
token from step 3; folders can be chosen or dropped there too, and
`filenest --node http://192.0.2.10:7080 --token <token> add <folder>`
does the same from a terminal.

## 5. Check that it works

* Each laptop's **Network** page (or `filenest status`) shows the server
  and the other laptops as peers, and the embedding service and IPFS as
  working.
* Add a folder on laptop 1, search for its content from laptop 2, open a
  result: it is fetched through IPFS (from laptop 1, or from the server's
  copy while laptop 1 is off).
* Every node keeps an event log (`filenest info` prints where; on the
  server `/var/lib/filenest/logs`, on Windows `%APPDATA%\FileNest\logs`).
  Copy the `logs` folders of all four to one machine and run
  `fnlogs server=… laptop1=… laptop2=… laptop3=… --out report.md`
  (harness, docs/TRACING.md) for one report of what worked and what did not.

| Port (TCP) | On | Open to |
|---|---|---|
| 50051 | GPU machine: embedding service | every node |
| 4001 | every node: FileNest peer-to-peer | the other nodes (laptops: optional, the server relays) |
| 4401 | every node: IPFS | the other nodes |
| 7080 | server: web UI and HTTP API | thin-client users (token required) |
| 7070, 5001 | every node | nobody: loopback only |

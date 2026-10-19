# FileNest user guide

## What FileNest is

FileNest lets a group of computers share and search each other's files by
meaning rather than by name. Add a document on your laptop and anyone in
your network can find it by describing what it is about ("rocket engine
test report"), even if they never saw its name, then open or download it.

There is no central file server. Every computer that runs FileNest is a
*node*: it keeps part of the network's search index and stores files in
the network's private IPFS (a content-addressed file store). A small
embedding service, run by the network's operator, turns text into the
numbers that make searching by meaning possible. You can also use
FileNest without running a node, as a *thin client* of a node someone else
runs.

## Install

Download the archive for your computer from your network's operator or
the release page, and unpack it:

| Computer | Archive |
|---|---|
| Windows | `filenest_<version>_windows_amd64.zip` |
| Linux (PC) | `filenest_<version>_linux_amd64.tar.gz` |
| Linux (ARM, e.g. Raspberry Pi 4/5) | `filenest_<version>_linux_arm64.tar.gz` |
| Mac with Apple silicon (M1 or later) | `filenest_<version>_darwin_arm64.tar.gz` |
| Mac with Intel processor | `filenest_<version>_darwin_amd64.tar.gz` |

Each archive holds the `filenest` program (`filenest.exe` on Windows), the
IPFS program FileNest runs (`ipfs`, `ipfs.exe`), this guide and the
licences. Nothing else needs installing; keep `filenest` and `ipfs` in the
same folder. On Windows and with a screen, the desktop app's installer
(`FileNest-Setup-<version>.exe`, see *Use the desktop app*) holds both too.
`SHA256SUMS` next to the archives lets you check your download
(`sha256sum -c SHA256SUMS --ignore-missing`).

Run the commands below in a terminal (PowerShell on Windows) in the folder
where you unpacked FileNest; on Windows type `.\filenest.exe` where this
guide says `filenest`. On a Mac, if the system refuses to open a program
downloaded from the internet, run `xattr -d com.apple.quarantine filenest`
once.

## Join a network

You need an invitation: a file ending in `.fnet`, such as
`lab-invite.fnet`, from the person who runs your network. Then:

```
filenest join lab-invite.fnet
```

This sets FileNest up in your home directory (`%APPDATA%\FileNest` on
Windows, `~/.filenest` on Linux and macOS). If you receive a newer
invitation for the same network, join it again: your files and settings
stay.

## Start FileNest and use the web page

```
filenest start
```

FileNest starts IPFS and the node, then opens **http://127.0.0.1:7080** in
your browser. It runs until you press Ctrl+C in the terminal, or until you
run `filenest stop` in another one. Stop it when you are done; your files
stay in the network only while some node that holds them is running.

`filenest stop` stops the node running on this computer, however it was
started (a terminal, the desktop app, Task Scheduler), and waits until it
has stopped. It works only on the node's own computer: an access token
lets someone use your node, not stop it.

The web page has four parts:

* **Search**: describe what you are looking for. Results come best first,
  with their similarity and a preview. **Open** shows the file in the
  browser; **Download** saves it. **Advanced** sets the similarity
  threshold: lower finds more, looser matches.
* **Add files**: drop files or folders anywhere on the page, or click
  **Choose files** or **Choose a folder**; a folder is added with every
  file inside it, subfolders included (hidden files and folders are
  skipped). Each file is read, stored in the network's IPFS and
  indexed; files already in the network are recognised and not added
  twice. Text-based files (documents, notes, source code) work best.
* **Library**: the files added through this node.
* **Network**: this node's peers and addresses, the network's settings,
  and whether IPFS and the embedding service are working.

The status indicator in the top bar also leads to the Network page.

## Use the desktop app

On a laptop or desktop you can use the **FileNest** app instead of a
terminal: install it with `FileNest-Setup-<version>.exe` (it includes
`filenest`). Open your invitation (`.fnet`) by double-clicking it, or
start FileNest and choose it when asked: the app joins the network, starts
your node in the background (IPFS included, nothing to set up) and shows
the same web page in its own window. Opening a newer invitation of the
same network later updates it.

* Closing the window leaves FileNest running in the system tray (the
  FileNest icon next to the clock), so your files stay searchable. Click
  the icon to bring the window back.
* The tray menu adds files or whole folders (**Add a folder…**), starts or
  stops the node, opens the logs folder and turns **Start FileNest when I
  log in** on or off; with it on, the node starts at login without a
  window.
* **Quit FileNest** stops the node too, if the app started it. A node you
  started with `filenest start` in a terminal keeps running.

The app and the command line work on the same node: anything below also
works while the app runs.

## Use the command line

The same things from the terminal, with the node started:

```
filenest add report.pdf notes/            # files, and folders with everything in them
filenest search "space shuttle"           # best matches first
filenest search "space shuttle" --limit 5 --threshold 0.3
filenest get <CID> --out shuttle.pdf      # CID as printed by add and search
filenest status                           # peers, index, IPFS and embedding service
filenest info                             # home folder, network, is the node running, logs
filenest stop                             # stop this computer's node
filenest help                             # every command; filenest help <command> for one
```

## Use FileNest as a thin client

You do not need to run a node: you can use one that runs on another
computer, if its owner started it with `--serve-lan` and gave you an
access token.

* **In a browser:** open `http://<node address>:7080`, for example
  `http://192.0.2.10:7080`, and enter your token when asked. The browser
  remembers it.
* **From the command line:** give the node and the token:

  ```
  filenest --node http://192.0.2.10:7080 --token <token> search "space shuttle"
  ```

  or set them once with the environment variables `FILENEST_NODE` and
  `FILENEST_TOKEN`. `add`, `search`, `get` and `status` work this way.

Treat a token like a password. If yours stops working, ask for a new one.

## Troubleshooting

**"Embedding service: Not reachable".** Searching and adding files need
the network's embedding service (its address is in the invitation). Check
that your computer is on the network that can reach it (for example the
lab's network or VPN); if it is, tell the network's operator.

**"The embedding service serves … but the network uses …".** The service
is running a different model from the one the network was built with.
Only the operator can fix this; searches would be meaningless until then.

**"IPFS: Not reachable".** FileNest's IPFS stopped; FileNest starts it
again within seconds (since v0.1.1), so wait a moment and refresh. With
v0.1.0 started from the desktop app, IPFS ran in a black console window, and
closing that window stopped it until the next start: use **Stop the node**
and **Start the node** in the tray menu, and update. If it keeps stopping,
`logs/ipfs.log` says why; an antivirus may be blocking `ipfs.exe` (it sits
next to `filenest.exe`, in the app's `resources\bin` folder).

**"port 5001 is in use".** Another program, often another IPFS such as IPFS
Desktop, or a FileNest that is already running, uses one of FileNest's
ports. Stop it, or pick other ports; FileNest remembers them for the next
start:

| Port | Used for | Change with |
|---|---|---|
| 4001 | connections to other nodes | `--p2p-port` |
| 4401 | IPFS connections to other nodes | `--ipfs-port` |
| 5001 | IPFS, this computer only | `--ipfs-api-port` |
| 7080 | the web page and HTTP API | `--ui-port` |
| 7070 | the Python SDK, this computer only | `--grpc-port` |

**Windows asks whether to allow FileNest or IPFS through the firewall.**
Allow `filenest.exe` and `ipfs.exe` on **private networks**. Other nodes
then connect to yours directly. If you click Cancel, FileNest still works
through the network's relay, with the limits described next.

**Your laptop is only reachable through a relay.** Firewalls (your
computer's, or the network's) often stop other computers from connecting
to a laptop. FileNest then connects through the network's server, so
searching works and others find what you added. Opening and downloading
use IPFS, which does not go through the relay, so whenever your laptop
adds a new file it asks the network's server to keep a copy; others then
fetch the file from the server, also while your laptop is off. A file
added just now may need a few seconds before it opens elsewhere. If the
server was unreachable when you added it, the node's log says "no relay
node agreed to keep a copy", and the file may fail to open on other
laptops ("No node holding this file answered") until you add it again.
Allowing FileNest through your firewall on private networks lets others
fetch directly from your laptop.

**"Part of the network did not answer; results may be missing."** Some
nodes that hold part of the search index did not reply in time, usually
because they were just switched off or are slow. The results shown are
real, but some matches may be absent. Search again in a moment; the
network recovers as other nodes take over.

**Anything else.** `filenest status` and the Network page show what is
wrong. The logs are in the `logs` folder of the home directory
(`filenest info` prints where): `filenest.log` for FileNest, `ipfs.log`
for IPFS, and `trace.jsonl`, a record of everything the node did, one
line per step. When a command fails because of the node, it names an
*operation* (`operation 3fa2…`): that ID finds the request's steps in
`trace.jsonl`. Operators can turn the logs of several nodes into one
report with `fnlogs` (docs/TRACING.md).

## Privacy

* The invitation file contains your network's secret key. Anyone holding
  it can join the network and read every file in it. Share it only with
  people who should, the way you would share a password.
* Files you add are shared with every member of your network, and only
  with them: FileNest's IPFS is private to the network and never connects
  to the public IPFS network. The text of what you add and search is sent
  to the network's embedding service.
* The web page on port 7080 is visible only to your own computer, unless
  you start FileNest with `--serve-lan`; other computers then need an
  access token (`filenest token create --name <who>`).

# Running a FileNest server node

A *server node* is a FileNest peer on a machine that stays on and that the
other machines can reach directly: the lab server, or a desktop with a fixed
address. It does three things for everyone else:

* it is the address in the invitation that new nodes join through
  (bootstrap peer, for both FileNest and its private IPFS);
* it relays connections for laptops that firewalls make unreachable
  (`--relay-service`);
* it serves the web UI and HTTP API to thin clients on other machines,
  which need an access token (`--serve-lan`).

Each server runs the same `filenest` executable as everyone else; this
directory holds the systemd unit for Linux and the steps for Windows. The
end-user side is in [docs/USER_GUIDE.md](../../docs/USER_GUIDE.md).

| File | Purpose |
|---|---|
| `filenest.service` | systemd unit: `filenest start --headless --public <IP> --relay-service --serve-lan` as the user `filenest` |
| `README.md` | this guide |

## What you need

* The release archive for the server's platform
  (`filenest_<version>_linux_amd64.tar.gz`, `…_linux_arm64.tar.gz` or
  `…_windows_amd64.zip`); check it against `SHA256SUMS`.
* The network bundle `lab.fnet` from the network's operator
  (`filenest network create`, see the user guide). It contains the
  network's secret key: keep it readable by administrators only.
* The server's IP address on the network the other machines use, e.g.
  `192.0.2.10`. Below it is written `<IP>`.
* The embedding service named in the bundle must be reachable from the
  server (by default TCP 50051 on the GPU server).
* Nothing else: the archive holds IPFS too (Kubo's `ipfs` next to
  `filenest`), which FileNest configures and runs as the network's private
  IPFS. Keep the two files together.

Ports, all TCP:

| Port | Used for | Open to |
|---|---|---|
| 4001 | FileNest peer-to-peer (and relaying for laptops) | the network's machines |
| 4401 | IPFS swarm (the network's private IPFS) | the network's machines |
| 7080 | web UI and HTTP API for thin clients (token required) | the machines of thin-client users |
| 7070, 5001 | gRPC API for the Python SDK, IPFS API | nobody: loopback only, do not open |

## Linux (systemd)

### 1. Install the executable and the user

```sh
tar -xzf filenest_<version>_linux_amd64.tar.gz
sudo mkdir -p /opt/filenest
sudo cp -r filenest_<version>_linux_amd64/. /opt/filenest/
sudo ln -sf /opt/filenest/filenest /usr/local/bin/filenest
sudo useradd --system --create-home --home-dir /var/lib/filenest \
    --shell /usr/sbin/nologin filenest
```

`filenest` finds the `ipfs` next to it through the link. To upgrade, stop
the service, copy the new archive's files over `/opt/filenest` and start
it again.

### 2. Join the network

Run every `filenest` command for the service as the `filenest` user with
`--home /var/lib/filenest`, the home directory the unit uses:

```sh
sudo install -m 0600 -o filenest -g filenest lab.fnet /var/lib/filenest/lab.fnet
sudo -u filenest filenest --home /var/lib/filenest join /var/lib/filenest/lab.fnet
```

### 3. Install and start the service

```sh
sudo cp /opt/filenest/filenest.service /etc/systemd/system/filenest.service
sudo systemctl edit filenest
```

In the editor, set the server's address (this overrides the unit's
`CHANGE-ME` placeholder) and save:

```ini
[Service]
Environment=FILENEST_PUBLIC_IP=<IP>
```

If `filenest` is not at `/usr/local/bin/filenest`, also override
`ExecStart=` there (an empty `ExecStart=` line first, then the new
one). Then:

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now filenest
```

### 4. Open the ports

With ufw (replace `192.0.2.0/24` by your network):

```sh
sudo ufw allow from 192.0.2.0/24 to any port 4001 proto tcp
sudo ufw allow from 192.0.2.0/24 to any port 4401 proto tcp
sudo ufw allow from 192.0.2.0/24 to any port 7080 proto tcp
```

With firewalld:

```sh
sudo firewall-cmd --permanent --new-zone=filenest
sudo firewall-cmd --permanent --zone=filenest --add-source=192.0.2.0/24
sudo firewall-cmd --permanent --zone=filenest --add-port=4001/tcp --add-port=4401/tcp --add-port=7080/tcp
sudo firewall-cmd --reload
```

### 5. Check it

```sh
systemctl status filenest
journalctl -u filenest -f                      # the node's log (also in /var/lib/filenest/logs/)
sudo -u filenest filenest --home /var/lib/filenest status
```

`status` shows the network, the connected peers and whether IPFS and the
embedding service are healthy. IPFS's own log is
`/var/lib/filenest/logs/ipfs.log`.

Stop, restart, or follow an upgrade (copy the new archive's files over
/opt/filenest, then restart):

```sh
sudo systemctl stop filenest
sudo systemctl restart filenest
```

## Windows

Download and unpack `filenest_<version>_windows_amd64.zip`, e.g. to
`C:\FileNest`. Use a fixed home directory for the server node, here
`C:\FileNest\home`, so that the node finds its data whichever account runs
it. In PowerShell:

```powershell
cd C:\FileNest
.\filenest.exe --home C:\FileNest\home join .\lab.fnet
```

### Open the ports

In an administrator PowerShell (replace `192.0.2.0/24` by your network):

```powershell
New-NetFirewallRule -DisplayName "FileNest p2p" -Direction Inbound -Protocol TCP -LocalPort 4001 -RemoteAddress 192.0.2.0/24 -Action Allow
New-NetFirewallRule -DisplayName "FileNest IPFS" -Direction Inbound -Protocol TCP -LocalPort 4401 -RemoteAddress 192.0.2.0/24 -Action Allow
New-NetFirewallRule -DisplayName "FileNest web UI" -Direction Inbound -Protocol TCP -LocalPort 7080 -RemoteAddress 192.0.2.0/24 -Action Allow
```

(`-RemoteAddress LocalSubnet` instead limits each rule to the machine's own
subnet.) Started from a terminal, the first start may also show a "Windows
Defender Firewall has blocked some features" prompt for `filenest.exe` and
for `ipfs.exe`: allow them on private networks only. Do not click Cancel:
that adds rules blocking the program, which override the rules above. To
remove such block rules later:

```powershell
Get-NetFirewallRule -Direction Inbound -Action Block |
    Where-Object { ($_ | Get-NetFirewallApplicationFilter).Program -like "C:\FileNest\*" } |
    Remove-NetFirewallRule
```

A node run by Task Scheduler (below) shows no prompt.

### Run it from a terminal

```powershell
C:\FileNest\filenest.exe --home C:\FileNest\home start --headless --public <IP> --relay-service --serve-lan
```

It runs until you press Ctrl+C, which stops IPFS too.

### Run it at startup (Task Scheduler)

In an administrator PowerShell:

```powershell
$action = New-ScheduledTaskAction -Execute "C:\FileNest\filenest.exe" `
    -Argument "--home C:\FileNest\home start --headless --public <IP> --relay-service --serve-lan" `
    -WorkingDirectory "C:\FileNest"
$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0 -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
Register-ScheduledTask -TaskName "FileNest" -Action $action -Trigger $trigger -Settings $settings `
    -User "SYSTEM" -RunLevel Highest
Start-ScheduledTask -TaskName "FileNest"
```

Logs are in `C:\FileNest\home\logs\` (`filenest.log`, `ipfs.log`). Check the
node with:

```powershell
C:\FileNest\filenest.exe --home C:\FileNest\home status
```

Stop it with `C:\FileNest\filenest.exe --home C:\FileNest\home stop`, which
shuts it down as Ctrl+C does; `Stop-ScheduledTask -TaskName FileNest` ends the
process outright instead. Remove it with `Unregister-ScheduledTask -TaskName FileNest`.

## Inviting users

Once the node has started, write the invitation that users join with and
create access tokens for thin clients (on Linux, prefix both with
`sudo -u filenest` and use `--home /var/lib/filenest`; on Windows use
`--home C:\FileNest\home`):

```sh
filenest network invite --out lab-invite.fnet   # the bundle plus this node as bootstrap and relay
filenest token create --name alice              # prints alice's token once
filenest token list
filenest token revoke alice
```

Give `lab-invite.fnet` and the release archives to the network's users, the
way you would share a password: it contains the network's key. Thin-client
users only need `http://<IP>:7080` and their token. Write a new invitation
whenever the server's address changes.

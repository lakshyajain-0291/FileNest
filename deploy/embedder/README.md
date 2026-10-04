# Embedding service deployment

`filenest-embedder` serves the embedding function E (`filenest.api.embedder.v1`)
over gRPC on TCP port 50051. It runs on the GPU server (default
`user@192.0.2.10`) as a systemd **user** service, so it needs no root access
once lingering is enabled. Default model: `Qwen/Qwen3-Embedding-0.6B`
(1024 dimensions).

| On the server | Contents |
|---|---|
| `~/filenest/src/` | copy of `python/` and `deploy/embedder/`, replaced on every deploy |
| `~/filenest/venv/` | virtual environment with `filenest[embedder]` (torch, sentence-transformers) |
| `~/filenest/embedder.env` | service settings (model, flags); created once, never overwritten |
| `~/.config/systemd/user/filenest-embedder.service` | the unit |
| `~/.cache/huggingface/` | downloaded model weights |

| File here | Runs on | Purpose |
|---|---|---|
| `deploy.sh` | your machine | copy, install, restart, print status |
| `install.sh` | the server | venv, package, env file, unit |
| `filenest-embedder.service` | the server | systemd user unit |
| `embedder.env` | the server | template for `~/filenest/embedder.env` |

## Server prerequisites

Check these once on the server:

* Linux with systemd, Python 3.10 or newer with the `venv` module
  (`python3 -m venv --help`; on Debian/Ubuntu `sudo apt install python3-venv`).
  If `python3` is older, create the venv once with another interpreter (see
  [Deploy](#3-deploy)).
* For the GPU: an NVIDIA driver (`nvidia-smi` works). The torch wheels on PyPI
  bundle the CUDA runtime but need a driver that supports their CUDA version;
  see [CUDA builds of torch](#cuda-builds-of-torch).
* Outbound HTTPS to PyPI and to huggingface.co. The first start downloads the
  model (about 1.2 GB); the venv with torch takes several GB of disk.

## 1. SSH key setup (once, by you)

Deployment uses SSH keys only; no password is stored anywhere. Run these
yourself; the copy step asks for the server password once.

Linux, macOS, WSL or Git Bash:

```bash
ssh-keygen -t ed25519            # skip if ~/.ssh/id_ed25519 already exists
ssh-copy-id user@192.0.2.10
ssh user@192.0.2.10 true          # must succeed without a password prompt
```

Windows PowerShell:

```powershell
ssh-keygen -t ed25519            # skip if $env:USERPROFILE\.ssh\id_ed25519 exists
Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub" |
  ssh user@192.0.2.10 "umask 077; mkdir -p ~/.ssh; cat >> ~/.ssh/authorized_keys"
ssh user@192.0.2.10 true
```

Git Bash and PowerShell share `%USERPROFILE%\.ssh`; WSL has its own `~/.ssh`.
If the key has a passphrase, load it into `ssh-agent` (`ssh-add`) before
deploying: `deploy.sh` runs ssh in batch mode and never prompts.

## 2. Enable lingering (once)

Without lingering, user services stop when your last SSH session ends and do
not start at boot:

```bash
ssh user@192.0.2.10 loginctl enable-linger
ssh user@192.0.2.10 loginctl show-user user --property=Linger   # Linger=yes
```

If polkit refuses, an administrator runs `sudo loginctl enable-linger user`.
`install.sh` prints a warning while lingering is off.

## 3. Deploy

From the repository root, in a bash shell (Git Bash on Windows, or Linux,
macOS, WSL):

```bash
bash deploy/embedder/deploy.sh                    # user@192.0.2.10
bash deploy/embedder/deploy.sh other@host         # or FILENEST_EMBEDDER_HOST=other@host
```

From PowerShell: `& "$env:ProgramFiles\Git\bin\bash.exe" deploy/embedder/deploy.sh`.

The script packs `python/` and `deploy/embedder/` from your checkout, copies
them with `scp`, runs `install.sh` on the server, restarts the service and
prints its status. Redeploying is the same command: the package is
reinstalled, `embedder.env` is kept. The service reports `active` while it
loads the model (minutes on the first start, while downloading); it is ready
when the log shows `serving Qwen/Qwen3-Embedding-0.6B (dimension 1024, ...)`.

If `install.sh` stops because `python3` is older than 3.10, the files are
already on the server: create the venv once with a newer interpreter, which
later deploys keep using, then deploy again:

```bash
ssh user@192.0.2.10 PYTHON=python3.11 bash filenest/src/deploy/embedder/install.sh
bash deploy/embedder/deploy.sh
```

### CUDA builds of torch

Check that torch sees the GPU:

```bash
ssh user@192.0.2.10 '~/filenest/venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"'
```

If it prints `False` on a GPU machine, the driver is too old for the CUDA
version of the PyPI wheel. Pick the PyTorch wheel index for a CUDA version the
driver supports (`nvidia-smi` shows the highest) and reinstall with it.
`TORCH_INDEX_URL` only applies while the venv has no torch, so remove the venv
first:

```bash
ssh user@192.0.2.10 rm -rf filenest/venv
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash deploy/embedder/deploy.sh
```

## Operating the service

```bash
ssh user@192.0.2.10 systemctl --user status filenest-embedder
ssh user@192.0.2.10 journalctl --user -u filenest-embedder -f        # follow the log
ssh user@192.0.2.10 systemctl --user restart filenest-embedder       # or stop / start
```

If `journalctl --user` finds no entries, the server keeps user logs only in
the system journal; read them with
`sudo journalctl _SYSTEMD_USER_UNIT=filenest-embedder.service` or ask for
membership of the `systemd-journal` group.

Check the service from a client machine with the repository's venv:

```bash
.venv/Scripts/python -c "import grpc; from filenest.api.embedder.v1 import embedder_pb2 as pb, embedder_pb2_grpc as rpc; print(rpc.EmbedderServiceStub(grpc.insecure_channel('192.0.2.10:50051')).GetModelInfo(pb.GetModelInfoRequest(), timeout=10))"
```

(`.venv/bin/python` on Linux and macOS.) It prints the model, its dimension,
the modalities and the token limit.

## Switching the model

Edit `~/filenest/embedder.env` on the server and restart the service:

```bash
FILENEST_EMBEDDER_MODEL=BAAI/bge-small-en-v1.5      # smaller, for weak hardware
FILENEST_EMBEDDER_ARGS="--device cuda:1 --batch-size 8"
```

A FileNest network is bound to one model and dimension by its genesis file,
and the CLI refuses to index or search against a different one, so a new
model means bootstrapping a new network. Flags in `FILENEST_EMBEDDER_ARGS`:
`--address` (`0.0.0.0:50051`), `--device` (`cuda`, `cuda:1`, `cpu`; default
CUDA when available), `--max-seq-length` (8192; capped at the model's own
limit), `--batch-size` (16; lower it if the GPU runs out of memory). A gated
model needs `HF_TOKEN=...` in this file on the server only (it is mode 600);
never put a token in the repository.

## Firewall and access

The service speaks plaintext gRPC without authentication: anyone who can
reach port 50051 can use the GPU. Keep the port inside the trusted network.

* If the server runs a host firewall, open 50051/tcp to the client subnet
  only, e.g. with ufw: `sudo ufw allow from 192.0.2.0/24 to any port 50051 proto tcp`
  (adjust the subnet).
* To listen on one interface only, set `--address 192.0.2.10:50051`.
* To keep the port closed entirely, listen on `127.0.0.1:50051` and tunnel:
  `ssh -N -L 50051:127.0.0.1:50051 user@192.0.2.10`, then point clients at
  `127.0.0.1:50051` (`--embedder` / `$FILENEST_EMBEDDER`).

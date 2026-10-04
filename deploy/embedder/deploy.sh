#!/usr/bin/env bash
# Deploys the FileNest embedding service from this checkout to the GPU server.
#
# Usage: deploy/embedder/deploy.sh [user@host]
#   The host is the argument, else $FILENEST_EMBEDDER_HOST, else user@192.0.2.10.
#   TORCH_INDEX_URL, when set, is passed on to install.sh.
#
# Runs on a development machine (Linux, macOS, WSL, or Git Bash on Windows)
# with SSH key access to the server; see README.md. It never prompts for or
# stores a password: ssh runs in batch mode and fails if the key is refused.
# Steps: pack python/ and deploy/embedder/, copy the archive with scp, unpack
# it into ~/filenest/src on the server, run install.sh there, restart the
# service and print its status.
set -euo pipefail

host="${1:-${FILENEST_EMBEDDER_HOST:-user@192.0.2.10}}"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=15)
archive=filenest-src.tar.gz

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

tar -C "$repo" -czf "$tmp/$archive" \
  --exclude=__pycache__ --exclude=.mypy_cache --exclude=.pytest_cache --exclude=.ruff_cache \
  python deploy/embedder

echo "copying $archive to $host"
scp "${ssh_opts[@]}" "$tmp/$archive" "$host:$archive"

echo "installing on $host"
torch_index_url="$(printf '%q' "${TORCH_INDEX_URL:-}")"
# The variables are meant to expand here, on the client, into the remote command.
# shellcheck disable=SC2029
ssh "${ssh_opts[@]}" "$host" "ARCHIVE=$archive TORCH_INDEX_URL=$torch_index_url bash -s" <<'EOF'
set -euo pipefail
rm -rf ~/filenest/src
mkdir -p ~/filenest/src
tar -xzf "$HOME/$ARCHIVE" -C ~/filenest/src
rm "$HOME/$ARCHIVE"
bash ~/filenest/src/deploy/embedder/install.sh </dev/null
systemctl --user restart filenest-embedder.service
systemctl --user --no-pager status filenest-embedder.service
EOF

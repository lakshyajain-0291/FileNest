#!/usr/bin/env bash
# Installs or updates the FileNest embedding service for the current user.
#
# Runs ON the server, from a copy of the repository's python/ and
# deploy/embedder/ directories (deploy.sh unpacks them into ~/filenest/src):
#   * creates the virtual environment ~/filenest/venv if it does not exist,
#   * installs the filenest package with the [embedder] extra into it,
#   * creates ~/filenest/embedder.env from the template if it does not exist,
#   * installs and enables the systemd user unit filenest-embedder.service.
# It does not (re)start the service; deploy.sh does, or run
#   systemctl --user restart filenest-embedder
#
# Environment:
#   PYTHON           interpreter the venv is created with, Python >= 3.10
#                    (default: python3); an existing venv keeps its own
#   TORCH_INDEX_URL  wheel index to install torch from when the venv has none
#                    yet, for a CUDA build other than PyPI's default, e.g.
#                    https://download.pytorch.org/whl/cu126
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$(cd "$here/../.." && pwd)"
base="$HOME/filenest"
venv="$base/venv"
env_file="$base/embedder.env"
unit=filenest-embedder.service
unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
python="${PYTHON:-python3}"

mkdir -p "$base"
if [[ ! -x "$venv/bin/python" ]]; then
  if ! command -v "$python" >/dev/null; then
    echo "install.sh: $python not found (set PYTHON to a Python >= 3.10)" >&2
    exit 1
  fi
  if ! "$python" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
    echo "install.sh: $python is older than Python 3.10 (set PYTHON)" >&2
    exit 1
  fi
  echo "creating $venv with $python"
  "$python" -m venv "$venv"
fi
pip=("$venv/bin/python" -m pip --disable-pip-version-check)
"${pip[@]}" install --upgrade pip
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
  # Installed first so that the [embedder] extra finds torch satisfied.
  "${pip[@]}" install torch --index-url "$TORCH_INDEX_URL"
fi
# A local directory is always reinstalled, even at an unchanged version.
"${pip[@]}" install "$src/python[embedder]"

if [[ ! -e "$env_file" ]]; then
  echo "creating $env_file"
  install -m 0600 "$here/embedder.env" "$env_file"
fi
mkdir -p "$unit_dir"
install -m 0644 "$here/$unit" "$unit_dir/$unit"
systemctl --user daemon-reload
systemctl --user enable "$unit"

user="$(id -un)"
if [[ "$(loginctl show-user "$user" --property=Linger --value 2>/dev/null || true)" != yes ]]; then
  echo "install.sh: lingering is off for $user, so the service stops at logout" >&2
  echo "  and does not start at boot. Enable it once: loginctl enable-linger $user" >&2
fi
echo "installed $unit; start it with: systemctl --user restart ${unit%.service}"

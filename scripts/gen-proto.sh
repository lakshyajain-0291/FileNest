#!/usr/bin/env bash
# Regenerates all code derived from proto/ (the API contracts).
#   Go:     node/gen/...                 (buf + protoc-gen-go[-grpc]; no embedder)
#   Python: python/src/filenest/api/...  (grpcio-tools)
# Requires: buf, protoc-gen-go, protoc-gen-go-grpc on PATH and a Python with
# grpcio-tools (PYTHON, default: .venv python if present, else python3).
# CI pins buf v1.73.0, protoc-gen-go v1.36.12, protoc-gen-go-grpc v1.6.2 and
# grpcio-tools 1.84.0; use the same versions to avoid spurious diffs.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then PYTHON=.venv/bin/python
  elif [[ -x .venv/Scripts/python.exe ]]; then PYTHON=.venv/Scripts/python.exe
  else PYTHON=python3; fi
fi

buf lint
rm -rf node/gen
buf generate

out=python/src
rm -rf "$out/filenest/api"
# Python needs the node, embedder and genesis contracts (the overlay wire
# protocol is Go-only); only the first two define services.
"$PYTHON" -m grpc_tools.protoc -I proto \
  --python_out="$out" --pyi_out="$out" --grpc_python_out="$out" \
  proto/filenest/api/node/v1/node.proto \
  proto/filenest/api/embedder/v1/embedder.proto
"$PYTHON" -m grpc_tools.protoc -I proto \
  --python_out="$out" --pyi_out="$out" \
  proto/filenest/api/genesis/v1/genesis.proto
find "$out/filenest/api" -type d -exec sh -c 'touch "$1/__init__.py"' _ {} \;
echo "generated: node/gen, $out/filenest/api"

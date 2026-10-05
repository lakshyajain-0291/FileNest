#!/usr/bin/env bash
# Builds the FileNest release archives into dist/:
#
#   dist/filenest_<version>_<os>_<arch>.zip     (windows)
#   dist/filenest_<version>_<os>_<arch>.tar.gz  (linux, darwin)
#   dist/SHA256SUMS
#
# for windows/amd64, linux/amd64, linux/arm64, darwin/amd64 and darwin/arm64.
# Each archive holds one directory with the executable, LICENSE and
# USER_GUIDE.md. Binaries are static (CGO_ENABLED=0), free of local paths
# (-trimpath) and stamped with the version.
#
# Environment:
#   VERSION  release name; default: git describe --tags --always --dirty
#   TARGET   Go package to build, relative to node/; default ./cmd/filenest.
#            TARGET=./cmd/filenestd builds the bare daemon instead, e.g. to
#            check the packaging; the executable is named after the package.
#
# Requires Go, tar, sha256sum (or shasum), and zip (or Python 3).
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(pwd)

TARGET=${TARGET:-./cmd/filenest}
VERSION=${VERSION:-$(git describe --tags --always --dirty)}
platforms=(windows/amd64 linux/amd64 linux/arm64 darwin/amd64 darwin/arm64)
name=$(basename "$TARGET")

die() { echo "release.sh: $*" >&2; exit 1; }

[[ -f LICENSE ]] || die "LICENSE is missing"
[[ -f docs/USER_GUIDE.md ]] || die "docs/USER_GUIDE.md is missing"
[[ -d "node/$TARGET" ]] || die "node/$TARGET does not exist (set TARGET to the package to build)"
(cd node && go list "$TARGET" >/dev/null) || die "$TARGET is not a buildable Go package"

if command -v sha256sum >/dev/null; then sha256() { sha256sum "$@"; }
elif command -v shasum >/dev/null; then sha256() { shasum -a 256 "$@"; }
else die "need sha256sum or shasum"; fi

# zipdir ARCHIVE DIR: zip DIR (relative to the current directory) into ARCHIVE.
zipdir() {
  if command -v zip >/dev/null; then
    zip -qr "$1" "$2"
  else
    local py
    py=$(command -v python3 || command -v python) || die "need zip or Python 3"
    "$py" -m zipfile -c "$1" "$2"
  fi
}

# targz PKG EXE ARCHIVE: tar and gzip dist/stage/PKG, with PKG/EXE executable.
# GNU tar is told the modes, since on Windows the file system has no
# executable bit for it to read; elsewhere (and with BSD tar on macOS) the
# files' own modes are right.
targz() {
  chmod 0755 "dist/stage/$1/$2"
  if tar --version 2>/dev/null | grep -q 'GNU tar'; then
    local gnu=(-C dist/stage --owner=0 --group=0 --numeric-owner)
    tar "${gnu[@]}" --no-recursion --mode=0755 -cf "$3.tar" "$1" "$1/$2"
    tar "${gnu[@]}" --mode=0644 -rf "$3.tar" "$1/LICENSE" "$1/USER_GUIDE.md"
    gzip -9n < "$3.tar" > "$3"
    rm "$3.tar"
  else
    tar -C dist/stage -czf "$3" "$1"
  fi
}

rm -rf dist
mkdir -p dist/stage
archives=()
for platform in "${platforms[@]}"; do
  goos=${platform%/*}
  goarch=${platform#*/}
  pkg="filenest_${VERSION}_${goos}_${goarch}"
  exe=$name
  [[ $goos == windows ]] && exe=$name.exe
  echo "building $pkg"

  mkdir -p "dist/stage/$pkg"
  (cd node && CGO_ENABLED=0 GOOS=$goos GOARCH=$goarch go build -trimpath \
    -ldflags "-s -w -X main.version=$VERSION" \
    -o "$root/dist/stage/$pkg/$exe" "$TARGET")
  cp LICENSE docs/USER_GUIDE.md "dist/stage/$pkg/"

  if [[ $goos == windows ]]; then
    archive=$pkg.zip
    (cd dist/stage && zipdir "../$archive" "$pkg")
  else
    archive=$pkg.tar.gz
    targz "$pkg" "$exe" "dist/$archive"
  fi
  archives+=("$archive")
done
rm -rf dist/stage

(cd dist && sha256 "${archives[@]}" > SHA256SUMS)
echo "release $VERSION:"
cat dist/SHA256SUMS

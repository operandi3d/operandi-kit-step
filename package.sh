#!/bin/sh
# Builds this kit's runtime for this machine (build-kit.sh) and packs the
# zip Operandi installs with `operandi.kit.install path:{<zip>}`:
#
#   ./package.sh [output folder]      (default: dist/)
#
# Writes <id>-<version>-<os>-<arch>.zip with the kit at its top. bin/
# holds only this machine's helper and runtime, so build one zip per
# platform. Needs no Operandi checkout; it packs the same way as
# Operandi's scripts/package-kit.sh.
set -eu
KIT=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$KIT/dist}
"$KIT/build-kit.sh"
field() {
    sed -n "s/^$1 *= *\"\(.*\)\"/\1/p" "$KIT/kit.toml" | head -n 1
}
ID=$(field id)
VERSION=$(field version)
[ -n "$ID" ] && [ -n "$VERSION" ] || { echo "kit.toml needs id and version" >&2; exit 1; }
os=$(uname -s); arch=$(uname -m)
case "$os" in Darwin) os=macos ;; Linux) os=linux ;; *) os=windows ;; esac
case "$arch" in arm64) arch=aarch64 ;; amd64) arch=x86_64 ;; esac
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
ZIP="$OUT/$ID-$VERSION-$os-$arch.zip"
rm -f "$ZIP"
# The kit's own files: no dot files, no build output, no tests' caches.
(cd "$KIT" && zip -q -r -X "$ZIP" . \
    -x '.*' -x '*/.*' -x 'bin/*' -x 'dist/*' -x 'package.sh' -x 'release-notes/*' -x '*/__pycache__/*')
# bin/ keeps its dot folders: a bundled runtime needs them (Python wheels
# keep their shared libraries in .dylibs/). Caches and Finder files stay out.
if [ -d "$KIT/bin" ]; then
    (cd "$KIT" && zip -q -r -X "$ZIP" bin \
        -x 'bin/.*' -x '*/.DS_Store' -x '*/__pycache__/*' -x '*/.git/*')
fi
echo "Packed $ZIP"

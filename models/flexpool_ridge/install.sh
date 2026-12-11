#!/usr/bin/env bash
# Puts the flexpool binary into a folder, after checking its SHA-256. Safe to re-run.
#   bash models/flexpool_ridge/install.sh <env>/bin
set -euo pipefail

VERSION=v0.10.0
# From the release's SHA256SUMS. Without a pin nothing is installed.
SHA256_x86_64=11457a8ea851b963c3af5fb25a19b45d62bffbd5b7814f4dd593a49ade90c9b4
SHA256_aarch64=8bc6db17208d7ca445af7180c3705e554e5685acab2a53120c68d1150498f62d

dest=${1:?the folder the binary goes to}
arch=$(uname -m)
case "$arch" in
  x86_64) sha=$SHA256_x86_64 ;;
  aarch64) sha=$SHA256_aarch64 ;;
  *) echo "no flexpool binary for $arch" >&2; exit 1 ;;
esac
[ -n "$sha" ] || { echo "no SHA-256 is pinned for flexpool $VERSION on $arch: refusing to install" >&2; exit 1; }

name="flexpool-$VERSION-$arch-unknown-linux-gnu"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL --proto '=https' -o "$tmp/a.tar.gz" \
  "https://github.com/hupe1980/flexpool/releases/download/$VERSION/$name.tar.gz"
echo "$sha  $tmp/a.tar.gz" | sha256sum -c --quiet - >&2 || { echo "the archive is not the pinned one: refusing to install" >&2; exit 1; }
tar -xzf "$tmp/a.tar.gz" -C "$tmp" "$name/flexpool"
install -d "$dest"
install -m 0755 "$tmp/$name/flexpool" "$dest/flexpool"
"$dest/flexpool" --version

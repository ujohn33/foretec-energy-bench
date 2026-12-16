#!/usr/bin/env bash
# Builds the flexpool binary into a folder from the v0.10.0 tag, pinned to its commit and built with
# its locked dependencies. Needs git and cargo (Rust 1.100 or later). Safe to re-run.
#   bash models/flexpool_ridge/install.sh <env>/bin
set -euo pipefail

REPO=https://github.com/hupe1980/flexpool
TAG=v0.10.0
# The commit the tag names. A tag that has moved installs nothing.
COMMIT=36a028a31e4500e90b3de97f8e1926c63b607b49

dest=${1:?the folder the binary goes to}
command -v cargo >/dev/null || { echo "cargo is needed to build flexpool: https://rustup.rs" >&2; exit 1; }
# An annotated tag's commit is its peeled ref (^{}); a lightweight tag names the commit itself.
tagged=$(git ls-remote "$REPO" "refs/tags/$TAG^{}" "refs/tags/$TAG" | sort -r -k2 | head -n1 | cut -f1)
[ "$tagged" = "$COMMIT" ] || { echo "$TAG names ${tagged:-nothing}, not $COMMIT: refusing to install" >&2; exit 1; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cargo install --git "$REPO" --rev "$COMMIT" --locked --root "$tmp" flexpool >&2
install -d "$dest"
install -m 0755 "$tmp/bin/flexpool" "$dest/flexpool"
"$dest/flexpool" --version

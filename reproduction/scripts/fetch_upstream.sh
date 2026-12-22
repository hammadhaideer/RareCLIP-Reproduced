#!/usr/bin/env bash
# RareCLIP's official repository carries no licence file, so its code and weights are NOT redistributed here.
# This script downloads the official code (the authors' released weights live in the same repo) at the exact commit used for the reproduction.
# usage: bash reproduction/scripts/fetch_upstream.sh [dest]
set -euo pipefail
DEST=${1:-code}
COMMIT=a8e6d46ee2612a0edbf48c3b88e9998497e2b422
git clone https://github.com/hjf02/RareCLIP.git "$DEST"
git -C "$DEST" checkout --quiet "$COMMIT"
echo "RareCLIP checked out at $(git -C "$DEST" rev-parse HEAD) in $DEST"
sha256sum "$DEST"/weights/*.pth | sed "s#$DEST/##"

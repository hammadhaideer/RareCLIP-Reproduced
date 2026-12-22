#!/usr/bin/env bash
# Create the layout the authors' loaders expect (dataset/mvtec, dataset/visa, next to code/) as symlinks; no image is copied.
# usage: bash reproduction/scripts/prepare_data.sh /path/to/MVTec-AD /path/to/VisA [dest=dataset]
set -euo pipefail
MV=$(cd "$1" && pwd); VISA=$(cd "$2" && pwd); DEST=${3:-dataset}
mkdir -p "$DEST/mvtec" "$DEST/visa"
for d in "$MV"/*; do b=$(basename "$d"); [ "$b" = meta.json ] || ln -sfn "$d" "$DEST/mvtec/$b"; done
for d in "$VISA"/*; do b=$(basename "$d"); [ "$b" = meta.json ] || ln -sfn "$d" "$DEST/visa/$b"; done
ls "$DEST/mvtec" | head -3; ls "$DEST/visa" | head -3
echo "note: the authors' loader writes meta.json next to the data on first use; the symlinks keep it out of your dataset folders"

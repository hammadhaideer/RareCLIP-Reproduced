#!/usr/bin/env bash
# RareCLIP (ICCV 2025) zero-shot protocol: authors' test.sh, seeds 0-4, MVTec AD with VisA-trained weights and VisA with MVTec-trained weights.
# usage: GPU=0 PY=python CODE=code DATA=dataset OUT=reproduction/results DATASETS="mvtec visa" SEEDS="0 1 2 3 4" bash reproduction/scripts/run_reproduction.sh
# (SMOKE=1: MVTec AD, seed 0 only, about 15 minutes on a shared A40)
set -u
GPU=${GPU:-0}; PY=${PY:-python}; CODE=${CODE:-code}; DATA=${DATA:-dataset}; OUT=${OUT:-reproduction/results}
DATASETS=${DATASETS:-"mvtec visa"}; SEEDS=${SEEDS:-"0 1 2 3 4"}
[ "${SMOKE:-0}" = 1 ] && { DATASETS=mvtec; SEEDS=0; }
HERE=$(cd "$(dirname "$0")/../.." && pwd); CODE=$(cd "$CODE" && pwd); DATA=$(cd "$DATA" && pwd); mkdir -p "$OUT/logs"; OUT=$(cd "$OUT" && pwd)
for ds in $DATASETS; do
  [ "$ds" = mvtec ] && w=visa_pretrained.pth || w=mvtec_pretrained.pth
  for s in $SEEDS; do
    log="$OUT/logs/$ds/seed$s/log.txt"
    if [ -f "$log" ] && grep -q "| mean" "$log"; then echo "skip $ds seed $s"; continue; fi
    rm -rf "$OUT/logs/$ds/seed$s"
    cmd="python reproduction/run_rareclip.py --code code -- --test $ds --gpu $GPU --seed $s --test_set_path $DATA/$ds --save_path $OUT/logs/$ds/seed$s --load_path weights/$w"
    echo -e "rareclip\t$ds\t$s\t$cmd" >> "$OUT/commands.tsv"
    ( cd "$HERE" && "$PY" reproduction/run_rareclip.py --code "$CODE" -- --test "$ds" --gpu "$GPU" --seed "$s" --test_set_path "$DATA/$ds" --save_path "$OUT/logs/$ds/seed$s" --load_path "weights/$w" ) > "$OUT/raw_${ds}_seed$s.out" 2>&1
  done
done
echo ALL_DONE

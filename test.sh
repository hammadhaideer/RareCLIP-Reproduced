#!/usr/bin/env bash
# Reproduce the RareCLIP zero-shot evaluation protocol (paper Tab. 1). Needs ./code (fetch_upstream.sh) and ./dataset (see README).
# SMOKE=1 runs only MVTec AD with seed 0 (about 15 minutes on a shared A40).
GPU=${GPU:-0} CODE=${CODE:-./code} DATA=${DATA:-./dataset} bash reproduction/scripts/run_reproduction.sh

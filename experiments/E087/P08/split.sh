#!/bin/bash
set -euo pipefail
root=$(realpath "$(dirname "$0")/..")
here="$root/snapshot/experiments/E087/P08"
[[ $root == /data1/* ]]
cd "$root/snapshot/code/e56"
env=$HOME/miniconda3/envs/decision-making
export PATH="$env/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$here:$here/../P07:$(realpath "$root/../../../parallel3")/libs:$env/lib/decision-making-cu128"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export DM_SIM_SCRATCH=/dev/shm NUMBA_CACHE_DIR="$root/cache/titan" PYTHONHASHSEED=0 P08_HOST=titan
export CUDA_VISIBLE_DEVICES=''
if [[ $1 == test ]]; then exec python -u "$root/post/split_collect.py" test; fi
exec 9>"$root/logs/collect-A1C-A2C.lock"
flock 9
exec >>"$root/logs/split.log" 2>&1
exec nice -n 5 python -u "$root/post/split_collect.py" collect

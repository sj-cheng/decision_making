#!/bin/bash
set -euo pipefail
root=$(realpath "$(dirname "$0")/..")
[[ $root == /data2/* ]]
cd "$root/snapshot/code/e56"
export PATH="$HOME/miniconda3/envs/dm_env_py311/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$root/snapshot/experiments/E087/P07"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export DM_SIM_SCRATCH=/dev/shm NUMBA_CACHE_DIR="$root/cache/main" PYTHONHASHSEED=0 P08_HOST=main CUDA_VISIBLE_DEVICES=''
exec nice -n 10 python -u "$root/post/curve_eval.py" >>"$root/logs/curve-eval.log" 2>&1

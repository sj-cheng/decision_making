#!/bin/bash
set -euo pipefail
root=$(realpath "$(dirname "$0")/..")
cd "$root/snapshot/code/e56"
env=dm_env_py311
if [[ $root == /data1/* ]];then env=decision-making; fi
export PATH="$HOME/miniconda3/envs/$env/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$root/snapshot/experiments/E087/P07"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export DM_SIM_SCRATCH=/dev/shm NUMBA_CACHE_DIR="$root/cache/mixed" PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export ATEN_CPU_CAPABILITY=avx2 MKL_ENABLE_INSTRUCTIONS=AVX2 ONEDNN_MAX_CPU_ISA=AVX2
mkdir -p "$NUMBA_CACHE_DIR"
exec 9>"$root/logs/mixed.lock"
flock -n 9
exec nice -n 17 python -u "$root/post/mixed.py" >>"$root/logs/mixed.log" 2>&1

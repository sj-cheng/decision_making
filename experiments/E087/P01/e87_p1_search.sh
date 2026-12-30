#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../../code/legacy_runs"
out=$(python3 ../../experiments/E087/locations.py P01)/search
mkdir -p "$out"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' DM_SIM_SCRATCH=/dev/shm
exec nice -n 10 "$HOME/miniconda3/envs/dm_env_py311/bin/python" -u e87_p1_search.py --workers "${1:-16}" >>"$out/batch.log" 2>&1

#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../../code/legacy_runs"
out=$(python3 ../../experiments/E087/locations.py P01)/P1
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' DM_SIM_SCRATCH=/dev/shm
exec nice -n 13 "$HOME/miniconda3/envs/dm_env_py311/bin/python" -u ../../experiments/E087/P01/e87_p1_diagnose.py >>"$out/diagnose.log" 2>&1

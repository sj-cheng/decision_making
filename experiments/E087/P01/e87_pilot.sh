#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../../code/e56"
out=$(realpath ../../current/E*/e56_1000*/e87)/body_r030/followup_v1/pilot
mkdir -p "$out"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' DM_SIM_SCRATCH=/dev/shm
py="$HOME/miniconda3/envs/dm_env_py311/bin/python"
exec >>"$out/batch.log" 2>&1
nice -n 12 "$py" -u e87_pilot.py --workers "${1:-6}"
nice -n 12 "$py" -u e87_follow_report.py pilot

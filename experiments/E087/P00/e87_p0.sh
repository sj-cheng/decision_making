#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../../code/legacy_runs"
out=$(python3 ../../experiments/E087/locations.py P00)
mkdir -p "$out"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' DM_SIM_SCRATCH=/dev/shm
py="$HOME/miniconda3/envs/dm_env_py311/bin/python"
case "$1" in
  batch) exec nice -n 8 "$py" -u e87_p0_batch.py --workers "${2:-76}" >>"$out/batch.log" 2>&1 ;;
  audit) exec nice -n 12 "$py" -u ../../experiments/E087/P00/e87_p0_audit.py >>"$out/audit.log" 2>&1 ;;
  *) exit 2 ;;
esac

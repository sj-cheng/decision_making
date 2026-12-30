#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../../../..")
[[ $root == /data1/* ]]
cd "$root/snapshot/code/e56"
env=$HOME/miniconda3/envs/decision-making
export PATH="$env/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$here:$here/../P07:$(realpath "$root/../../../parallel3")/libs:$env/lib/decision-making-cu128"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export DM_SIM_SCRATCH=/dev/shm NUMBA_CACHE_DIR="$root/cache/titan" PYTHONHASHSEED=0 P08_HOST=titan
role=$1; name=$2; seed=${3:-771}
export CUDA_VISIBLE_DEVICES=2
if [[ $role == collect ]]; then export CUDA_VISIBLE_DEVICES=''; fi
exec 9>"$root/logs/$role-$name-$seed.lock"
flock -n 9
exec >>"$root/logs/$role-$name-$seed.log" 2>&1
echo "$(date -Iseconds) $*"
if [[ $role == curve ]]; then exec python -u "$here/probe_curve.py" "$name" "$seed"; fi
if [[ $role == probe ]]; then exec python -u "$here/probe.py" "$name"; fi
exec nice -n 5 python -u "$here/baselines.py" "$@"

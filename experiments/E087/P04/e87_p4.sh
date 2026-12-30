#!/bin/bash
set -eu
cd "$(dirname "$(realpath -- "$0")")/../../../code/legacy_runs"
v=$(python3 ../../experiments/E087/locations.py P04)
env=dm_env_py311
if [[ "$v" == /data1/* ]]; then
 env=decision-making
 libs=$(python3 ../../experiments/E087/locations.py P03)
 export PYTHONPATH=$libs/libs:$HOME/miniconda3/envs/$env/lib/decision-making-cu128
fi
export PATH=$HOME/miniconda3/envs/$env/bin:$PATH PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 DM_SIM_SCRATCH=/dev/shm PYTHONDONTWRITEBYTECODE=1
mkdir -p "$v/logs"
name=$1; export CUDA_VISIBLE_DEVICES="$2"; shift 2
exec 9>"$v/$name.lock"
flock -n 9
exec >>"$v/logs/$name.log" 2>&1
echo "$(date) $*"
if [[ ${1:-} == experiments/*.py && -f "../../$1" ]]; then
    set -- "../../$1" "${@:2}"
fi
if [[ ${1:-} =~ ^e87_p4_[[:alnum:]_]+\.py$ && -f "../../experiments/E087/P04/$1" ]]; then
    set -- "../../experiments/E087/P04/$1" "${@:2}"
fi
exec nice -n 8 python -u "$@"

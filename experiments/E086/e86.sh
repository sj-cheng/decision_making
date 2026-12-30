#!/bin/bash
set -eu
cd "$(dirname "$(realpath -- "$0")")/../../code/legacy_runs"
base=$(python3 experiment_paths.py E086 --historical)
env=dm_env_py311
[[ $base != /data1/* ]] || env=decision-making
export PATH=$HOME/miniconda3/envs/$env/bin:$PATH PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1 DM_SIM_SCRATCH=/dev/shm
out=$base
mkdir -p "$out/logs"
name=$1; cpus=$2;shift 2
exec >>"$out/logs/$name.log" 2>&1
exec 9>"$out/$name.lock"
flock -n 9
echo "$(date) $*"
if [[ ${1:-} == train ]];then
 export CUDA_VISIBLE_DEVICES=$2
 export PYTHONPATH=$HOME/miniconda3/envs/$env/lib/decision-making-cu128
 shift 2
else
 export E85_FAST_CPU=1
fi
if [[ ${1:-} == experiments/*.py && -f "../../$1" ]]; then
    set -- "../../$1" "${@:2}"
fi
if [[ ${1:-} =~ ^e86_[[:alnum:]_]+\.py$ && -f "../../experiments/E086/$1" ]]; then
    set -- "../../experiments/E086/$1" "${@:2}"
fi
if [[ ${1:-} == */e86_milestone_summary.py && -f "$1" ]]; then
    set -- "$(realpath -- "$1")" "${@:2}"
    cd -- "$out"
fi
exec taskset -c "$cpus" python -u "$@"

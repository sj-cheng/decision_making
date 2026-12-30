#!/bin/bash
set -eu
cd "$(dirname "$(realpath -- "$0")")/../../code/legacy_runs"
base=$(python3 experiment_paths.py E085 --historical)
if [[ $base == /data1/* ]];then env=decision-making;else env=dm_env_py311;fi
export PATH=$HOME/miniconda3/envs/$env/bin:$PATH PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1 DM_SIM_SCRATCH=/dev/shm
out=$base
mkdir -p "$out/logs"
name=$1; cpus=$2;shift 2
case "${1##*/}" in
    e85_data.py|e85_rl.py|e85_eval.py|e85_dispatch.py|e84_train.py)
        export E85_FAST_CPU=${E85_FAST_CPU:-1} ;;
esac
if [[ ${1:-} == experiments/*.py && -f "../../$1" ]]; then
    set -- "../../$1" "${@:2}"
fi
if [[ ${1:-} =~ ^e(8[45])_[[:alnum:]_]+\.py$ ]]; then
    script="../../experiments/E0${BASH_REMATCH[1]}/$1"
    if [[ -f "$script" ]]; then set -- "$script" "${@:2}"; fi
fi
exec taskset -c "$cpus" python -u "$@" >>"$out/logs/$name.log" 2>&1

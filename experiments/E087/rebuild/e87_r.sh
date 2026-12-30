#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../../code/legacy_runs"
script=${2:-}
if [[ ${script##*/} == e87_r_speed.py || $script == */rebuild_trial/* ]]; then
    echo 'Use experiments/E087/rebuild_trial/e87_r.sh for the two-second trial' >&2
    exit 2
fi
out=$(python3 ../../experiments/E087/locations.py rebuild)
env=dm_env_py311
[[ $out != /data1/* ]] || env=decision-making
export PATH=$HOME/miniconda3/envs/$env/bin:$PATH PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 DM_SIM_SCRATCH=/dev/shm
mkdir -p "$out/logs"
name=$1; shift
exec 9>"$out/$name.lock"
flock -n 9
exec >>"$out/logs/$name.log" 2>&1
echo "$(date) $*"
export CUDA_VISIBLE_DEVICES=''
if [[ $name == collect || $name == check ]];then export ATEN_CPU_CAPABILITY=avx2 MKL_ENABLE_INSTRUCTIONS=AVX2 OPENBLAS_CORETYPE=Haswell; fi
if [[ $name == fit* ]];then
 export CUDA_VISIBLE_DEVICES=$1; shift
 if [[ $env == decision-making ]];then export PYTHONPATH=$HOME/miniconda3/envs/$env/lib/decision-making-cu128; fi
fi
if [[ ${1:-} == experiments/*.py && -f "../../$1" ]]; then
    set -- "../../$1" "${@:2}"
fi
if [[ ${1:-} =~ ^e87_[[:alnum:]_]+\.py$ && -f "../../experiments/E087/rebuild/$1" ]]; then
    set -- "../../experiments/E087/rebuild/$1" "${@:2}"
fi
if [[ ${1:-} == */e87_r_demonstrations.py && -f "$1" ]]; then
    set -- "$(realpath -- "$1")" "${@:2}"
    cd -- "$out"
fi
exec nice -n 8 python -u "$@"

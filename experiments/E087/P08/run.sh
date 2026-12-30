#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../../../..")
test -f "$root/inputs/parent.json"
cd "$root/snapshot/code/e56"
env=dm_env_py311
host=main
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$here:$here/../P07"
if [[ $root == /data1/* ]]; then
    env=decision-making
    host=titan
    export PYTHONPATH="$PYTHONPATH:$(realpath "$root/../../../parallel3")/libs:$HOME/miniconda3/envs/$env/lib/decision-making-cu128"
fi
export PATH="$HOME/miniconda3/envs/$env/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export DM_SIM_SCRATCH=/dev/shm NUMBA_CACHE_DIR="$root/cache/$host" PYTHONHASHSEED=0 P08_HOST=$host
mkdir -p "$NUMBA_CACHE_DIR" "$root/logs" "$root/meta" "$root/checks"
name=$1; shift
exec 9>"$root/logs/$host-$name.lock"
flock -n 9
exec >>"$root/logs/$host-$name.log" 2>&1
echo "$(date -Iseconds) $host $name $*"
case "$name" in
 comm) test "$host" = main; exec nice -n 8 python -u "$here/communication.py" "$@" ;;
 ppo*) test "$host" = titan; export CUDA_VISIBLE_DEVICES=2; exec nice -n 5 python -u "$here/baselines.py" "$@" ;;
 *) exec nice -n 10 python -u "$here/$name.py" "$@" ;;
esac

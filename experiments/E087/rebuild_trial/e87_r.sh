#!/usr/bin/env bash
# Historical two-second link trial only. Do not use the 5 Hz collector.
set -euo pipefail
trial=$(cd "$(dirname "$0")" && pwd -P)
cd "$trial/../../../code/legacy_runs"
out=$(python3 "$trial/../locations.py" rebuild_trial --historical)
case "${1:-}" in
    check|collect|queue|maps|speed) name=$1; shift ;;
    *) echo 'Expected a trial job name and script' >&2; exit 2 ;;
esac
case "${1:-}" in
    e87_r_speed.py|e87_r_collect.py|e87_r_maps.py|e87_r_dispatch.py) script=$1; shift ;;
    *) echo 'Expected a rebuild_trial script' >&2; exit 2 ;;
esac
env=dm_env_py311
[[ $out != /data1/* ]] || env=decision-making
export PATH="$HOME/miniconda3/envs/$env/bin:$PATH" PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export DM_SIM_SCRATCH=/dev/shm CUDA_VISIBLE_DEVICES=''
mkdir -p "$out/logs"
exec 9>"$out/$name.lock"
flock -n 9
exec >>"$out/logs/$name.log" 2>&1
echo "$(date) $script $*"

# The archived collector hashes files relative to its own directory. Recreate
# just that layout for this process, leaving both sets of originals untouched.
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp/code/e56"
ln -s "$PWD/../solvers" "$tmp/code/solvers"
for file in e87_body{,_batch,_replay,_motion}.py e86_accel.py e79_comm.py e76_networks.py e68_belief.py e74b_transfer.py e86_probe_sample.so e87_body_replay.html; do
    if [[ -f $file ]]; then ln -s "$PWD/$file" "$tmp/code/e56/$file"; fi
done
cp "$trial"/e87_r_{speed,collect,teacher,maps}.py "$tmp/code/e56/"
export PYTHONPATH="$PWD:$PWD/..${PYTHONPATH:+:$PYTHONPATH}"
if [[ $script == e87_r_dispatch.py ]]; then
    nice -n 8 python -u "$trial/$script" "$@"
else
    nice -n 8 python -u "$tmp/code/e56/$script" "$@"
fi

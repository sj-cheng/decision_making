#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../code/legacy_runs"
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
py=/home/sjc/miniconda3/envs/dm_env_py311/bin/python
out=$(python3 experiment_paths.py E077)
case "$1" in
value)
 "$py" ../../experiments/E077/e77_value.py audit
 for seed in 771 772 773; do for kind in independent additive joint; do echo "--kind $kind --seed $seed"; done; done | xargs -n4 -P2 "$py" -u ../../experiments/E077/e77_value.py fit
 "$py" ../../experiments/E077/e77_value.py select ;;
motion)
 for seed in 771 772 773; do for kind in small transformer; do echo "motion_${kind}_$seed"; done; done | xargs -n1 -P2 "$py" -u ../../experiments/E077/e77_motion.py fit ;;
speed)
 for stage in smoke development blind; do "$py" -u ../../experiments/E077/e77_speed.py "$stage" --workers 32; done ;;
diagnose)
 until test -f "$out/motion/fits/motion_small_771.json"; do sleep 10; done
 "$py" -u ../../experiments/E077/e77_motion.py diagnose --workers 12 --count 160 ;;
eval)
 "$py" -u ../../experiments/E077/e77_eval.py ;;
refine)
 until test -f "$out/value/selected.json" && test -f "$out/actor/fits/outcome_773.json"; do sleep 10; done
 "$py" -u ../../experiments/E077/e77_refine.py ;;
*) exit 2 ;;
esac

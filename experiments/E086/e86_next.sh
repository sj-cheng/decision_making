#!/bin/bash
set -eu
cd "$(dirname "$0")/../../code/legacy_runs"
base=$(python3 experiment_paths.py E086)
if [[ $base == /data1/* ]];then
  # Reuse the primary evaluation pool after its last group finishes.
  until [[ -s $base/D1/771.done.json ]]; do sleep 30; done
  flock "$base/eval.lock" -c true
  exec bash ../../experiments/E086/e86.sh secondary 44-55 ../../experiments/E086/e86_eval.py B4 B5 D1 D2 G1 G2
else
  until [[ -s $base/F3/771/100000.json ]]; do sleep 60; done
  exec nice -n 5 bash ../../experiments/E086/e86.sh rl-eval 0-11 ../../experiments/E086/e86_eval.py F1 F2 F3 F8
fi

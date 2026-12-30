#!/bin/bash
set -eu
cd "$(dirname "$0")/../../code/legacy_runs"
for gpu in 0 1 2; do
    seed=$((771+gpu))
    name=E86-last2-$seed
    tmux has-session -t "=$name" 2>/dev/null || tmux new-session -d -s "$name" \
      "E85_FAST_CPU=1 nice -n 6 bash ../../experiments/E086/e86.sh last2-$seed 0-1 train $gpu ../../experiments/E086/e86_partial.py $seed"
done

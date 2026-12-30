#!/bin/bash
# Invoke only after the previous E86 worker group has exited. e86.sh takes the same lock.
set -eu
cd "$(dirname "$0")/../../code/legacy_runs"
export E85_FAST_CPU=1
case "$1" in
  rl) export E86_HEADROOM=1; args=(rl 0-111); new=(rl); old=(../../experiments/E086/e86_rl.py);;
  course) args=(course 3-55); new=(rl G1 G2); old=(../../experiments/E086/e86_rl.py G1 G2);;
  771|772|773) i=$(($1-771)); args=(last2-$1 "$i" train "$i"); new=(last2 "$1"); old=(../../experiments/E086/e86_partial.py "$1");;
  *) exit 2;;
esac
if bash ../../experiments/E086/e86.sh "${args[@]}" ../../experiments/E086/e86_accel_run.py "${new[@]}"; then exit 0;fi
echo "Accelerated launch exited unexpectedly. Retrying stock trainer from checkpoint." >&2
exec bash ../../experiments/E086/e86.sh "${args[@]}" "${old[@]}"

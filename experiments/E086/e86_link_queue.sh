#!/bin/bash
# The second sweep takes over the communication CPUs. No test score is read to choose the rate.
set -eu
cd "$(dirname "$0")/../../code/e56"
base=$(realpath ../../current/E*/e56_1000*/e86/learned_hmcts32)
flock "$base/comm.lock" -c true
for arm in C{1..7};do test -s "$base/results/$arm.done.json";done
exec bash e86.sh select 54-73 ../../experiments/E086/e86_select.py

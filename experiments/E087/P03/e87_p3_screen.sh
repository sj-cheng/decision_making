#!/bin/bash
set -eu
cd "$(dirname "$0")/../../../code/legacy_runs"
v=$(python3 ../../experiments/E087/locations.py P03)
# Use the same exclusive CPU pool on the shared server.
flock "$v/expand05.lock" true
exec bash ../../experiments/E087/P03/e87_parallel.sh safety '' e87_s_batch.py safety

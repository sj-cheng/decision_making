#!/bin/bash
set -eu
cd "$(dirname "$0")/../../../code/e56"
v=$(realpath ../../current/E*/e56_1000*)/e87/body_r030/parallel3
# Use the same exclusive CPU pool on the shared server.
flock "$v/expand05.lock" true
exec bash e87_parallel.sh safety '' e87_s_batch.py safety

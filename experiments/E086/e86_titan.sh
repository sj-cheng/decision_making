#!/bin/bash
set -eu
cd "$(dirname "$0")/../../code/legacy_runs"
base=$(python3 experiment_paths.py E086)
[[ $base == /data1/* ]]
for i in 0 1 2;do
 s=$((771+i))
 for lane in short scale big extraA5 extraA6;do
  case $lane in
   short) args="B1 B2 B3 B6 E1";cpu=$((2*i));;
   scale) args="A2 A4";cpu=$((6+2*i));;
   big) cpu=$((12+2*i));args=A7;;
   extraA5) cpu=$((2*i));args=A5;;
   extraA6) cpu=$((6+2*i));args=A6;;
  esac
  todo=0
  for g in $args;do [[ -s $base/$g/$s.done.json ]] || todo=1;done
  ((todo)) || continue
  name=E86-$lane$s
  flock -n "$base/$lane$s.lock" -c true || continue
  tmux has-session -t "=$name" 2>/dev/null || tmux new-session -d -s "$name" "bash ../../experiments/E086/e86.sh $lane$s $cpu-$((cpu+1)) train $i e86_fit.py $s $args"
 done
done

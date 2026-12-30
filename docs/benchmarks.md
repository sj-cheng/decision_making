# Baseline benchmark

For the obstacle-map benchmark with V7 models, updated MAPPO, 80 CPU workers,
and resumable episode chunks, run from the repository root:

```bash
bash code/benchmarks/run_benchmark_obstacles.sh --workers 80
```

Use `OBSTACLE_LAYOUT=four` for four obstacles (default: two). Full commands,
protocol details, and smoke checks are in
[`docs/protocols/BENCHMARK_OBSTACLES.md`](protocols/BENCHMARK_OBSTACLES.md).

The reproducible first-stage benchmark is implemented in
`code/benchmarks/benchmark_baselines.py`. It evaluates Random, Greedy, Policy Only,
Search Only, Search + Learning, MAPPO and Large-budget MCTS against fixed
strong opponents, and writes both per-episode CSV files and summary files.
The benchmark keeps the current Example8 global/no-obstacle protocol: direct
propagation with the active Example8 speed and spawn settings; the protocol
name is stored in `config.json`.
Per-episode records now contain separate `evader_*_latency_ms` and
`pursuer_*_latency_ms` statistics.  The legacy `mean_latency_ms` fields are
the complete joint action-call latency and should not be reported as either
method's standalone latency.  Search, policy, and MAPPO solvers are invoked
with the relevant team mask so unused actions are not computed and timed.
Run the Python examples below from `code/` after restoring the required models.
The shell launchers resolve relative output paths from the repository root.
Use `PYTHON_BIN` to select an interpreter for the sweep and round-robin launchers, or `PYTHON` for the obstacle launcher.

Run a small smoke test with

```
MPLCONFIGDIR=/tmp/mpl python benchmarks/benchmark_baselines.py --seeds 1 --large-seeds 1 --episodes 3 \
  --methods Random Greedy "Policy Only" "Search Only" "Search + Learning" \
  --search-only-budget 20 --search-learning-budget 10 --large-budget 100 \
  --beta-policy 0.5 --beta-value 0.5 --output ../current/benchmarks/smoke
```

For the fastest latency/schema validation, omit the expensive reference and
MAPPO matchups:

```
MPLCONFIGDIR=/tmp/mpl python benchmarks/benchmark_baselines.py --seeds 1 --episodes 2 \
  --search-only-budget 20 --search-learning-budget 10 --round-robin \
  --methods "Policy Only" "Search Only" "Search + Learning" \
  --output /tmp/benchmark_smoke_current --no-progress
```

Train the MAPPO checkpoint before including that method:

```
python train_mappo.py --episodes 512 \
  --output ../current/baselines/mappo_global.pt
```

The full first-stage run uses the paper budget and five seeds:

```
MPLCONFIGDIR=/tmp/mpl python benchmarks/benchmark_baselines.py --seeds 5 --large-seeds 1 --episodes 200 \
  --search-only-budget 3000 --search-learning-budget 1000 --large-budget 50000 \
  --beta-policy 0.5 --beta-value 0.5 \
  --round-robin \
  --methods "Policy Only" "Search Only" "Search + Learning" MAPPO "Large-budget MCTS" \
  --mappo-checkpoint ../current/baselines/mappo_ego_50k.pt \
  --output ../current/benchmarks/full
```

Independent matchups can be distributed across CPU worker processes. Use a
small worker count first because each MCTS matchup is CPU-intensive:

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl \
python benchmarks/benchmark_baselines.py --seeds 5 --large-seeds 1 --episodes 200 \
  --search-only-budget 3000 --search-learning-budget 1000 --large-budget 50000 \
  --beta-policy 0.5 --beta-value 0.5 --workers 8 --parallel \
  --round-robin \
  --methods "Policy Only" "Search Only" "Search + Learning" MAPPO "Large-budget MCTS" \
  --mappo-checkpoint ../current/baselines/mappo_ego_50k.pt \
  --output ../current/benchmarks/full_parallel
```

In parallel mode the terminal progress bar counts environment steps for the
whole run, while its status line reports the active matchup, seed, episode,
step, active workers, and completed chunks.  Each completed chunk is also
printed as a separate line.  The default heartbeat is every five environment
steps; use `--progress-step-interval 1` when you need a heartbeat on every
step (with a small IPC overhead).

Any matchup containing Large-budget MCTS uses `--large-seeds` so that the
50,000-simulation reference does not multiply the full five-seed cost.  Other
matchups use `--seeds`.  The effective budgets, beta values, checkpoint paths,
and seed lists are saved to `config.json` in the output directory.

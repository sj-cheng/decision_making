"""Run already-trained refinement arms ahead of the existing sequential evaluation queue."""
import os
from concurrent.futures import ProcessPoolExecutor
import torch
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e77_eval as ev

if __name__ == '__main__':
    torch.set_num_threads(1)
    seeds=ev.a.SEEDS
    assert all((ev.a.OUT/'refine'/f'done_{seed}.json').exists() for seed in seeds)
    tags=[f'refine_{k}_{s}' for k in ('il','ppo') for s in seeds]
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        for split in ('development','blind'):
            ev.wave(pool,split,tags)

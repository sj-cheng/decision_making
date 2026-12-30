"""E62 fresh paired starts, closed-loop waypoint interventions and matched PPO/BC."""
import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F
import sys

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E060")]

import e60_motion as motion
from e59_search import parallel, summary, metrics, paired, play_with_opponent, save, read
from e59_imitation import Clone, DIRECT, arrays, observation
from advanced_network_runs import TRAIN, VALID
from run_1000_cruise import _legal

from experiment_paths import output as experiment_output

OUT = experiment_output("E062")
WEIGHTS = motion.OUT / "models/control/best.pt"
SEARCH = ("none16", "small16", "small24")
SEEDS = (62, 162)
N_ROUNDS = 8


def cases():
    manifest = OUT / "cases.json"
    if not manifest.exists():
        rng = np.random.default_rng(620019)
        entries = []
        for i, template in enumerate(motion.confirmation_cases()):
            world = read(Path(template["path"]))
            points = []
            while len(points) < 4:
                point = rng.uniform(-8.7, 8.7, 2)
                if _legal(point, np.array(world["map"])) and all(
                    np.linalg.norm(point-p) >= (3 if j < 2 <= len(points) else 2) for j,p in enumerate(points)
                ):
                    points.append(point)
            world["worlds"][0]["initial"][:8] = np.ravel(points).tolist()
            name = f"e62_{i:03}"
            path = OUT / "worlds" / (name + ".json")
            save(path, world)
            entries.append(dict(case=name, path=str(path), seed=int(rng.integers(2**30))))
        save(manifest, entries)
    return read(manifest)


def play(case, **settings):
    with TemporaryDirectory(dir=OUT) as tmp:
        return play_with_opponent(case, Path(tmp), **settings)


def evaluate(task):
    arm, case, split = task
    dest = OUT / split / arm / case["case"] / "result.json"
    if dest.exists():
        return
    if arm in SEARCH:
        small = arm.startswith("small")
        cfg = dict(e52_mode="nar" if small else "none", e52_budget=int(arm[-2:]),
                   search_experiment=motion.Shortlist("base32"))
        if small:
            cfg["nar_override"] = motion.load(motion.Attention(64, 2),
                motion.model_folder("expanded","small",52) / "best.pt")
    else:
        policy = motion.DirectMenu("control_menu")
        if arm != "frozen":
            policy.model = motion.load(Clone("context_ordinary"), OUT/"models"/arm/"final.pt")
        cfg = dict(e52_mode="none", pursuer_structure="local", direct_policy=policy)
    row = summary(play(case, **cfg), case, arm)
    save(dest,row)


def report(split,arms,cs):
    rows = {a:[read(OUT/split/a/c["case"]/"result.json") for c in cs] for a in arms}
    save(OUT/"reports"/(split+".json"),{a:dict(**metrics(rs),**paired(rs,rows[arms[0]])) for a,rs in rows.items()})


if __name__ == "__main__":
    import sys
    phase = sys.argv[1]
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    if phase == "init":
        cases()
    elif phase in ("search","timing"):
        cs = cases() if phase=="search" else cases()[::6]
        tasks=[(a,c,phase) for i,c in enumerate(cs) for a in SEARCH[i%3:]+SEARCH[:i%3]]
        if phase=="search":
            parallel(evaluate,tasks)
        else:
            for task in tasks:
                evaluate(task)
        report(phase,SEARCH,cs)
    else:
        from e62_students import dispatch
        dispatch(phase)

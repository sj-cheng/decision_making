"""E59 paired experiments in the E58 simulator, with the frozen 32-search opponent."""

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from concurrent.futures import ProcessPoolExecutor
import os
from tempfile import TemporaryDirectory

import numpy as np
import torch

from network_search_positions import (
    BASE,
    DEV,
    OPPONENT,
    OUT as E58,
    Attention,
    SetPolicy,
    Setup,
    load,
    outcome,
    play_with_opponent,
    read,
    save,
)

from experiment_paths import output as experiment_output

OUT = experiment_output("E059")
MAIN = ("base32", "set32", "geom3_set32", "rank3_set32")


def geometric_order(obs, points):
    """Rank by target progress, or motion continuity when no target is tracked."""
    endpoints = np.asarray(points)
    targets = np.asarray(obs.belief.particles).reshape(-1, 2)
    if len(targets):
        score = -np.linalg.norm(endpoints[:, None] - targets[None], axis=2).min(axis=1)
    else:
        direction = np.array([np.cos(obs.heading), np.sin(obs.heading)])
        score = (endpoints - obs.pose) @ direction
    return np.argsort(-score, kind="stable")


class Shortlist(Setup):
    def __init__(self, arm):
        super().__init__("rank3" if arm == "rank3_set32" else arm)

    @torch.inference_mode()
    def shortlist(self, obs, pools):
        if self.arm != "geom3_set32":
            return super().shortlist(obs, pools)
        return [
            (opt, [pts[i] for i in geometric_order(obs, pts)[:3]] if opt != 3 and len(pts) > 3 else pts)
            for opt, pts in pools
        ]

    def begin(self, controller, obs, captured):
        if self.arm == "geom3_set32":
            controller.candidate_shortlist = self.shortlist
        else:
            super().begin(controller, obs, captured)


def prior(arm):
    if arm.startswith("base"):
        return load(Attention(128, 4), BASE)
    return load(SetPolicy(), E58 / "best.pt")


def play_search(case, folder, arm, budget, driver=None, hook=None):
    return play_with_opponent(
        case,
        folder,
        e52_mode="nar",
        nar_override=prior(arm),
        e52_budget=budget,
        search_experiment=driver or Shortlist(arm),
        decision_hook=hook,
    )


def summary(trace, case, arm):
    logs = trace["logs"]
    return dict(
        case=case["case"],
        seed=case["seed"],
        arm=arm,
        opponent=OPPONENT,
        evader_simulations=trace["e53_simulations"],
        **outcome(trace),
        team_ms=[l["coordination"]["team_decision_ms"] for l in logs],
        search_ms=[s["elapsed_ms"] for l in logs for s in l["search"].values()],
        simulations=[s["simulations"] for l in logs for s in l["search"].values()],
        infeasible=sum(not r["feasible"] for l in logs for r in l["minco"].values()),
        agent_decisions=2 * len(logs),
    )


def existing(arm, case):
    path = E58 / "episodes" / arm / case["case"] / "result.json"
    row = read(path)
    if (row["opponent"], row["evader_simulations"], row["case"], row["seed"], row["arm"]) != (
        OPPONENT,
        32,
        case["case"],
        case["seed"],
        arm,
    ):
        raise ValueError(f"incompatible E58 result: {path}")
    return dict(row, reused_from=str(path))


def evaluate(task):
    arm, case = task
    folder = OUT / "search" / arm / case["case"]
    dest = folder / "result.json"
    if dest.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    if arm in ("set32", "set64") and case in DEV:
        row = existing(arm, case)
    else:
        with TemporaryDirectory(dir=folder) as tmp:
            trace = play_search(case, Path(tmp), arm, 16 if arm == "set16" else 32)
        row = summary(trace, case, arm)
    save(dest, row)


def parallel(function, tasks):
    torch.set_num_threads(1)
    tasks = list(tasks)
    with ProcessPoolExecutor(min(len(os.sched_getaffinity(0)), len(tasks))) as pool:
        for _ in pool.map(function, tasks, chunksize=1):
            pass


def paired(rows, baseline):
    by_case = {r["case"]: r for r in baseline}
    wins = losses = 0
    for r in rows:
        other = by_case[r["case"]]
        assert (other["seed"], other["opponent"]) == (r["seed"], r["opponent"])
        success = int(r["captures"] == 2) - int(other["captures"] == 2)
        wins += success == 1
        losses += success == -1
    return dict(wins=wins, losses=losses)


def metrics(rows):
    return dict(
        episodes=len(rows),
        double=sum(r["captures"] == 2 for r in rows),
        first=sum(r["captures"] >= 1 for r in rows),
        capped_time=float(np.mean([r["double"] for r in rows])),
        collisions=sum(r["collisions"] for r in rows),
        team_p95_ms=float(np.percentile(np.concatenate([r["team_ms"] for r in rows]), 95)),
        agent_p50_ms=float(np.percentile(np.concatenate([r["search_ms"] for r in rows]), 50)),
        agent_p95_ms=float(np.percentile(np.concatenate([r["search_ms"] for r in rows]), 95)),
    )


def main():
    for arm in ("set32", "set64"):
        for case in DEV:
            evaluate((arm, case))
    parallel(evaluate, [(arm, case) for case in DEV for arm in ("base32", "geom3_set32", "rank3_set32")])
    rows = {arm: [read(OUT / "search" / arm / c["case"] / "result.json") for c in DEV] for arm in MAIN}
    stats = {arm: dict(**metrics(rs), **paired(rs, rows["set32"])) for arm, rs in rows.items()}
    # Select on development episodes only. All held-out evaluations use the frozen choice.
    winner = min(MAIN, key=lambda a: (-stats[a]["double"], stats[a]["team_p95_ms"]))
    save(OUT / "search" / "selection.json", dict(winner=winner, stats=stats))


if __name__ == "__main__":
    main()

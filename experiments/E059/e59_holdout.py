"""Frozen new starts, equal-core timing and end-to-end paired E59 reports."""

import argparse
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
import sys

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E058")]

from advanced_network_runs import M, TRAIN, VALID
from run_1000_cruise import _legal
from e59_search import (
    DEV,
    E58,
    MAIN,
    OUT,
    Shortlist,
    load,
    metrics,
    paired,
    parallel,
    play_with_opponent,
    prior,
    read,
    save,
    summary,
)
from e59_imitation import Clone, DIRECT, MODES, Student
from e59_decision import DATA, PairHead, Probe
import direct_waypoint_rl as bc

HELD = OUT / "heldout"


def manifest():
    path = HELD / "cases.json"
    if path.exists():
        return read(path)
    rng = np.random.default_rng(590027)
    layouts = {}
    for c in M["formal"]:
        template = read(Path(c["path"]))
        layouts.setdefault(json.dumps(template["map"]), template)
    known = {json.dumps(read(Path(c["path"]))["map"]) for c in TRAIN + VALID + DEV}
    keys = sorted(set(layouts) - known)
    selected = rng.choice(len(keys), size=12, replace=False)
    cases = []
    for i, k in enumerate(selected):
        template = layouts[keys[k]]
        boxes = np.array(template["map"], dtype=float)
        for j in range(4):
            positions = []
            while len(positions) < 4:
                pos = rng.uniform(-8.7, 8.7, size=2)
                if _legal(pos, boxes) and all(
                    np.linalg.norm(pos - q) >= (3 if len(positions) >= 2 and a < 2 else 2)
                    for a, q in enumerate(positions)
                ):
                    positions.append(pos)
            name = f"e59_hold_{i:02}_{j:03}"
            state = list(template["worlds"][0]["initial"])
            state[:8] = np.ravel(positions).tolist()
            world = dict(template["worlds"][0], initial=state)
            f = HELD / "cases" / (name + ".json")
            save(f, dict(template, worlds=[world]))
            cases.append(dict(case=name, path=str(f), seed=int(rng.integers(2**30))))
    save(path, cases)
    return cases


class Profile(Shortlist):
    """Measure nested local search costs on a dedicated logical core."""

    def __init__(self, arm):
        super().__init__(arm)
        self.timings = []

    def begin(self, controller, obs, captured):
        super().begin(controller, obs, captured)
        self.current = dict(
            agent=obs.agent_id, cycle=obs.cycle, prior_ms=0.0, shortlist_ms=0.0, expansion_ms=0.0
        )
        self.timings.append(self.current)
        if not getattr(controller, "profiling_expansion", False):
            expand = controller._expand

            def measured(*args, **kw):
                start = time.perf_counter()
                val = expand(*args, **kw)
                self.current["expansion_ms"] += (time.perf_counter() - start) * 1000
                return val

            controller._expand = measured
            controller.profiling_expansion = True

    def shortlist(self, obs, pools):
        start = time.perf_counter()
        result = super().shortlist(obs, pools)
        self.current["shortlist_ms"] += (time.perf_counter() - start) * 1000
        return result


def old_direct(model, ckpt):
    return bc.Direct(
        load(bc.ActorCritic(model), E58 / ("direct_waypoint_" + model) / (ckpt + ".pt")), False
    )


def run(task):
    arm, case, stage = task
    dest = HELD / stage / arm / case["case"] / "result.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (dest.parent / "result.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.exists():
            run_episode(arm, case, stage, dest)


def run_episode(arm, case, stage, dest):
    setup = None
    if arm in MODES:
        student = Student(load(Clone(arm), DIRECT / "models" / arm / "bc.pt"))
    elif arm in ("e58_xl_bc", "e58_transformer_xl_ppo", "ppo_bc05_32"):
        student = old_direct("xl", "bc") if arm == "e58_xl_bc" else old_direct("transformer_xl", "ppo")
        if arm == "ppo_bc05_32":
            student = bc.Direct(
                load(bc.ActorCritic("transformer_xl"), DIRECT / "transformer_xl_ppo_bc05/update_32.pt"),
                False,
            )
    else:
        student = None
    if student is not None:
        kw = dict(e52_mode="none", pursuer_structure="local", direct_policy=student)
    else:
        base = arm
        if arm in ("margin", "gate", "switch"):
            kind = "switch" if arm == "switch" else "cut"
            base = read(OUT / "search/selection.json")["winner"] if arm == "switch" else "set64"
            net = None
            threshold = None
            if arm != "margin":
                net = load(PairHead(25 if kind == "switch" else 10), DATA / kind / "best.pt")
                threshold = read(DATA / kind / "ready.json")["threshold"]
            setup = Probe(arm, base, net=net, threshold=threshold)
        else:
            setup = Profile(base) if stage == "timing" else Shortlist(base)
        net = prior(base)
        if stage == "timing" and isinstance(setup, Profile):
            rank = net.rank_actions

            def timed_prior(*args):
                start = time.perf_counter()
                scores = rank(*args)
                setup.current["prior_ms"] += (time.perf_counter() - start) * 1000
                return scores

            net.rank_actions = timed_prior
        budget = 64 if base == "set64" else 16 if base == "set16" else 32
        kw = dict(e52_mode="nar", e52_budget=budget, nar_override=net, search_experiment=setup)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        trace = play_with_opponent(case, Path(tmp), **kw)
    row = summary(trace, case, arm)
    if isinstance(setup, Profile):
        row["local_stages"] = setup.timings
    save(dest, row)


def results(cases, folder):
    return [read(folder / c["case"] / "result.json") for c in cases]


def old_rows(path):
    # E58 direct summaries identify case via parent directory; seed comes from
    # its frozen DEV manifest, which is also used by E59.
    return [dict(read(path / c["case"] / "result.json"), case=c["case"], seed=c["seed"]) for c in DEV]


def wait_rows(arms, paths):
    for arm in arms:
        if not all((paths[arm] / c["case"] / "result.json").is_file() for c in DEV):
            raise FileNotFoundError(f"{arm}: required development results are incomplete")


def main(stage):
    torch.set_num_threads(1)
    cases = manifest()
    if stage == "manifest":
        return
    select = read(OUT / "search/selection.json")
    if stage == "timing":
        # Two maps, two starts on each; fixed CPU and alternating arm order.
        # Comparison is server simulation latency and includes the common sensors.
        timing_cases = [cases[i] for i in (0, 1, 24, 25)]
        for i, c in enumerate(timing_cases):
            order = list(MAIN[i:]) + list(MAIN[:i])
            for a in order:
                run((a, c, stage))
        save(
            HELD / "timing_summary.json",
            {a: metrics(results(timing_cases, HELD / stage / a)) for a in MAIN},
        )
        return
    if stage == "search":
        arms = list(dict.fromkeys(["base32", "set32", select["winner"]]))
        control = "set32"
    elif stage == "adaptive":
        paths = {a: OUT / "search" / a for a in ("set16", "set32", "set64")}
        paths.update({a: DATA / "eval" / a for a in ("gate", "margin", "switch")})
        wait_rows(paths, paths)
        stat = {a: metrics(results(DEV, p)) for a, p in paths.items()}
        # Pareto candidates in dev: fastest arm matching set32 double count,
        # plus highest capture with latency as the tie-breaker.
        fast = min(
            (a for a in stat if stat[a]["double"] >= stat["set32"]["double"]),
            key=lambda a: stat[a]["team_p95_ms"],
        )
        best = min(stat, key=lambda a: (-stat[a]["double"], stat[a]["team_p95_ms"]))
        arms = list(dict.fromkeys(["set32", select["winner"], fast, best]))
        save(HELD / "adaptive_selection.json", dict(stats=stat, fast=fast, best=best))
        control = "set32"
    else:
        paths = {a: DIRECT / "eval" / a for a in MODES}
        paths["ppo_bc05_32"] = DIRECT / "transformer_xl_ppo_bc05" / "eval" / "32"
        wait_rows(paths, paths)
        rows = {a: results(DEV, p) for a, p in paths.items()}
        rows["e58_xl_bc"] = old_rows(E58 / "direct_waypoint_xl/eval/bc")
        rows["e58_transformer_xl_ppo"] = old_rows(E58 / "direct_waypoint_transformer_xl/eval/final")
        stat = {a: metrics(v) for a, v in rows.items()}
        best = min(paths, key=lambda a: (-stat[a]["double"], -stat[a]["first"], stat[a]["team_p95_ms"]))
        arms = ["e58_xl_bc", "e58_transformer_xl_ppo", best]
        control = "e58_transformer_xl_ppo"
        save(
            HELD / "direct_selection.json",
            dict(
                stats=stat,
                winner=best,
                comparisons={a: paired(v, rows["e58_xl_bc"]) for a, v in rows.items()},
            ),
        )
    parallel(run, [(a, c, "episodes") for c in cases for a in arms])
    records = {a: results(cases, HELD / "episodes" / a) for a in arms}
    save(
        HELD / (stage + "_summary.json"),
        {a: dict(**metrics(v), **paired(v, records[control])) for a, v in records.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["manifest", "search", "timing", "adaptive", "direct"])
    p.add_argument("--when-ready", action="store_true")
    args = p.parse_args()
    if args.when_ready:
        if args.stage == "adaptive":
            required = [
                DATA / "eval" / a / c["case"] / "result.json"
                for a in ("switch", "gate", "margin")
                for c in DEV
            ]
            required += [OUT / "search" / "set16" / c["case"] / "result.json" for c in DEV]
        elif args.stage == "direct":
            required = [DIRECT / "eval" / a / c["case"] / "result.json" for a in MODES for c in DEV]
            required += [
                DIRECT / "transformer_xl_ppo_bc05" / "eval" / "32" / c["case"] / "result.json" for c in DEV
            ]
        else:
            p.error("--when-ready supports adaptive or direct")
        required.append(HELD / "search_summary.json")
        while not all(f.is_file() for f in required):
            time.sleep(30)
    main(args.stage)

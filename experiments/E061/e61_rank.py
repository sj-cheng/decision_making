"""E61 paired budget ablation, reused-data ranking, and actual simulator branches."""
import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E060"))

import e60_motion as prev
from attention_diffusion_experiment import teacher_tensors, loss_att
from e59_search import DEV, parallel, play_with_opponent, summary, save, read
from advanced_network_runs import TRAIN, VALID
from network_geometry_experiment import encode
from solvers.e50_distributed_geometry import evaluate_minco_endpoint
from solvers.e52_hmcts import LocalSnapshot

from experiment_paths import output as experiment_output

OUT = experiment_output("E061")


def ranker():
    return prev.load(prev.Attention(64, 2), OUT / "model" / "best.pt")


class RankedDirect(prev.DirectMenu):
    def __init__(self):
        super().__init__("control_menu")
        self.ranker = ranker()

    @torch.inference_mode()
    def act(self, obs, scan, captured):
        action, _ = self.model.policy(torch.from_numpy(prev.observation(obs, scan, captured))[None])
        nominal = obs.pose + action[0].numpy()
        projected = prev.reachable_waypoint(obs.pose, nominal, obs.velocity, prev.DURATION, prev.SPEED, prev.ACC)
        coast = obs.pose + obs.velocity * prev.DURATION
        candidates = [nominal, projected, .5 * (coast + projected), obs.pose + .6 * (projected - obs.pose)]
        scores = self.ranker(torch.from_numpy(np.stack([encode(obs, p, 0) for p in candidates]))).numpy()
        snapshot = LocalSnapshot(obs.local_map)
        for i in np.argsort(-scores, kind="stable"):
            p = candidates[i]
            track = evaluate_minco_endpoint(obs.pose, p, duration=prev.DURATION,
                start_velocity=obs.velocity, start_acceleration=obs.acceleration,
                max_speed=prev.SPEED, max_acceleration=prev.ACC, proxy=obs.local_map,
                continuous_speed=True, continuous_acceleration=True, pass_through=True)
            if track["feasible"] and snapshot.path_safe(track["positions"]):
                return prev.LocalPlan(obs.agent_id, p, p-obs.pose, 0., 0, -1, True, prev.DURATION, True)
        return super().act(obs, scan, captured)


def train():
    folder = OUT / "model"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "ready.json").exists():
        return
    torch.manual_seed(61)
    torch.set_num_threads(1)
    datasets = [teacher_tensors(cases) for cases in (TRAIN, VALID)]
    model = prev.Attention(64, 2).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = float("inf")
    for epoch in range(60):
        for training, data in zip((True, False), datasets):
            model.train(training)
            total = 0.
            ids = torch.randperm(len(data[0])) if training else torch.arange(len(data[0]))
            for ix in ids.split(64):
                batch = [t[ix].cuda() for t in data]
                with torch.set_grad_enabled(training):
                    loss = loss_att(model, batch, "nar")
                if training:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
                total += len(ix) * loss.item()
            if not training:
                metric = total / len(data[0])
                if metric < best:
                    best = metric
                    torch.save(model.state_dict(), folder / "best.tmp")
                    (folder / "best.tmp").replace(folder / "best.pt")
        save(folder / "progress.json", dict(epoch=epoch+1, best=best, validation=metric))
    save(folder / "ready.json", dict(train_cases=len(TRAIN), valid_cases=len(VALID), epochs=60,
         label="existing teacher root visit distribution", seed=61))


def evaluate(task):
    arm, case = task
    dest = OUT / "evaluation" / arm / case["case"] / "result.json"
    if dest.exists():
        return
    if arm.startswith("small") and arm in prev.SEARCH:
        source = prev.OUT / "dev" / arm / case["case"] / "result.json"
        if source.exists():
            save(dest, dict(read(source), reused_from=str(source)))
            return
    if arm in ("direct_control", "direct_rank"):
        cfg = dict(e52_mode="none", pursuer_structure="local",
                   direct_policy=RankedDirect() if arm == "direct_rank" else prev.DirectMenu("control_menu"))
    else:
        kind, budget = arm.rsplit("_", 1) if "_" in arm else ("small", arm[5:])
        net = ranker() if kind == "rank" else None
        cfg = dict(e52_mode="nar" if net is not None or kind == "small" else "none",
                   e52_budget=int(budget), search_experiment=prev.Shortlist("base32"))
        if kind == "small":
            net = prev.load(prev.Attention(64, 2), prev.model_folder("expanded", "small", 52) / "best.pt")
        if net is not None:
            cfg["nar_override"] = net
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        trace = play_with_opponent(case, Path(tmp), **cfg)
    save(dest, summary(trace, case, arm))


def branch(case):
    dest = OUT / "branches" / case["case"]
    if (dest / "result.json").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    selected = {}
    # Pick one predeclared phase per training case, independent of outcomes.
    phase = TRAIN.index(case) % 3
    def hook(cycle, observations, controllers, plans):
        if selected:
            return
        obs = observations[0]
        remaining = len(obs.belief.tracks)
        eligible = (cycle >= 5 if phase == 0 else
                    cycle >= 10 and remaining == 0 if phase == 1 else
                    int(policy.inputs_captured) == 1)
        if not eligible:
            return
        teacher = controllers[0].act(obs)
        nominal = plans[0].endpoint
        projected = prev.reachable_waypoint(obs.pose, nominal, obs.velocity, prev.DURATION, prev.SPEED, prev.ACC)
        alternate = .5 * (obs.pose + obs.velocity * prev.DURATION + projected)
        selected.update(cycle=cycle, phase=phase, student=nominal.tolist(),
                        alternate=alternate.tolist(), teacher=teacher.endpoint.tolist())
    class Logged(prev.DirectMenu):
        def act(self, obs, scan, captured):
            self.inputs_captured = captured
            return super().act(obs, scan, captured)
    policy = Logged("control_menu")
    def play(policy, hook):
        with TemporaryDirectory(dir=dest) as tmp:
            return play_with_opponent(case, Path(tmp), e52_mode="none",
                pursuer_structure="local", direct_policy=policy, decision_hook=hook)
    base = play(policy, hook)
    rows = {"student": summary(base, case, "student")}
    if selected:
        for choice in ("alternate", "teacher"):
            def intervene(cycle, observations, controllers, plans):
                if cycle == selected["cycle"]:
                    p = np.asarray(selected[choice])
                    plans[0] = replace(plans[0], endpoint=p, action=p-observations[0].pose)
            rows[choice] = summary(play(Logged("control_menu"), intervene), case, choice)
    save(dest / "result.json", dict(intervention=selected, outcomes=rows,
        limitation="one first eligible intervention, same downstream student; phase 0 is post-start"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("budget", "train", "rank", "branch"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase == "train":
        train()
    elif args.phase == "budget":
        parallel(evaluate, [(arm,c) for c in DEV for arm in ("none_16","none_24","none_32","small16","small24","small32")])
    elif args.phase == "rank":
        parallel(evaluate, [(arm,c) for c in DEV for arm in ("rank_16","rank_24","rank_32","direct_control","direct_rank")])
    else:
        parallel(branch, TRAIN[:18])

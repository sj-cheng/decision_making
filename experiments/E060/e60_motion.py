"""E60. Paired low-budget search and MINCO-aware direct imitation in simulation."""

import argparse
import fcntl
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F
import sys

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E058", "experiments/E059")]

from advanced_network_runs import BASE, TRAIN, VALID
from attention_diffusion_experiment import Attention
from direct_waypoint_rl import checkpoint
from e59_imitation import Clone, DIRECT, FEATURES, arrays, observation
from e59_search import (
    DEV,
    OUT as E59,
    Shortlist,
    load,
    metrics,
    paired,
    parallel,
    play_with_opponent,
    read,
    save,
    summary,
)
from network_scale_trials import model_folder
from solvers.e50_distributed_geometry import evaluate_minco_endpoint, reachable_waypoint
from solvers.e50_distributed_runtime import LocalPlan
from solvers.e52_hmcts import LocalSnapshot

from experiment_paths import output as experiment_output

OUT = experiment_output("E060")
SPEED = 1.125
ACC = 1.5
DURATION = 2.0
SEARCH = ("nar32", "nar24", "nar16", "small32", "small24")
HYBRID = ("hybrid24", "hybrid32")
TRAINED = ("control", "dynamics", "turn_dynamics")
WEIGHTS = DIRECT / "models" / "context_ordinary" / "bc.pt"


def sampled_peaks(delta, v, a):
    """Differentiable pass-through quintic; exact continuous checks are retained at execution."""
    T = DURATION
    vf = (15 * delta / T - 7 * v - T * a) / 8
    vf = vf * (SPEED / vf.norm(dim=1, keepdim=True).clamp_min(SPEED))
    dp = delta - v * T - 0.5 * a * T * T
    dv = vf - v - a * T
    c3 = 10 * dp / T**3 - 4 * dv / T**2 - 0.5 * a / T
    c4 = -15 * dp / T**4 + 7 * dv / T**3 + a / T**2
    c5 = 6 * dp / T**5 - 3 * dv / T**4 - 0.5 * a / T**3
    t = torch.linspace(0, T, 21, device=v.device, dtype=v.dtype)[:, None, None]
    vel = v + t * (a + t * (3 * c3 + t * (4 * c4 + t * 5 * c5)))
    acc = a + t * (6 * c3 + t * (12 * c4 + t * 20 * c5))
    return vel.norm(dim=2).amax(0), acc.norm(dim=2).amax(0)


def objective(model, x, y, arm):
    pred, _ = model.policy(x)
    im = F.smooth_l1_loss(pred, y, reduction="none").mean(1)
    previous = x[:, FEATURES + 4 : FEATURES + 6]
    if arm == "turn_dynamics":
        turns = (
            (previous.norm(dim=1) > 0.1)
            & (y.norm(dim=1) > 0.1)
            & (F.cosine_similarity(previous, y) < 2**-0.5)
        )
        w = 1 + 2 * turns.float()
        imitation = (w * im).sum() / w.sum()
    else:
        imitation = im.mean()
    speed, acc = sampled_peaks(pred, x[:, FEATURES : FEATURES + 2], x[:, FEATURES + 2 : FEATURES + 4])
    penalty = ((speed / SPEED - 1).relu().square() + (acc / ACC - 1).relu().square()).mean()
    return imitation + (penalty if arm != "control" else 0), pred, speed, acc


def train(arm):
    folder = OUT / "models" / arm
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "ready.json").exists():
        return
    torch.manual_seed(60)
    torch.set_num_threads(1)

    def examples(cases):
        return [
            torch.from_numpy(a).float().cuda()
            for a in arrays(DIRECT / "offline" / f"{c['case']}.npz" for c in cases)
        ]

    x, y = examples(TRAIN)
    vx, vy = examples(VALID)
    model = load(Clone("context_ordinary"), WEIGHTS).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
    best = float("inf")
    for epoch in range(40):
        model.train()
        for ix in torch.randperm(len(x)).split(128):
            loss, *_ = objective(model, x[ix], y[ix], arm)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            chunks = [objective(model, vx[ix], vy[ix], arm) for ix in torch.arange(len(vx)).split(128)]
            pred, speed, acc = [torch.cat(z) for z in list(zip(*chunks))[1:]]
            error = (pred - vy).norm(dim=1).mean().item()
            rejection = ((speed > SPEED + 1e-6) | (acc > ACC + 1e-6)).float().mean().item()
        # Same preregistered selection metric across all three warm-starts.
        score = error + rejection
        if score < best:
            best = score
            checkpoint(model, folder / "best.pt")
        info = dict(
            epoch=epoch + 1,
            validation_error_m=error,
            kinematic_violation_fraction=rejection,
            selection_score=score,
            best_score=best,
        )
        save(folder / "history" / f"{epoch + 1:02}.json", info)
    save(folder / "ready.json", info)


def menu_waypoints(obs, nominal):
    projected = reachable_waypoint(obs.pose, nominal, obs.velocity, DURATION, SPEED, ACC)
    coast = obs.pose + obs.velocity * DURATION
    return [nominal, projected, 0.5 * (coast + projected), obs.pose + 0.6 * (projected - obs.pose)]


class DirectMenu:
    def __init__(self, arm):
        self.menu = arm.endswith("_menu")
        source = arm.removesuffix("_menu")
        if source == "gmm":
            self.model = load(Clone("context_gmm"), DIRECT / "models/context_gmm/bc.pt")
        else:
            weights = WEIGHTS if source == "original" else OUT / "models" / source / "best.pt"
            self.model = load(Clone("context_ordinary"), weights)
        self.selections = Counter()
        self.trials = 0

    def propose(self, obs, scan, captured):
        x = observation(obs, scan, captured)
        action, mixture = self.model.policy(torch.from_numpy(x)[None])
        return action[0].numpy(), mixture

    @torch.inference_mode()
    def act(self, obs, scan, captured):
        delta, mixture = self.propose(obs, scan, captured)
        nominal = obs.pose + delta
        endpoint = nominal
        if self.menu:
            if mixture is not None:
                log_prob, means, _ = mixture
                order = torch.argsort(log_prob[0], descending=True, stable=True)[:4]
                candidates = obs.pose + means[0, order].numpy()
            else:
                candidates = menu_waypoints(obs, nominal)
            snapshot = LocalSnapshot(obs.local_map)
            choice = "none"
            seen = set()
            for i, p in enumerate(candidates):
                key = tuple(p)
                if key in seen:
                    continue
                seen.add(key)
                self.trials += 1
                track = evaluate_minco_endpoint(
                    obs.pose,
                    p,
                    duration=DURATION,
                    start_velocity=obs.velocity,
                    start_acceleration=obs.acceleration,
                    max_speed=SPEED,
                    max_acceleration=ACC,
                    proxy=obs.local_map,
                    continuous_speed=True,
                    continuous_acceleration=True,
                    pass_through=True,
                )
                if track["feasible"] and snapshot.path_safe(track["positions"]):
                    endpoint = p
                    choice = str(i)
                    break
            self.selections[choice] += 1
        return LocalPlan(obs.agent_id, endpoint, endpoint - obs.pose, 0.0, 0, -1, True, DURATION, True)


def flags(record):
    reasons = []
    if record["max_speed"] > SPEED + 1e-9:
        reasons.append("speed")
    if record["max_acceleration"] > ACC + 1e-9:
        reasons.append("acceleration")
    if record["endpoint_segment_collision"]:
        reasons.append("segment")
    if record["collision"]:
        reasons.append("path_or_boundary")
    if bool(reasons) == record["feasible"]:
        raise ValueError("inconsistent MINCO audit")
    return "+".join(reasons) or "ok"


class DepthPrior(Shortlist):
    """Keep the full ranker at the actual decision and use the smaller one in imagined future states."""

    def __init__(self):
        super().__init__("base32")
        self.full = load(Attention(128, 4), BASE)
        self.small = load(Attention(64, 2), model_folder("expanded", "small", 52) / "best.pt")
        self.calls = Counter()

    def begin(self, controller, obs, captured):
        self.root_cycle = obs.cycle

    def rank_actions(self, obs, endpoints, options, durations):
        root = obs.cycle == self.root_cycle
        self.calls["full_root" if root else "small_deeper"] += 1
        net = self.full if root else self.small
        return net.rank_actions(obs, endpoints, options, durations)


def episode(task):
    arm, case, split = task
    folder = OUT / split / arm / case["case"]
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "result.json"
    if dest.exists():
        return
    student = None
    hybrid = None
    if arm in HYBRID:
        hybrid = DepthPrior()
        cfg = dict(e52_mode="nar", e52_budget=int(arm[-2:]), nar_override=hybrid, search_experiment=hybrid)
    elif arm in SEARCH:
        small = arm.startswith("small")
        net = load(
            Attention(64, 2) if small else Attention(128, 4),
            model_folder("expanded", "small", 52) / "best.pt" if small else BASE,
        )
        cfg = dict(
            e52_mode="nar",
            e52_budget=int(arm[-2:]),
            nar_override=net,
            search_experiment=Shortlist("base32"),
        )
    else:
        student = DirectMenu(arm)
        cfg = dict(e52_mode="none", pursuer_structure="local", direct_policy=student)
    with TemporaryDirectory(dir=folder) as tmp:
        trace = play_with_opponent(case, Path(tmp), **cfg)
    assert trace["pursuer_max_speed"] == SPEED and trace["max_acceleration"] == ACC
    row = summary(trace, case, arm)
    records = [r for l in trace["logs"] for r in l["minco"].values()]
    row["reasons"] = dict(Counter(flags(r) for r in records))
    row["braking_tail"] = sum(r["continued_braking_tail"] for r in records)
    if hybrid is not None:
        row["prior_calls"] = dict(hybrid.calls)
    if student is not None:
        row.update(selections=dict(student.selections), candidate_checks=student.trials)
    save(dest, row)


def run_group(arms, cases, split):
    parallel(episode, [(a, c, split) for c in cases for a in arms])
    return report_group(arms, cases, split)


def report_group(arms, cases, split):
    rows = {a: [read(OUT / split / a / c["case"] / "result.json") for c in cases] for a in arms}
    stats = {}
    for a, records in rows.items():
        reasons = Counter()
        for r in records:
            reasons.update(r["reasons"])
        baseline = (
            ("nar32" if a in SEARCH + HYBRID else "original") if split in ("confirm", "timing") else arms[0]
        )
        stats[a] = dict(
            baseline=baseline,
            **metrics(records),
            **paired(records, rows[baseline]),
            reasons=dict(reasons),
            decisions=sum(r["agent_decisions"] for r in records),
        )
    save(OUT / "reports" / f"{split}_{arms[0]}.json", stats)
    return stats


def generate_confirmation_cases():
    # Use disjoint new spawns on archived evaluation layouts (no teacher labels).
    from e59_holdout import manifest as previous_holdout
    from run_1000_cruise import _legal

    cases = []
    rng = np.random.default_rng(600001)
    for i, c in enumerate(previous_holdout()):
        template = read(Path(c["path"]))
        boxes = np.asarray(template["map"])
        pos = []
        while len(pos) < 4:
            q = rng.uniform(-8.7, 8.7, 2)
            if _legal(q, boxes) and all(
                np.linalg.norm(q - v) >= (3 if len(pos) >= 2 and j < 2 else 2) for j, v in enumerate(pos)
            ):
                pos.append(q)
        state = template["worlds"][0]["initial"]
        state[:8] = np.ravel(pos).tolist()
        case = f"e60_{i:03}"
        path = OUT / "cases" / (case + ".json")
        save(path, template)
        cases.append(dict(case=case, seed=int(rng.integers(2**30)), path=str(path)))
    return cases


def confirmation_cases():
    # Different lanes need the exact same cases; publish the manifest last.
    manifest = OUT / "confirmation_cases.json"
    with (OUT / "cases.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not manifest.exists():
            save(manifest, generate_confirmation_cases())
        return read(manifest)


def claim_episode(task):
    arm, case, split = task
    folder = OUT / split / arm / case["case"]
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "result.json").exists():
        return
    with (folder / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        episode(task)


def run_queued_group(arms):
    reports = OUT / "reports"
    reports.mkdir(exist_ok=True, parents=True)
    completed = reports / f"dev_{arms[0]}.json"
    tasks = [(a, c, "dev") for c in DEV for a in arms]
    while not completed.exists():
        pending = [(a, c, s) for a, c, s in tasks if not (OUT / s / a / c["case"] / "result.json").exists()]
        if pending:
            # Fill the last wave with fixed controls if other lanes already
            # own the remaining development cases. Both controls run regardless
            # of which challenger wins, and are excluded from arm selection.
            controls = [(a, c, "confirm") for c in confirmation_cases() for a in ("nar32", "original")]
            with (OUT / "handoff.lock").open("a") as handoff:
                fcntl.flock(handoff, fcntl.LOCK_SH)
                parallel(claim_episode, pending + controls)
            if any(not (OUT / s / a / c["case"] / "result.json").exists() for a, c, s in pending):
                time.sleep(5)
        else:
            with (reports / f"{arms[0]}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not completed.exists():
                    report_group(arms, DEV, "dev")


def backfill():
    with (OUT / "handoff.lock").open("a") as handoff:
        fcntl.flock(handoff, fcntl.LOCK_SH)
        if (OUT / "selection.json").exists():
            return
        # Start at the other end from the dedicated hybrid and GMM lanes.
        # The two confirmation controls were fixed before model selection.
        tasks = [(arm, c, "dev") for c in reversed(DEV) for arm in (*HYBRID, "gmm", "gmm_menu")]
        tasks += [(arm, c, "confirm") for c in confirmation_cases() for arm in ("nar32", "original")]
        parallel(claim_episode, tasks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "phase", choices=("train", "search", "direct", "hybrid", "gmm", "backfill", "confirm", "timing")
    )
    p.add_argument("--arm", choices=("original", *TRAINED), default="original")
    args = p.parse_args()
    if args.phase == "train":
        if args.arm not in TRAINED:
            p.error("training requires a trainable arm")
        train(args.arm)
    elif args.phase == "search":
        run_group(SEARCH, DEV, "dev")
    elif args.phase == "hybrid":
        run_queued_group(HYBRID)
    elif args.phase == "gmm":
        run_queued_group(("gmm", "gmm_menu"))
    elif args.phase == "direct":
        run_group((args.arm, args.arm + "_menu"), DEV, "dev")
    elif args.phase == "backfill":
        backfill()
    elif args.phase == "timing":
        torch.set_num_threads(1)
        design = read(OUT / "selection.json")
        arms = design["arms"]
        cases = [design["cases"][i] for i in (0, 12, 24, 36)]
        for i, case in enumerate(cases):
            for arm in arms[i:] + arms[:i]:
                episode((arm, case, "timing"))
        report_group(arms, cases, "timing")
    else:
        cases = confirmation_cases()
        # The two dedicated lanes plus any released cores process this work.
        # Start the 92-worker pool only after the smaller pools have drained.
        for first in ("hybrid24", "gmm"):
            while not (OUT / "reports" / f"dev_{first}.json").is_file():
                time.sleep(3)
        stats = {}
        for group in ("nar32", "hybrid24", "original", "gmm", *TRAINED):
            stats.update(read(OUT / "reports" / f"dev_{group}.json"))

        def best(group):
            return min(group, key=lambda a: (-stats[a]["double"], stats[a]["team_p95_ms"]))

        direct = [a for a in stats if a not in SEARCH + HYBRID]
        chosen = list(
            dict.fromkeys(
                [
                    "nar32",
                    best([a for a in SEARCH + HYBRID if a != "nar32"]),
                    "original",
                    best([a for a in direct if a != "original"]),
                ]
            )
        )
        save(OUT / "selection.json", dict(arms=chosen, cases=cases))
        with (OUT / "handoff.lock").open("a") as handoff:
            fcntl.flock(handoff, fcntl.LOCK_EX)
            run_group(chosen, cases, "confirm")

"""Offline waypoint cloning and a bounded, student-state relabeling experiment."""

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import argparse
import json
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E058"))

import direct_waypoint_rl as bc
from network_search_positions import GEOM
from e59_search import DEV, E58, OUT, parallel, play_with_opponent, read, save, summary
from advanced_network_runs import TRAIN, VALID
from solvers.e50_distributed_runtime import LocalPlan
from solvers.e50_lidar_map import LidarPlanningMap, raycast_scan
from solvers.e54_pursuer_coordination import coordinate

DIRECT = OUT / "imitation"
DEMO = E58 / "direct_waypoint" / "demonstrations"
GRID = 12
FEATURES = 278
EXTRA = 6 + GRID**2
MODES = (
    "context_late",
    "context_point",
    "context_gmm",
    "raw_ordinary",
    "raw_corrected",
    "context_ordinary",
    "context_corrected",
)
N_QUERY_CASES = 16
MAX_WINDOWS = 8


def context(pose, vel, acc, previous, points):
    # One-metre cells on the local map. Counts represent observed hits only.
    cells = np.floor(points - pose + GRID / 2).astype(int)
    cells = cells[((cells >= 0) & (cells < GRID)).all(axis=1)]
    hist = np.bincount(cells[:, 0] * GRID + cells[:, 1], minlength=GRID**2)
    return np.r_[vel, acc, previous, np.log1p(hist) / 4].astype("float32")


def boundary_motion(record):
    # Logged positions sample the executed quintic over the last second.
    # Backward differentiation is exact for degree <= 5 on its final segment.
    p = np.asarray(record["executed_positions"])
    if len(p) == 1:
        return np.zeros(2), np.zeros(2)
    if len(p) < 6:
        raise ValueError("missing execution samples")
    dt = 1 / (len(p) - 1)
    v = np.array([137, -300, 300, -200, 75, -12]) @ p[-1:-7:-1] / (60 * dt)
    a = np.array([45, -154, 214, -156, 61, -10]) @ p[-1:-7:-1] / (12 * dt**2)
    # A short braking piece can stop between sample points near the boundary.
    if record["duration"] < 1 and not record["continued_braking_tail"]:
        return np.zeros(2), np.zeros(2)
    return v, a


def dump_rows(dest, **arrays):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(dest)


def extract(case):
    dest = DIRECT / "offline" / f"{case['case']}.npz"
    if dest.exists():
        return
    old = read(GEOM / "teacher" / case["case"] / "trace.json")
    world = read(Path(case["path"]))
    assert old["case"] == case["path"] and old["seed"] == case["seed"] and old["e52_budget"] == 2048
    pos = np.array(world["worlds"][0]["initial"][4:8]).reshape(2, 2)
    vel = np.zeros((2, 2))
    acc = vel.copy()
    previous = vel.copy()
    maps = [
        LidarPlanningMap(max_age=2.0, max_points=512, inflation=0.05, max_boxes=24, merge_distance=0.25)
        for _ in range(2)
    ]
    ext, ids = [], []
    captured = 0
    with np.load(DEMO / f"{case['case']}.npz") as data:
        x, y = data["x"], data["y"]
    for l in old["logs"]:
        cycle = l["cycle"]
        for i in range(2):
            k = str(i)
            scan = raycast_scan(pos[i], world["map"], stamp=float(cycle), num_rays=256, max_range=10.0)
            maps[i].update(pos[i], scan)
            if l["search"][k]["root"] and len(l["captures"]) == captured:
                row = len(ext)
                assert int(x[row, -1]) == i and abs(x[row, -3] * 80 - cycle) < 1e-4
                np.testing.assert_allclose(x[row, :256], scan.ranges / 10, atol=2e-6)
                np.testing.assert_allclose(y[row], l["plans"][k]["action"], atol=1e-5)
                ext.append(context(pos[i], vel[i], acc[i], previous[i], maps[i].points))
                ids.append((cycle, i))
            vel[i], acc[i] = boundary_motion(l["minco"][k])
            previous[i] = l["plans"][k]["action"]
        captured = len(l["captures"])
        pos = np.asarray(l["pursuers"])
    assert len(ext) == len(x) and np.isfinite(ext).all()
    dump_rows(dest, x=np.column_stack((x, ext)).astype("float32"), y=y, step=ids)


def archive_late(case):
    """Read full historical games on training layouts. No simulator rollout or teacher query."""
    dest = DIRECT / "archive_late" / f"{case['case']}.npz"
    if dest.exists():
        return
    path = GEOM.parent / "results" / "both_branch" / case["case"] / "trace.json"
    tr = read(path)
    assert (tr["case"], tr["seed"], tr["requested_cycles"], tr["e52_budget"], tr["lidar_rays"]) == (
        case["path"],
        case["seed"],
        80,
        256,
        256,
    )
    world = read(Path(case["path"]))
    pose = np.asarray(world["worlds"][0]["initial"][4:8]).reshape(2, 2)
    maps = [
        LidarPlanningMap(max_age=2.0, max_points=512, inflation=0.05, max_boxes=24, merge_distance=0.25)
        for _ in range(2)
    ]
    vel = np.zeros((2, 2))
    acc = vel.copy()
    previous = vel.copy()
    captured = 0
    rows = []
    actions = []
    steps = []
    for l in tr["logs"]:
        cycle = l["cycle"]
        for i in (0, 1):
            k = str(i)
            # The two-second rolling map at cycle 40 needs scans from 38 onward.
            if cycle >= 38:
                scan = raycast_scan(pose[i], world["map"], stamp=float(cycle), num_rays=256, max_range=10.0)
                maps[i].update(pose[i], scan)
            root = l["search"][k]["root"]
            if (
                cycle >= 40
                and root
                and len(l["captures"]) == captured
                and l["plans"][k]["candidate_id"] >= 0
            ):
                peer = np.array(root[0]["features"][9:14])
                peer[:2] /= 10
                raw = bc.features(scan, pose[i], peer, l["beliefs"][k], cycle, captured, i)
                rows.append(np.r_[raw, context(pose[i], vel[i], acc[i], previous[i], maps[i].points)])
                actions.append(l["plans"][k]["action"])
                steps.append((cycle, i))
            vel[i], acc[i] = boundary_motion(l["minco"][k])
            previous[i] = l["plans"][k]["action"]
        captured = len(l["captures"])
        pose = np.asarray(l["pursuers"])
    dump_rows(
        dest,
        x=np.array(rows, dtype="float32").reshape(-1, FEATURES + EXTRA),
        y=np.array(actions, dtype="float32").reshape(-1, 2),
        step=steps,
    )


def observation(obs, scan, cap, *, include_context=True):
    peer = np.zeros(5)
    if obs.peer_messages:
        msg = obs.peer_messages[0]
        peer = np.r_[(msg.pose - obs.pose) / 10, msg.velocity, 1.0]
    x = bc.features(scan, obs.pose, peer, obs.belief.payload(), obs.cycle, cap, obs.agent_id)
    if not include_context:
        return x
    previous = np.zeros(2) if obs.previous_prefix is None else obs.previous_prefix
    return np.r_[x, context(obs.pose, obs.velocity, obs.acceleration, previous, obs.local_map.points)]


class Clone(bc.ActorCritic):
    def __init__(self, mode):
        super().__init__("xl")
        self.rich = not mode.startswith("raw")
        self.mixture = mode.endswith("gmm")
        if self.rich:
            original = self.trunk[0]
            expanded = nn.Linear(original.in_features + EXTRA, original.out_features)
            with torch.no_grad():
                expanded.weight[:, : original.in_features].copy_(original.weight)
                expanded.weight[:, original.in_features :].zero_()
                expanded.bias.copy_(original.bias)
            self.trunk[0] = expanded
        if self.mixture:
            self.components = nn.Linear(self.actor.in_features, 5 * 5)
            nn.init.normal_(self.components.weight, std=0.005)
            nn.init.zeros_(self.components.bias)

    def policy(self, x):
        z = self.lidar(x[:, :256, None].transpose(1, 2)).flatten(1)
        aux = x[:, 256:] if self.rich else x[:, 256:FEATURES]
        h = self.trunk(torch.cat((z, aux), 1))
        if not self.mixture:
            return bc.SCALE * self.actor(h).tanh(), None
        g = self.components(h).reshape(-1, 5, 5)
        prob, mu, sigma = (
            g[:, :, 0].log_softmax(1),
            bc.SCALE * g[:, :, 1:3].tanh(),
            0.05 + F.softplus(g[:, :, 3:]),
        )
        action = mu[torch.arange(len(x), device=x.device), prob.argmax(1)]
        return action, (prob, mu, sigma)

    def objective(self, x, y):
        action, parameters = self.policy(x)
        if parameters is None:
            return F.smooth_l1_loss(action, y), action
        prob, mu, sigma = parameters
        component = torch.distributions.Normal(mu, sigma).log_prob(y[:, None]).sum(2)
        return -torch.logsumexp(prob + component, dim=1).mean(), action


def arrays(paths):
    xx, yy = [], []
    for path in paths:
        with np.load(path) as f:
            xx.append(f["x"])
            yy.append(f["y"])
    return np.concatenate(xx), np.concatenate(yy)


def query_cases():
    # Sample different training layouts first, with a fixed RNG and no dev cases.
    rng = np.random.default_rng(59)
    layouts = {}
    for c in TRAIN:
        key = c["case"].rsplit("_", 1)[0]
        layouts.setdefault(key, []).append(c)
    keys = rng.choice(sorted(layouts), N_QUERY_CASES, replace=False)
    return [layouts[k][int(rng.integers(len(layouts[k])))] for k in keys]


class QueryStudent(bc.Direct):
    def __init__(self, model, seed):
        super().__init__(model, False)
        self.inputs = {}
        self.rows_labeled = []
        self.labels = []
        self.keys = []
        self.sampled = set()
        self.offsets = np.random.default_rng(seed).integers(1, 6, size=MAX_WINDOWS)

    def act(self, obs, scan, captured):
        self.inputs[obs.agent_id] = observation(obs, scan, captured)
        return super().act(obs, scan, captured)

    def label(self, cycle, observations, controllers, plans):
        window = cycle // 10
        if window in self.sampled or cycle % 10 < self.offsets[window]:
            return
        cap = int(self.inputs[0][FEATURES - 2])
        difficult = cap > 0 or any(not len(o.belief.tracks) for o in observations.values())
        if not difficult and cycle % 10 < 8:
            return
        self.sampled.add(window)
        # Private teacher trees run on this exact student state. Both decisions
        # are computed for labels only; the simulator executes the student's plans.
        teacher_plans = [controllers[i].act(observations[i]) for i in (0, 1)]
        coordinated, _ = coordinate(
            teacher_plans,
            [controllers[i].last_search for i in (0, 1)],
            [observations[i].belief for i in (0, 1)],
        )
        for i, plan in enumerate(coordinated):
            if plan.candidate_id >= 0:
                self.rows_labeled.append(self.inputs[i].copy())
                self.labels.append(plan.action)
                self.keys.append((cycle, i))


def collect(case):
    dest = DIRECT / "corrections" / f"{case['case']}.npz"
    if dest.exists():
        with np.load(dest) as cached:
            assert len(cached["x"]) == len(cached["y"]) == len(cached["step"])
            assert cached["x"].shape[1] == FEATURES + EXTRA and np.isfinite(cached["y"]).all()
        return
    model = bc.ActorCritic("xl")
    model.load_state_dict(
        torch.load(E58 / "direct_waypoint_xl/bc.pt", map_location="cpu", weights_only=True)
    )
    student = QueryStudent(model.eval(), case["seed"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        play_with_opponent(
            case,
            Path(tmp),
            pursuer_structure="local",
            e52_mode="none",
            e52_budget=2048,
            direct_policy=student,
            decision_hook=student.label,
        )
    assert len(student.keys) <= 2 * MAX_WINDOWS
    dump_rows(
        dest,
        x=np.array(student.rows_labeled, dtype="float32").reshape(-1, FEATURES + EXTRA),
        y=np.array(student.labels, dtype="float32").reshape(-1, 2),
        step=student.keys,
    )


def train(mode):
    root = DIRECT / "models" / mode
    if (root / "ready.json").exists():
        return
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(58)
    torch.set_num_threads(1)

    def tensors(cases):
        return arrays(DIRECT / "offline" / f"{c['case']}.npz" for c in cases)

    x, y = tensors(TRAIN)
    vx, vy = tensors(VALID)
    n = 0
    if mode.endswith(("ordinary", "corrected")):
        cx, cy = arrays(DIRECT / "corrections" / f"{c['case']}.npz" for c in query_cases())
        n = len(cx)
        if not n:
            raise RuntimeError("no student labels")
        hold = np.random.default_rng(59).permutation(len(x))
        extra, common = hold[:n], hold[n:]
        if mode.endswith("ordinary"):
            cx, cy = x[extra], y[extra]
        x, y = np.concatenate((x[common], cx)), np.concatenate((y[common], cy))
    if mode == "context_late":
        cx, cy = arrays(sorted((DIRECT / "archive_late").glob("*.npz")))
        n = len(cx)
        if not n:
            raise ValueError("missing archived late-game rows")
        x, y = np.concatenate((x, cx)), np.concatenate((y, cy))
    x, y, vx, vy = [torch.from_numpy(a).float().cuda() for a in (x, y, vx, vy)]
    model = Clone(mode).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
    best = float("inf")
    for epoch in range(100):
        # Every arm gets the same 96 minibatches/epoch. In the 2x2 comparison
        # reserve 16/128 slots per batch for either ordinary or corrected labels.
        model.train()
        total = 0.0
        for ix in torch.randperm(len(x) - n if mode == "context_late" else len(x)).split(128):
            if n:
                k = max(1, len(ix) // 8)
                ix = torch.cat(
                    (torch.randint(len(x) - n, (len(ix) - k,)), torch.randint(len(x) - n, len(x), (k,)))
                )
            loss, _ = model.objective(x[ix], y[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.detach().item() * len(ix)
        model.eval()
        preds = []
        val = 0.0
        with torch.inference_mode():
            for ix in torch.arange(len(vx)).split(256):
                loss, act = model.objective(vx[ix], vy[ix])
                val += loss.item() * len(ix)
                preds.append(act)
            error = (torch.cat(preds) - vy).norm(dim=1)
            no_track = (vx[:, 268] + vx[:, 274]) == 0
            diag = dict(
                mean_m=error.mean().item(),
                no_track_m=error[no_track].mean().item(),
                tracked_m=error[~no_track].mean().item(),
            )
        val /= len(vx)
        if val < best:
            best = val
            bc.checkpoint(model, root / "bc.pt")
        record = dict(
            epoch=epoch + 1,
            train_loss=total / (len(x) - n if mode == "context_late" else len(x)),
            validation_loss=val,
            best=best,
            shared_and_supplement=len(x),
            supplement=n,
            **diag,
        )
        save(root / "progress.json", record)
        with (root / "history.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
    save(root / "ready.json", record)


class Student:
    def __init__(self, model):
        self.model = model

    @torch.inference_mode()
    def act(self, obs, scan, captured):
        x = observation(obs, scan, captured, include_context=self.model.rich)
        delta = self.model.policy(torch.from_numpy(x)[None])[0][0].numpy()
        return LocalPlan(obs.agent_id, obs.pose + delta, delta, 0.0, 0, -1, True, 2.0, True)


def evaluate(task):
    mode, case = task
    dest = DIRECT / "eval" / mode / case["case"] / "result.json"
    if dest.exists():
        return
    model = Clone(mode)
    model.load_state_dict(
        torch.load(DIRECT / "models" / mode / "bc.pt", weights_only=True, map_location="cpu")
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        tr = play_with_opponent(
            case, Path(tmp), pursuer_structure="local", e52_mode="none", direct_policy=Student(model.eval())
        )
    save(dest, summary(tr, case, mode))


@torch.inference_mode()
def validation_report():
    x, y = arrays(DIRECT / "offline" / f"{case['case']}.npz" for case in VALID)
    x = torch.from_numpy(x).cuda()
    groups = {"all": np.ones(len(x), dtype=bool), "no_track": (x[:, 268] + x[:, 274]).cpu().numpy() == 0}
    groups["tracked"] = ~groups["no_track"]
    previous = x[:, FEATURES + 4 : FEATURES + 6].cpu().numpy()
    lengths = np.linalg.norm(previous, axis=1) * np.linalg.norm(y, axis=1)
    groups["teacher_turn_gt45"] = (
        (np.linalg.norm(previous, axis=1) >= 0.1)
        & (np.linalg.norm(y, axis=1) >= 0.1)
        & ((previous * y).sum(1) < np.cos(np.pi / 4) * lengths)
    )

    def error_metrics(prediction):
        error = np.linalg.norm(prediction - y, axis=1)
        return {
            k: dict(
                n=int(mask.sum()),
                mean_m=float(error[mask].mean()),
                within_half_meter=float(np.mean(error[mask] <= 0.5)),
            )
            for k, mask in groups.items()
        }

    result = {"repeat_previous_action": error_metrics(previous)}
    for mode in ("e58_xl", *MODES):
        if mode == "e58_xl":
            model = bc.ActorCritic("xl")
            path = E58 / "direct_waypoint_xl" / "bc.pt"
        else:
            model = Clone(mode)
            path = DIRECT / "models" / mode / "bc.pt"
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.cuda().eval()
        actions = []
        for batch in x.split(128):
            if mode == "e58_xl":
                actions.append(bc.SCALE * model(batch[:, :FEATURES])[0].mean.tanh())
            else:
                actions.append(model.policy(batch)[0])
        result[mode] = error_metrics(torch.cat(actions).cpu().numpy())
    save(DIRECT / "best_checkpoint_validation.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["prepare", "archive", "correct", "train", "eval", "report"])
    p.add_argument("modes", nargs="*", choices=None)
    args = p.parse_args()
    if args.phase == "prepare":
        parallel(extract, TRAIN + VALID)
        save(DIRECT / "offline_ready.json", dict(train_cases=len(TRAIN), validation_cases=len(VALID)))
    elif args.phase == "archive":
        cases = [
            c
            for c in TRAIN
            if (GEOM.parent / "results" / "both_branch" / c["case"] / "trace.json").exists()
        ]
        parallel(archive_late, cases)
        save(
            DIRECT / "late_ready.json",
            dict(
                cases=[c["case"] for c in cases],
                teacher_budget=256,
                start_cycle=40,
                source_arm="both_branch",
            ),
        )
    elif args.phase == "report":
        validation_report()
    elif args.phase == "correct":
        parallel(collect, query_cases())
        save(DIRECT / "corrections_ready.json", dict(cases=[c["case"] for c in query_cases()]))
    elif not args.modes or not set(args.modes) <= set(MODES):
        p.error("specify model names")
    elif args.phase == "train":
        for mode in args.modes:
            train(mode)
    else:
        parallel(evaluate, [(m, c) for c in DEV for m in args.modes])

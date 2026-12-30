"""Same-tree budget checkpoints and outcome-supervised single-agent root choices."""

import argparse
from collections import Counter
from dataclasses import replace
import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import sys

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E058")]

from advanced_network_runs import OUT as ARCHIVE, TRAIN, VALID, get_pairs, utility, value_input
from e59_search import (
    DEV,
    OUT,
    Shortlist,
    evaluate,
    parallel,
    play_search,
    read,
    save,
    summary,
)

DATA = OUT / "decisions"
CHECKPOINTS = (8, 16, 32, 64)


def sample(cases, n):
    rng = np.random.default_rng(59)
    return [cases[i] for i in rng.choice(len(cases), size=n, replace=False)]


SPLITS = {"train": sample(TRAIN, 24), "valid": sample(VALID, 8)}


def signature(trace, end):
    # Includes both vehicles' controls, the realised motion and all observed
    # captures preceding the changed decision, excluding wall-clock telemetry.
    digest = hashlib.sha256()
    for log in trace["logs"][:end]:
        fields = [log[k] for k in ("cycle", "pursuers", "targets", "captures", "plans")]
        digest.update(json.dumps(fields, sort_keys=True).encode())
    return digest.hexdigest()


def identity(row):
    return [row["endpoint"], row["duration"], row["pass_through"]]


def best_other(root, incumbent):
    if incumbent < 0 or incumbent >= len(root):
        return None
    ranked = sorted(
        (j for j, r in enumerate(root) if r["visits"] > 0 and identity(r) != identity(root[incumbent])),
        key=lambda j: (root[j]["visits"], root[j]["value"]),
        reverse=True,
    )
    if not ranked:
        return None
    j = ranked[0]
    # Use visits from this tree only. Eligible when neither root action has
    # a lead greater than 20% of all visits, even if coordination changed it.
    gap = abs(root[j]["visits"] - root[incumbent]["visits"]) / max(1, sum(r["visits"] for r in root))
    return j if gap <= 0.2 else None


class Probe(Shortlist):
    checkpoints = CHECKPOINTS

    def __init__(self, mode, base="set64", at=None, net=None, threshold=None):
        super().__init__(base)
        self.mode = mode
        self.at = at
        self.net = net
        self.threshold = threshold
        self.snapshots = []
        self.alternatives = []
        self.triggered = 0
        self.eligible = 0
        self.acted = None
        if mode in ("switch", "force_switch"):
            self.checkpoints = ()

    def begin(self, controller, obs, captured):
        super().begin(controller, obs, captured)
        controller.search_experiment = self
        self.cycle = obs.cycle
        self.agent = obs.agent_id
        self.cap = captured

    def root_ready(self, root):
        pass

    @torch.inference_mode()
    def checkpoint(self, root, n):
        ordered = sorted(
            enumerate(root.children),
            key=lambda pair: (pair[1].visits, pair[1].total / max(1, pair[1].visits)),
            reverse=True,
        )
        i, a = ordered[0]
        b = ordered[min(1, len(ordered) - 1)][1]
        x = [
            n / 128,
            a.visits / n,
            (a.visits - b.visits) / n,
            a.total / max(1, a.visits) - b.total / max(1, b.visits),
            float(a.prior),
            float(b.prior),
            self.cycle / 80,
            self.cap,
            len(root.obs.belief.particles) / 8,
            len(ordered) / 32,
        ]
        key = [self.cycle, self.agent, n]
        if self.mode == "record":
            self.snapshots.append(dict(at=key, x=x, idx=i))
        if self.mode == "force_cut":
            if key == self.at:
                self.acted = key
                return True
        if self.mode == "margin" and n < 64:
            return x[2] >= 0.4
        if self.mode == "gate" and n < 64:
            score = self.net(torch.tensor(x, dtype=torch.float32)).sigmoid().item()
            return score <= self.threshold
        return False

    @torch.inference_mode()
    def after_coordination(self, cycle, obs, controllers, plans):
        if self.mode not in ("record", "force_switch", "switch"):
            return
        for i in (0, 1):
            root = controllers[i].last_search["root"]
            idx = plans[i].candidate_id
            j = best_other(root, idx)
            if j is None:
                continue
            a, b = [value_input(root, k, self.cap) for k in (idx, j)]
            at = [cycle, i, j]
            self.eligible += 1
            if self.mode == "record":
                self.alternatives.append(
                    dict(at=at, a=a, b=b, incumbent=identity(root[idx]), other=identity(root[j]))
                )
                continue
            if self.mode == "switch":
                diff = (
                    self.net(torch.tensor([b], dtype=torch.float32)).item()
                    - self.net(torch.tensor([a], dtype=torch.float32)).item()
                )
                if diff <= self.threshold:
                    continue
            elif at != self.at:
                continue
            r = root[j]
            end = np.array(r["endpoint"])
            plans[i] = replace(
                plans[i],
                endpoint=end,
                action=end - obs[i].pose,
                candidate_id=j,
                visits=r["visits"],
                value=r["value"],
                duration=r["duration"],
                pass_through=r["pass_through"],
            )
            self.triggered += 1
            self.acted = at
            # Only one vehicle changes at a decision.
            break


def reference(case):
    folder = DATA / "pairs" / case["case"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "reference.json"
    with (folder / "reference.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return read(path)
        driver = Probe("record")
        with TemporaryDirectory(dir=folder) as tmp:
            tr = play_search(case, Path(tmp), "set64", 64, driver)
        rng = np.random.default_rng(case["seed"])
        snaps = driver.snapshots
        full = {(r["at"][0], r["at"][1]): r["idx"] for r in snaps if r["at"][2] == 64}
        for r in snaps:
            c, a, n = r["at"]
            r["disagrees"] = r["idx"] != full[c, a]
        cuts = [r for r in snaps if r["at"][2] < 64 and r["disagrees"]]
        tests = {}
        for kind, items in [("cut", cuts), ("switch", driver.alternatives)]:
            if not items:
                continue
            item = items[int(rng.integers(len(items)))].copy()
            c, a, _ = item["at"]
            item.update(prefix=signature(tr, c), plans=tr["logs"][c]["plans"])
            tests[kind] = item
        result = dict(outcome=outcome_stats(tr), snapshots=snaps, tests=tests)
        save(path, result)
        return result


def outcome_stats(tr):
    from run_1000_cruise import outcome

    return outcome(tr)


def counterfactual(task):
    kind, case = task
    folder = DATA / "pairs" / case["case"]
    path = folder / (kind + ".json")
    if path.exists():
        return
    ref = reference(case)
    item = ref["tests"].get(kind)
    if item is None:
        save(path, dict(eligible=False))
        return
    at = item["at"]
    cycle, i, j = at
    driver = Probe("force_" + kind, at=at)
    with TemporaryDirectory(dir=folder) as tmp:
        tr = play_search(case, Path(tmp), "set64", 64, driver)
    if driver.acted != at or signature(tr, cycle) != item["prefix"]:
        raise RuntimeError(f"prefix mismatch {case['case']} {kind} {at}")
    log = tr["logs"][cycle]
    if kind == "switch":
        if (
            log["plans"][str(1 - i)] != item["plans"][str(1 - i)]
            or log["plans"][str(i)]["endpoint"] != item["other"][0]
        ):
            raise RuntimeError("intervention must change exactly one planned action")
    stats = outcome_stats(tr)
    save(
        path,
        dict(
            eligible=True,
            at=at,
            reference=ref["outcome"],
            alternative=stats,
            delta=utility(stats) - utility(ref["outcome"]),
        ),
    )


class PairHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def examples(kind):
    data = {}
    for split, old_cases in [("train", TRAIN), ("valid", VALID)]:
        previous = []
        current = []
        agreement = []
        for r in get_pairs(old_cases):
            if kind == "switch" and r["kind"] == "alt" and r["changed"]:
                previous.append((r["a"], r["b"], utility(r["alternative"]) - utility(r["reference"])))
            if kind == "cut" and r["kind"] == "cut":
                previous.append((r["x"], utility(r["reference"]) - utility(r["alternative"])))
        if kind == "switch":
            for r in read(ARCHIVE / "historical_value_pairs.json")[split]:
                previous.append((r["a"], r["b"], -r["delta"]))
        for c in SPLITS[split]:
            folder = DATA / "pairs" / c["case"]
            ref = read(folder / "reference.json")
            out = read(folder / (kind + ".json"))
            if kind == "cut":
                agreement.extend((r["x"], int(r["disagrees"])) for r in ref["snapshots"] if r["at"][2] < 64)
            if not out["eligible"]:
                continue
            item = ref["tests"][kind]
            if kind == "switch":
                current.append((item["a"], item["b"], out["delta"]))
            else:
                current.append((item["x"], -out["delta"]))
        data[split] = (previous, current, agreement)
    return data


def fit(kind):
    folder = DATA / kind
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "ready.json").exists():
        return
    ex = examples(kind)
    train, valid = ex["train"], ex["valid"]
    torch.manual_seed(59)
    model = PairHead(25 if kind == "switch" else 10)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)

    def pair_loss(rows):
        if not rows:
            return None
        if kind == "switch":
            a, b, delta = zip(*rows)
            logits = model(torch.tensor(b, dtype=torch.float32)) - model(
                torch.tensor(a, dtype=torch.float32)
            )
            y = (torch.sign(torch.tensor(delta, dtype=torch.float32)) + 1) / 2
        else:
            x, delta = zip(*rows)
            logits = model(torch.tensor(x, dtype=torch.float32))
            y = (torch.tensor(delta) > 0.01).float()
        return F.binary_cross_entropy_with_logits(logits, y)

    # The archived outcomes use the previous opponent. Warm-start, then fit on
    # current-opponent labels; choose the epoch only on disjoint validation maps.
    if kind == "cut" and train[2]:
        x, y = zip(*train[2])
        x = torch.tensor(x, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.float32)
        for _ in range(4):
            for ix in torch.randperm(len(x)).split(256):
                loss = F.binary_cross_entropy_with_logits(model(x[ix]), y[ix])
                opt.zero_grad()
                loss.backward()
                opt.step()
    best = float("inf")
    if not train[1] or not valid[1]:
        raise ValueError(f"no current eligible {kind} pairs, inspect reference records")
    for rows, epochs in [(train[0], 40), (train[1], 80)]:
        for _ in range(epochs):
            loss = pair_loss(rows)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.inference_mode():
                v = pair_loss(valid[1]).item()
            if v < best:
                best = v
                from direct_waypoint_rl import checkpoint

                checkpoint(model, folder / "best.pt")
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True))
    threshold = 0.0
    if kind == "cut":
        # Choose the threshold on validation checkpoint sequences for a mean
        # prefix near 32 visits. No evaluation outcomes enter this calibration.
        groups = []
        for c in SPLITS["valid"]:
            g = {}
            for r in read(DATA / "pairs" / c["case"] / "reference.json")["snapshots"]:
                cycle, agent, n = r["at"]
                if n < 64:
                    g.setdefault((cycle, agent), []).append((n, r["x"]))
            groups.extend(g.values())
        with torch.inference_mode():
            seq = np.array(
                [
                    [model(torch.tensor(x, dtype=torch.float32)).sigmoid().item() for n, x in group]
                    for group in groups
                ]
            )
        means = [
            np.where(
                seq[:, 0] <= t, 8, np.where(seq[:, 1] <= t, 16, np.where(seq[:, 2] <= t, 32, 64))
            ).mean()
            for t in np.linspace(0, 1, 101)
        ]
        threshold = float(np.argmin(np.abs(np.array(means) - 32)) / 100)
    save(
        folder / "ready.json",
        dict(
            train_old=len(train[0]),
            train_current=len(train[1]),
            valid_current=len(valid[1]),
            training_checkpoint_labels=len(train[2]),
            best_validation_bce=best,
            threshold=threshold,
            source_opponent="historical warm-start + learned_hmcts32",
        ),
    )


def eval_policy(task):
    mode, base, case = task
    dest = DATA / "eval" / mode / case["case"] / "result.json"
    if dest.exists():
        return
    if mode == "set16":
        evaluate(("set16", case))
        return
    kind = "switch" if mode == "switch" else "cut"
    net = None
    threshold = None
    if mode != "margin":
        folder = DATA / kind
        net = PairHead(25 if kind == "switch" else 10)
        net.load_state_dict(torch.load(folder / "best.pt", weights_only=True))
        net.eval()
        threshold = read(folder / "ready.json")["threshold"]
    driver = Probe(mode, base, net=net, threshold=threshold)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        tr = play_search(case, Path(tmp), base, 32 if mode == "switch" else 64, driver)
    row = summary(tr, case, mode)
    save(
        dest,
        dict(
            row,
            base=base,
            root_eligible=driver.eligible,
            switches=driver.triggered,
            exit_counts=dict(Counter(row["simulations"])),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["pairs", "fit", "eval"])
    p.add_argument("kind", choices=["cut", "switch"])
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.phase == "pairs":
        # Alternating layouts means both sides reuse already-computed references.
        cases = sum(SPLITS.values(), [])
        if args.kind == "switch":
            cases = cases[::-1]
        parallel(counterfactual, [(args.kind, c) for c in cases])
    elif args.phase == "fit":
        fit(args.kind)
    elif args.kind == "cut":
        parallel(eval_policy, [(m, "set64", c) for c in DEV for m in ("set16", "margin", "gate")])
    else:
        winner = read(OUT / "search" / "selection.json")["winner"]
        parallel(eval_policy, [("switch", winner, c) for c in DEV])

"""Stronger demonstration loss during online PPO. Match E58, retain learning curves."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F
import sys

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E058")]

import direct_waypoint_rl as bc
from advanced_network_runs import TRAIN
from e59_search import DEV, E58, OUT, parallel, play_with_opponent, save, summary

ROOT = OUT / "imitation" / "transformer_xl_ppo_bc05"
SOURCE = E58 / "direct_waypoint_transformer_xl"
SNAPSHOTS = (8, 16, 32)


def init_worker():
    torch.set_num_threads(1)
    bc.OUT = ROOT


def rollout(task):
    return bc.episode(task, return_training_metrics=True)


def require_transformer():
    if bc.CAPACITY != "transformer_xl":
        raise ValueError("set E58_WAYPOINT_CAPACITY=transformer_xl")


def train():
    require_transformer()
    if (ROOT / "ready.json").exists():
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(58)
    torch.set_num_threads(1)
    bc.OUT = SOURCE
    model = bc.weights(SOURCE / "bc.pt").cuda()
    dx, dy = bc.demonstrations(TRAIN, "cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=0.00005)
    rng = np.random.default_rng(58)
    start = 0
    resume = ROOT / "resume.pt"
    if resume.exists():
        last = torch.load(resume, weights_only=False, map_location="cpu")
        model.load_state_dict(last["model"])
        opt.load_state_dict(last["opt"])
        torch.set_rng_state(last["cpu_rng"])
        torch.cuda.set_rng_state(last["gpu_rng"])
        rng.bit_generator.state = last["case_rng"]
        start = last["update"]
    bc.checkpoint(model, ROOT / "ppo.pt")
    with ProcessPoolExecutor(
        min(12, len(os.sched_getaffinity(0))), mp_context=get_context("spawn"), initializer=init_worker
    ) as pool:
        for it in range(start, 32):
            tasks = [
                ("ppo", it, i, TRAIN[j]) for i, j in enumerate(rng.choice(len(TRAIN), 12, replace=False))
            ]
            batches, episodes = zip(*pool.map(rollout, tasks))
            x, u, lp, adv, ret = [
                torch.tensor(np.concatenate(z), device="cuda", dtype=torch.float32) for z in zip(*batches)
            ]
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            sums = torch.zeros(4, device="cuda")
            seen = 0
            for _ in range(4):
                for ix in torch.randperm(len(x)).split(128):
                    dist, v = model(x[ix])
                    ratio = (dist.log_prob(u[ix]).sum(1) - lp[ix]).exp()
                    pg = -torch.minimum(ratio * adv[ix], ratio.clamp(0.8, 1.2) * adv[ix]).mean()
                    vloss = F.mse_loss(v, ret[ix])
                    j = torch.randint(len(dx), (len(ix),))
                    il = F.smooth_l1_loss(bc.SCALE * model(dx[j])[0].mean.tanh(), dy[j])
                    entropy = dist.entropy().sum(1).mean()
                    loss = pg + 0.5 * vloss + 0.5 * il - 0.005 * entropy
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()
                    sums += torch.stack((pg, vloss, il, entropy)).detach() * len(ix)
                    seen += len(ix)
            bc.checkpoint(model, ROOT / "ppo.pt")
            epoch = it + 1
            if epoch in SNAPSHOTS:
                bc.checkpoint(model, ROOT / f"update_{epoch}.pt")
            record = dict(
                update=epoch,
                training_episodes=12 * epoch,
                first=sum(r["captures"] >= 1 for r in episodes),
                double=sum(r["captures"] == 2 for r in episodes),
                reward=float(np.mean([r["total_reward"] for r in episodes])),
                demonstration_weight=0.5,
                **dict(
                    zip(("policy_loss", "value_loss", "imitation_loss", "entropy"), (sums / seen).tolist())
                ),
            )
            save(ROOT / "history" / f"{epoch:02}.json", record)
            tmp = resume.with_suffix(".tmp")
            torch.save(
                dict(
                    update=epoch,
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    cpu_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(),
                    case_rng=rng.bit_generator.state,
                ),
                tmp,
            )
            tmp.replace(resume)
            save(ROOT / "progress.json", record)
    save(ROOT / "ready.json", True)


def evaluate(task):
    epoch, case = task
    dest = ROOT / "eval" / str(epoch) / case["case"] / "result.json"
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    student = bc.Direct(bc.weights(ROOT / f"update_{epoch}.pt"), False)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        tr = play_with_opponent(
            case, Path(tmp), pursuer_structure="local", e52_mode="none", direct_policy=student
        )
    save(dest, summary(tr, case, f"ppo_bc05_{epoch}"))


if __name__ == "__main__":
    require_transformer()
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["train", "eval"])
    parser.add_argument("--epoch", type=int, choices=SNAPSHOTS)
    args = parser.parse_args()
    if args.phase == "train":
        train()
    else:
        if args.epoch is None:
            parser.error("--epoch required")
        # Two starts per development map for the intermediate learning curve.
        cases = DEV if args.epoch == 32 else [c for c in DEV if int(c["case"][-3:]) < 2]
        parallel(evaluate, [(args.epoch, c) for c in cases])

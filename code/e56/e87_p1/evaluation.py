"""Explicit, single-episode entry for future P1 comparisons.

No experiment runs at import. Use process isolation, one episode at a time in
each process. The original body simulator is kept unchanged for paired replay.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from types import SimpleNamespace
from typing import Callable
from unittest.mock import patch

import numpy as np

from e87_p1.api import Command, Policy, local_view

PROTOCOL = 'P1-local-disc-common-v1'
_LOCK = Lock()


@dataclass(frozen=True)
class Method:
    name: str
    revision: str
    factory: Callable[[int, int], Policy] | None
    # Use an explicit artifact digest for learned methods. Deterministic
    # reference laws have no checkpoint and are never replicated as seeds.
    weights: str | None = None
    deterministic_law: bool = False
    single_checkpoint: bool = False

    def __post_init__(self):
        if not re.fullmatch('[a-zA-Z0-9_-]+', self.name) or not self.revision.strip():
            raise ValueError('missing method identity')
        if self.name == 'B2-common':
            if self.factory is not None or self.weights or self.deterministic_law or self.single_checkpoint:
                raise ValueError('B2 loads the frozen checkpoint for the specified seed')
        elif not callable(self.factory):
            raise TypeError('an explicit policy factory is required')
        elif self.deterministic_law:
            if self.weights is not None or self.single_checkpoint:
                raise ValueError('fixed laws must be weight-free')
        elif not re.fullmatch('[0-9a-f]{64}', self.weights or ''):
            raise ValueError('learned methods require an artifact SHA-256')


def fingerprint(checkpoint):
    return sha256(Path(checkpoint).read_bytes()).hexdigest()


def _cars(sim, method, seed):
    from solvers.e50_distributed_runtime import LocalPlan

    # Inherit only the sensor/command lifecycle. The publisher in E87 B2 sends
    # state and local capture bits, never the internal goal or a target track.
    original = sim.Pursuer
    policies = []
    if method.factory is not None:
        policies = [method.factory(i, seed) for i in (0, 1)]
        if policies[0] is policies[1] or not all(callable(getattr(p, 'propose', None)) for p in policies):
            raise ValueError('need independent local policy instances')

    class Car(original):
        def __init__(self, i, case, net):
            if not policies:
                super().__init__(i, case, net)
                return
            self.i = i
            self.tracker = sim.CameraGimbalTracker(
                1, fov_deg=60., gimbal_limit_deg=90., sweep_rate_deg_s=960.,
                max_range=20., seed=case['seed']+i)
            self.local_map = sim.LidarPlanningMap(max_age=2., max_points=512,
                                                  inflation=.05, max_boxes=24, merge_distance=.25)
            self.belief = sim.TargetBelief(i)
            self.heading = 0.
            self.previous = None
            self.planner = SimpleNamespace(goal=None)

        def propose(self, obs, detections):
            started = perf_counter()
            if policies:
                cmd = policies[self.i].propose(local_view(obs, detections))
                if not isinstance(cmd, Command):
                    raise TypeError('expected Command')
                self.planner.goal = cmd.endpoint.copy()
                plan = LocalPlan(self.i, cmd.endpoint, cmd.endpoint-obs.pose, 0., 0, -1,
                                 duration=cmd.duration, pass_through=cmd.through)
            else:
                self.planner.driver.current_captured = len(obs.belief.captured)
                plans, _ = self.planner({self.i:obs}, {self.i:self.controller}, None)
                plan = plans[self.i]
            elapsed = perf_counter()-started
            # No extra B2-only backup menu. All methods receive the same
            # short-step, sidestep and braking alternatives in local_proposal.
            boxes = np.repeat(obs.local_map.points[:, :, None], 2, axis=2)
            track, info = sim.local_proposal(
                np.stack((obs.pose, obs.velocity, obs.acceleration)),
                sim.Request(plan.endpoint, plan.duration, plan.pass_through),
                sim.SPEED[2+self.i], plan.endpoint, boxes,
                sim.neighbours(detections, obs.peer_messages, obs.timestamp, obs.belief.tracks.values()))
            info.update(camera=list(obs.camera_visible_ids), detections=len(detections),
                        requested=plan.endpoint.tolist(), through=bool(plan.pass_through),
                        duration=float(plan.duration), policy_ms=elapsed*1000,
                        total_ms=(perf_counter()-started)*1000)
            return plan, track, info

    return Car


def evaluate_case(method: Method, case_name: str, seed: int, output: Path):
    """Explicit future entry point. No default method, sweep, training or CLI."""
    if seed not in (771, 772, 773) or ((method.deterministic_law or method.single_checkpoint) and seed!=771):
        raise ValueError('use one fixed evaluation per start for a fixed law or checkpoint')
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError('parallelism requires independent processes')
    try:
        import e87_body as sim
        from e87_body_replay import load_run
        case = {c['case']:c for c in sim.development_cases()}[case_name]
        directory = Path(output)/PROTOCOL/method.name
        destination = directory/f'{seed}_{case_name}'
        if destination.exists():
            raise FileExistsError(destination)
        car = _cars(sim, method, seed)
        load = sim.actor if method.factory is None else lambda _: (None, method.weights)
        with patch.object(sim, 'actor', load), patch.object(sim, 'Pursuer', car), sim.enable('cpu'):
            summary, logs, arrays = sim.play(case, seed, 80)
        n = summary['cycles']
        if (n!=80 and len(summary['events'])!=2) or summary['link']['bytes_sent']!=710*n:
            raise ValueError('unexpected evaluation termination or communication')
        summary.update(protocol=PROTOCOL, arm=method.name, revision=method.revision,
                       deterministic_law=method.deterministic_law, single_checkpoint=method.single_checkpoint,
                       layout=case['layout'],
                       interface_sha256=fingerprint(__file__),
                       safety='B2-disc-0.30-v2 without private backup menus')
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as tmp:
            path = Path(tmp)/'episode'
            path.mkdir()
            np.savez_compressed(path/'motion.npz', **arrays)
            (path/'run.json').write_text(json.dumps(dict(summary=summary, logs=logs), allow_nan=False))
            load_run(path)
            path.rename(destination)
        return summary
    finally:
        _LOCK.release()

"""E87 P1-2 local policies. The replay rows keep the parallel3 training schema."""
from types import SimpleNamespace

import numpy as np
import torch

from e87_p1 import rmappo
from e87_p1.api import Command
from e87_p1.dacoop import adapter as dac
from e87_p1.planar.bridge import command, peer_estimate
from e87_p1_search import bounded_direction
from e87_body import neighbours
from e87_body_motion import Request, SPEED, local_proposal

DOMAIN = 9.
MEMORY_SECONDS = 2.5
PREDICT_SECONDS = 1.
PPO_ARMS = ('A1B', 'A2B', 'A1C', 'A2C')
DAC_ARMS = ('A3M', 'A4M', 'A3E')


def boundary_features(view):
    """Keep each real return when closer than the planning boundary."""
    x = rmappo.features(view)
    rays = np.column_stack((np.cos(view.scan_angles), np.sin(view.scan_angles)))
    slack = np.maximum(0., DOMAIN - np.sign(rays) * view.position)
    limits = np.divide(slack, np.abs(rays), out=np.full_like(rays, np.inf),
                       where=np.abs(rays) > 1e-12)
    x[:256] = np.minimum(view.scan_ranges, limits.min(axis=1)) / 10.
    return x


def _slower(view, desired):
    # Clip the requested endpoint per axis first to retain tangential motion.
    # This is only a proposal. The rollout through the stop is checked below.
    anchor = command(view, np.zeros(2))
    centre = anchor.endpoint
    projected = np.clip(desired, (-DOMAIN - centre) * 15/16, (DOMAIN - centre) * 15/16)
    if not np.array_equal(projected, desired):
        yield command(view, projected)
    yield command(view, .5 * projected)
    yield anchor
    # A moving car can still drift out of bounds when terminal speed is zero.
    # Request early deceleration by moving the rest point nearer to the car.
    yield Command(view.position + .65 * view.velocity + .12 * view.acceleration)


def feasible_command(view, desired):
    """Return the first locally reservable command and its mapping status.

    The public executor always checks again. If no velocity in this small menu
    passes, leave its usual avoidance and previous-stop fallback untouched.
    """
    original = command(view, desired)
    start = np.stack((view.position, view.velocity, view.acceleration))
    boxes = np.repeat(view.points[:, :, None], 2, axis=2)
    messages = () if view.peer is None else (
        SimpleNamespace(timestamp=view.peer.time, pose=view.peer.position, velocity=view.peer.velocity),)
    tracks = (SimpleNamespace(timestamp=t.time, position=t.position, velocity=t.velocity)
              for t in view.targets)
    near = neighbours(view.detections, messages, view.time, tracks)

    # local_proposal consumes backups lazily and stops on the first success.
    # Keep its exact dynamics, obstacle, braking and vehicle hypotheses.
    selected = original

    def backups():
        nonlocal selected
        for selected in _slower(view, desired):
            yield Request(selected.endpoint, selected.duration, selected.through)

    request = Request(original.endpoint, original.duration, original.through)
    _, info = local_proposal(start, request, SPEED[2 + view.agent_id],
                             original.endpoint, boxes, near, backups())
    if info['choice'] == 'search':
        return selected, 'mapped'
    if info['choice'] == 'policy':
        return original, 'direct'
    return original, 'fallback'


def memory_field(view):
    """Use the existing per-car belief with its original sensor timestamps."""
    options = []
    for t in view.targets:
        age = view.time - t.time
        if t.id in view.captured or not .100001 < age <= MEMORY_SECONDS:
            continue
        point = np.clip(t.position + min(age, PREDICT_SECONDS) * t.velocity, -DOMAIN, DOMAIN)
        delta = point - view.position
        distance = np.linalg.norm(delta)
        if distance > 1e-8:
            options.append((distance, t.id, delta))
    if not options:
        return None
    target = min(options, key=lambda candidate: candidate[:2])[2]
    peer = peer_estimate(view)
    peer_delta = None if peer is None else (peer[0] - view.position) * dac.MM_PER_METRE
    obstacle = None
    if len(view.points):
        rel = view.points - view.position
        obstacle = rel[np.linalg.norm(rel, axis=1).argmin()] * dac.MM_PER_METRE
    return dac.FieldInput(target * dac.MM_PER_METRE, obstacle, peer_delta, view.heading)


class Policy:
    """One actor state per local car. Negative epsilon selects evaluation."""
    def __init__(self, arm, actor, seed, epsilon):
        if arm not in PPO_ARMS + DAC_ARMS:
            raise ValueError(arm)
        self.arm, self.actor, self.epsilon = arm, actor, epsilon
        self.rng = np.random.default_rng(seed)
        self.state = torch.zeros(1, 1, 64)
        self.buf = []
        self.counts = dict(direct=0, mapped=0, fallback=0, fresh=0, memory=0, search=0)

    @torch.inference_mode()
    def propose(self, v):
        if v.time != len(self.buf):
            raise ValueError('expected consecutive observations starting at zero')
        speed = SPEED[2 + v.agent_id]
        if self.arm in PPO_ARMS:
            x = boundary_features(v)
            mask = torch.tensor([[float(v.time > 0)]])
            action, lp, self.state = self.actor(x[None], self.state, mask,
                                                deterministic=self.epsilon < 0)
            raw = action[0].cpu().numpy()
            # PPO evaluates this Gaussian sample before tanh and safety mapping.
            self.buf.append(np.r_[x, raw, lp.item()].astype(np.float32))
            desired = speed * np.tanh(raw)
            if self.arm.endswith('B'):
                return command(v, desired)
            result, status = feasible_command(v, desired)
            self.counts[status] += 1
            return result

        field = dac.local_field(v)
        if field is not None:
            self.counts['fresh'] += 1
        elif self.arm.endswith('M'):
            field = memory_field(v)
            if field is not None:
                self.counts['memory'] += 1
        if field is None:
            self.counts['search'] += 1
            self.buf.append(np.r_[np.zeros(9), -1].astype(np.float32))
            return command(v, speed * bounded_direction(v))
        x = dac.encode(field)
        if self.rng.random() < self.epsilon:
            action = int(self.rng.integers(24))
        else:
            action = int(self.actor(torch.from_numpy(x[None]))[0].argmax())
        self.buf.append(np.r_[x, action].astype(np.float32))
        u = dac.direction(field, action)
        return command(v, speed * u / np.linalg.norm(u))

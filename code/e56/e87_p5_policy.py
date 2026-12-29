"""P5 fixed-budget local policies for use as e87_body.Pursuer.

All arms use the frozen B2 planner, P4 request order, S9 hard checks and
stop fallback. Peer ablations affect only the ranker's explicit peer inputs
and derived coverage/F2. The original B2 goal and vehicle gaps stay intact.
"""
from dataclasses import replace
from functools import partial
from time import perf_counter

import numpy as np
import torch

import e87_p4_safety as safety
from e87_p4_value import FORMAT, Ranker, load_ranker

ARMS = ('F2', 'F2fix', 'V1', 'V1fix', 'V1mask', 'V1shuffle',
        'V2', 'V2fix', 'V2mask', 'V2shuffle')
V1_MODEL = safety.sim.BODY / 'parallel4/value/fit/model.pt'


def _load_v2(checkpoint):
    """Enforce the P4 inference contract independently of training provenance."""
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if (saved.get('format') != FORMAT
            or tuple(saved.get('feature_names', ())) != safety.FEATURE_NAMES):
        raise ValueError('incompatible V2 ranking format or feature order')
    with torch.random.fork_rng(devices=[]):
        net = Ranker()
    net.load_state_dict(saved['net'], strict=True)
    if (not all(torch.isfinite(v).all() for v in net.state_dict().values())
            or (net.std <= 0).any()):
        raise ValueError('invalid V2 weights or normalization')
    return net.eval().requires_grad_(False)


def build(arm, checkpoint=None):
    """Return factory(i, case, net). V1 defaults to P4. V2 requires a checkpoint."""
    if arm not in ARMS:
        raise ValueError(f'unknown P5 policy {arm}')
    if arm.startswith('V2'):
        if checkpoint is None:
            raise ValueError('V2 needs a ranker checkpoint')
        ranker = _load_v2(checkpoint)
    elif arm.startswith('V1'):
        ranker = load_ranker(V1_MODEL if checkpoint is None else checkpoint)
    else:
        ranker = None
    return partial(PolicyCar, arm=arm, ranker=ranker)


def _enumerate(o, detections, primary, goal, menu, fixed, ranking_obs):
    # Keep the two intervention points local. No process-wide patches of P4.
    start = np.stack((o.pose, o.velocity, o.acceleration))
    speed = safety.SPEED[o.agent_id + 2]
    near = safety.sim.neighbours(detections, o.peer_messages, o.timestamp, o.belief.tracks.values())
    boxes = safety.measured_edges(o)
    velocity = np.linalg.norm(start[1])
    requested = .05 if fixed else min(.05, .01 + .09*velocity**2/(2*safety.ACCEL))
    margin = float(np.clip(safety.static_gap(start[:1], boxes) - 1e-7, safety.BUFFER, requested))
    context = safety._context(ranking_obs)
    rows, candidates = [], []
    rejected = dict(static=0, vehicles=0, dynamics=0)
    requests = safety._requests(start, primary, speed, goal, menu)
    for index, (label, request) in enumerate(requests):
        row = dict(index=index, label=label, endpoint=request.endpoint.tolist(),
                   duration=float(request.duration), through=bool(request.through),
                   reason=None, score=None)
        rows.append(row)
        motion = safety._check(start, speed, request, boxes, near, margin, velocity, row)
        if motion is None:
            rejected[row['reason']] += 1
            continue
        candidates.append(safety._rank('F2', ranking_obs, goal, boxes, context,
                                       margin, request, row, motion))
    info = dict(margin=margin, rejected=rejected, candidates=rows,
                first_feasible_index=candidates[0].index if candidates else -1,
                goal=goal.tolist(), requested=primary.endpoint.tolist(),
                camera=list(o.camera_visible_ids), detections=len(detections))
    return tuple(candidates), info


class PolicyCar(safety.SafetyCar):
    def __init__(self, i, case, net, *, arm, ranker):
        super().__init__(i, case, net, arm='F2')
        self.arm = arm
        self.ranker = ranker
        self._history = []
        self._shuffle = np.random.default_rng([875, case['seed'], i])

    def _ranking_obs(self, o):
        if self.arm.endswith('mask'):
            return replace(o, peer_messages=()), None
        if not self.arm.endswith('shuffle') or not o.peer_messages:
            return o, None
        # One causal donor per decision, shared by the entire candidate menu.
        # Exchange pose and velocity together and retain the current packet age.
        msg = o.peer_messages[-1]
        donor = self._history[self._shuffle.integers(len(self._history))] if self._history else None
        self._history.append(msg)
        if donor is None:
            return replace(o, peer_messages=()), None
        shuffled = replace(msg, pose=donor.pose, velocity=donor.velocity)
        return replace(o, peer_messages=(shuffled,)), float(donor.timestamp)

    @torch.inference_mode()
    def propose(self, o, detections):
        t = perf_counter()
        self.planner.driver.current_captured = len(o.belief.captured)
        plans, _ = self.planner({self.i: o}, {self.i: self.controller}, None)
        plan = plans[self.i]
        primary = safety.Request(plan.endpoint, plan.duration, plan.pass_through)
        menu = safety.sim.backups(plan, self.planner, self.controller, o)
        ranking_obs, donor = self._ranking_obs(o)
        self.candidates, self._audit = _enumerate(
            o, detections, primary, self.planner.goal, menu, self.arm.endswith('fix'), ranking_obs)
        self._audit['arm'] = self.arm
        if self.arm.endswith('shuffle'):
            self._audit['shuffle_source_timestamp'] = donor
        # Same batching and first-maximum tie break as P4 ValueCar.
        if self.ranker is not None and self.candidates:
            x = np.stack([c.features for c in self.candidates])
            scores = self.ranker(torch.from_numpy(x)).tolist()
            if not np.isfinite(scores).all():
                raise ValueError('nonfinite learned scores')
            self.candidates = tuple(replace(c, score=s) for c, s in zip(self.candidates, scores))
            for c in self.candidates:
                self._audit['candidates'][c.index]['score'] = c.score
        best = max(self.candidates, key=lambda c: c.score, default=None)
        motion, info = self.select(best.index if best is not None else -1)
        info['total_ms'] = (perf_counter() - t)*1000
        return plan, motion, info

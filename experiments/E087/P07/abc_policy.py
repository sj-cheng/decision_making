"""E87 P07 A–C. Install one policy for a simulator rollout in the current worker."""
from contextlib import contextmanager, ExitStack
from dataclasses import replace
from functools import partial
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import e87_p6_policy as p6

p5 = p6.p5
safety = p5.safety
MASK = [*range(30, 39), 40]


def _floor_menu(o, detections, primary, goal, menu, fixed, ranking_obs, *, floor):
    """P5 enumeration with a floor on the request, before start-gap clipping."""
    if fixed or ranking_obs is not o:
        raise ValueError('clearance arms require dynamic margin and full observation')
    start = np.stack((o.pose, o.velocity, o.acceleration))
    speed = safety.SPEED[o.agent_id + 2]
    near = safety.sim.neighbours(detections, o.peer_messages, o.timestamp, o.belief.tracks.values())
    boxes = safety.measured_edges(o)
    velocity = np.linalg.norm(start[1])
    dynamic = min(.05, .01 + .09 * velocity**2 / (2 * safety.ACCEL))
    requested = max(floor, dynamic)
    margin = float(np.clip(safety.static_gap(start[:1], boxes) - 1e-7, safety.BUFFER, requested))
    context = safety._context(o)
    rows, candidates = [], []
    rejected = dict(static=0, vehicles=0, dynamics=0)
    for index, (label, request) in enumerate(safety._requests(start, primary, speed, goal, menu)):
        row = dict(index=index, label=label, endpoint=request.endpoint.tolist(),
                   duration=float(request.duration), through=bool(request.through),
                   reason=None, score=None)
        rows.append(row)
        motion = safety._check(start, speed, request, boxes, near, margin, velocity, row)
        if motion is None:
            rejected[row['reason']] += 1
        else:
            candidates.append(safety._rank('F2', o, goal, boxes, context, margin, request, row, motion))
    info = dict(margin=margin, dynamic_margin=float(dynamic), requested_margin=float(requested),
                rejected=rejected, candidates=rows,
                first_feasible_index=candidates[0].index if candidates else -1,
                goal=goal.tolist(), requested=primary.endpoint.tolist(),
                camera=list(o.camera_visible_ids), detections=len(detections))
    return tuple(candidates), info


class FeedbackCar(p6.PolicyCar):
    """Compare on the same feasible menu. Each fresh car has its own one-shot flag."""
    def __init__(self, i, case, net, *, arm, v2, v3):
        super().__init__(i, case, net, arm=arm['name'], ranker=v2)
        self.v3 = v3
        self.target = i == arm['car']
        self.continuous = arm['duration'] == 'all'
        self.seen_difference = False

    @torch.inference_mode()
    def propose(self, o, detections):
        start = perf_counter()
        plan, _, v2_info = super().propose(o, detections)
        i2 = v2_info['selected_index']
        i3 = -1
        changed = False
        if self.candidates:
            x = torch.from_numpy(np.stack([c.features for c in self.candidates]))
            scores = self.v3(x).tolist()
            if not np.isfinite(scores).all():
                raise ValueError('nonfinite V3 scores')
            v3_menu = tuple(replace(c, score=s) for c, s in zip(self.candidates, scores))
            best = max(v3_menu, key=lambda c: c.score)
            i3 = best.index
            for c, other in zip(self.candidates, v3_menu):
                self._audit['candidates'][c.index].update(v2_score=c.score, v3_score=other.score)
                if c.index == i2:
                    changed = not np.array_equal(c.motion[:safety.HZ+1], best.motion[:safety.HZ+1])
        different = i2 != i3
        first = different and not self.seen_difference
        self.seen_difference |= different
        use_v3 = self.target and (self.continuous or first) and i3 >= 0
        if use_v3:
            self.candidates = v3_menu
            for c in self.candidates:
                self._audit['candidates'][c.index]['score'] = c.score
        # The candidate prefix comparison precedes the joint simulator veto.
        self._audit.update(v2_index=i2, v3_index=i3, disagreement=different,
                           first_disagreement=first, used_v3=use_v3,
                           substituted=use_v3 and different, prefix_changed=changed)
        motion, info = self.select(i3 if use_v3 else i2)
        info['total_ms'] = (perf_counter() - start) * 1000
        return plan, motion, info


@contextmanager
def installed(sim, arm, v2_path, v3_path, peer_path):
    """Use inside the normal P4 evaluation harness, with its usual speed.fast()."""
    line, policy = arm['line'], arm['policy']
    with ExitStack() as stack:
        if line == 'clearance':
            floor = arm['static_floor_mm']
            if (floor not in (20, 30) or arm['static_cap_mm'] != 50
                    or policy not in ('V2', 'F2', 'F2spread')):
                raise ValueError(arm)
            ranker = p5._load_v2(v2_path) if policy == 'V2' else (
                p6.spread if policy == 'F2spread' else None)
            factory = partial(p6.PolicyCar, arm=arm['name'], ranker=ranker)
            stack.enter_context(patch.object(p5, '_enumerate', partial(_floor_menu, floor=floor / 1000)))
        elif line == 'peer':
            if policy != 'V2' or arm['mask_indices'] != MASK or arm['refit'] != 'P05':
                raise ValueError(arm)
            model = p5._load_v2(peer_path)
            if (model.mean[MASK] != 0).any() or (model.std[MASK] != 1).any():
                raise ValueError('peer checkpoint was not fit with masked features')
            factory = partial(p6.PolicyCar, arm=arm['name'], ranker=partial(p6.masked, model))
        elif line == 'feedback':
            if (policy != 'V2' or arm['diagnostic_substitution'] != 'V3' or arm['car'] not in (0, 1)
                    or arm['duration'] not in ('first_disagreement', 'all')):
                raise ValueError(arm)
            factory = partial(FeedbackCar, arm=arm, v2=p5._load_v2(v2_path), v3=p5._load_v2(v3_path))
        else:
            raise ValueError(arm)
        stack.enter_context(patch.object(sim, 'Pursuer', factory))
        yield

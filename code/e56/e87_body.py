"""Single-case E87 B2 development replay with four physical disc footprints."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from e87_maps import ROOT, E86, e  # Installs the existing repository import paths.
from advanced_network_runs import StudentEvader
from e49_rules import create_environment
from e85_eval import RoutePlanner
from e86_accel import enable
from e86_fit import build
from e87_link import Experiment
from e87_body_motion import (
    ACCEL, BUFFER, HZ, NAMES, SPEED, Request, clearance, hold, local_proposal,
    remainder, simulator_veto, verify, veto_conflicts,
)
from solvers.disc_geometry import RADIUS, pair_gap, static_clear
from solvers.e50_camera import CameraGimbalTracker
from solvers.e50_distributed_runtime import AgentObservation
from solvers.e50_lidar_map import LidarPlanningMap, lidar_target_visibility, raycast_scan
from solvers.e52_belief import TargetBelief
from solvers.e52_hmcts import HierarchicalMCTS

BODY = ROOT.parent / 'body_r030'
RAYS = 256


def load_world(case):
    world = json.loads(Path(case['path']).read_text())
    boxes = np.asarray(world['map'], dtype=float).reshape(-1, 2, 2)
    if e.b.map_key(boxes) != case['map_hash']:
        raise ValueError('map hash mismatch')
    state = np.asarray(world['worlds'][0]['initial'], float).reshape(-1, 1)
    if state.shape != (53, 1) or not np.all(state[9:13] == 1):
        raise ValueError('expected the original four active cars')
    state[8] = 0.
    tracks = [hold(p) for p in state[:8].reshape(4, 2)]
    verify(tracks, boxes)
    return boxes, state, tracks


def development_cases():
    folder = ROOT / 'development'
    return [dict(c, path=str(folder / 'worlds' / (c['case']+'.json')))
            for c in json.loads((folder/'cases.json').read_text())]


def actor(seed):
    path = BODY / 'models' / f'{seed}.pt'
    if not path.is_file():
        path = E86 / 'A4' / f'{seed}.pt'
    net = build('A4')
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['net'])
    return net.eval(), hashlib.sha256(path.read_bytes()).hexdigest()


class DiscEvader(StudentEvader):
    """Keep the learned 32-simulation opponent, filter its joint expansions."""
    def _path_safe(self, points):
        return np.abs(points).max() <= 9. and static_clear(points, self.public.boxes, BUFFER)

    def _candidates(self, node):
        valid = []
        for row in super()._candidates(node):
            paths = [t['positions'][:51] if t is not None else node.evaders[i:i+1]
                     for i, t in enumerate(row[2:4])]
            if pair_gap(*paths) >= BUFFER:
                valid.append(row)
        return valid


def sensed_cars(i, poses, boxes):
    """The simulator reports centres only for first returns on unobstructed rays."""
    others = np.delete(poses, i, axis=0)
    visible = lidar_target_visibility(poses[i:i+1], others, boxes, num_rays=RAYS,
                                      target_radius=RADIUS, max_range=10.)[0]
    return others[visible]


def neighbours(centres, messages=(), now=0., camera_tracks=()):
    # Keep static LiDAR returns as a hypothesis even if a target is moving.
    # Use only fresh local camera tracks, never a simulator target velocity.
    predictions = [(p, np.zeros(2)) for p in centres]
    for track in camera_tracks:
        age = now - track.timestamp
        if 0. <= age <= .100001:
            predictions.append((track.position + age * track.velocity, track.velocity))
    for msg in messages:
        age = now - msg.timestamp
        estimate = msg.pose + age * msg.velocity
        if len(centres):
            error = np.linalg.norm(centres - estimate, axis=1)
            k = int(error.argmin())
            if error[k] <= .5 * ACCEL * age**2 + .01:
                predictions[k] = (centres[k], msg.velocity)
                continue
        predictions.append((estimate, msg.velocity))
    return predictions


def backups(plan, planner, controller, obs):
    # Reuse the same B2 score on the controller's remaining local menu.
    rows = controller.last_search['root']
    features = planner.menus.get(obs.agent_id)
    if features is None:
        return
    delta = planner.goal - obs.pose
    cost = (np.linalg.norm(features[:, 44:46] - delta, axis=1)
            + .25 * np.linalg.norm(features[:, :2] - delta, axis=1))
    for j in np.argsort(cost, kind='stable'):
        if j != plan.candidate_id:
            row = rows[j]
            yield Request(np.asarray(row['endpoint']), row['duration'], row['pass_through'])


class Pursuer:
    def __init__(self, i, case, net):
        self.i = i
        self.planner = RoutePlanner(case, 'B1', net)
        # The B2 observation already contains its scan. Discard the legacy
        # copy of the world used to synthesize scans for older planner variants.
        self.planner.sensor_boxes = None
        self.controller = HierarchicalMCTS(
            high_simulations=16, max_candidates=8, depth=8, time_budget_ms=None,
            duration=2., max_acceleration=ACCEL, max_speed=SPEED[i+2],
            nae_strategy='budget_leaf_residual')
        self.tracker = CameraGimbalTracker(1, fov_deg=60., gimbal_limit_deg=90.,
                                           sweep_rate_deg_s=960., max_range=20., seed=case['seed']+i)
        self.local_map = LidarPlanningMap(max_age=2., max_points=512, inflation=.05,
                                          max_boxes=24, merge_distance=.25)
        self.belief = TargetBelief(i)
        self.heading = 0.
        self.previous = None

    def observe(self, cycle, start, targets, active, boxes, messages):
        pos, vel, acc = start
        scan = raycast_scan(pos, boxes, frame_id='map', stamp=float(cycle),
                            num_rays=RAYS, max_range=10.)
        self.local_map.update(pos, scan)
        frame = self.tracker.step(pos[None], targets, [True], active, [self.heading], boxes, dt=.1)
        self.belief.update([(j, x[0]) for j, x in enumerate(frame.reports)
                            if x and x[0] is not None], float(cycle))
        for msg in messages:
            for tid in msg.captured:
                self.belief.capture(tid)
        self.belief.merge(messages, float(cycle))
        observation = AgentObservation(
            self.i, cycle, float(cycle), pos.copy(), vel.copy(), self.heading,
            self.local_map, self.belief, messages, self.previous, acceleration=acc.copy(),
            camera_yaw=float(frame.gimbal_yaw[0]),
            camera_sweep_direction=float(self.tracker.direction[0]),
            camera_visible_ids=tuple(np.flatnonzero(frame.visible[0]).tolist()), lidar_scan=scan)
        return observation, frame.visible[0]

    def propose(self, obs, detections):
        self.planner.driver.current_captured = len(obs.belief.captured)
        plans, _ = self.planner({self.i: obs}, {self.i: self.controller}, None)
        plan = plans[self.i]
        # Filter on measured returns, without using bounding boxes that merge
        # separate patches or inflate the vehicle's radius twice.
        boxes = np.repeat(obs.local_map.points[:, :, None], 2, axis=2)
        motion, info = local_proposal(
            np.stack((obs.pose, obs.velocity, obs.acceleration)),
            Request(plan.endpoint, plan.duration, plan.pass_through),
            SPEED[self.i+2], self.planner.goal, boxes,
            neighbours(detections, obs.peer_messages, obs.timestamp, obs.belief.tracks.values()),
            backups(plan, self.planner, self.controller, obs))
        info.update(goal=self.planner.goal.tolist(), requested=plan.endpoint.tolist(),
                    detections=len(detections), camera=list(obs.camera_visible_ids))
        return plan, motion, info

    def executed(self, path):
        self.previous = path[-1] - path[0]
        if np.linalg.norm(self.previous) > 1e-6:
            self.heading = float(np.arctan2(self.previous[1], self.previous[0]))


def propose_evaders(opponent, env, state, start, active, trackers, observations, visible, boxes):
    opponent.set_camera_state(trackers, [observations[i].heading for i in (0, 1)], visible)
    opponent.set_execution_state(velocity=start[:2, 1], acceleration=start[:2, 2])
    result = opponent.search(env, state.copy(), turn=0)
    actions = np.asarray(result.best_action[:4]).reshape(2, 2)
    for i in range(2):
        if not active[i]:
            yield None, dict(choice='captured')
            continue
        endpoint = start[i, 0] + actions[i]
        cruise = opponent.selected_cruise[i]
        if cruise is not None:
            request = Request(cruise['positions'][-1], terminal_velocity=cruise['velocities'][-1])
        else:
            request = Request(endpoint, through=bool(np.linalg.norm(actions[i]) > 1e-8))
        yield local_proposal(start[i], request, SPEED[i], endpoint, boxes,
                             neighbours(sensed_cars(i, start[:, 0], boxes)))


def advance(env, state, positions):
    """Use E49 capture events verbatim. Inactive cars still execute their stop."""
    state = env.step_trajectories(state, positions[:, 2:], positions[:, :2])
    state[:4, 0] = positions[-1, :2].ravel()
    return state


@torch.inference_mode()
def play(case, seed=771, cycles=5):
    if not 1 <= cycles <= 80:
        raise ValueError('expected 1..80 decision cycles')
    boxes, state, previous = load_world(case)
    torch.manual_seed(case['seed'] + seed * 1000)
    net, digest = actor(seed)
    cars = [Pursuer(i, case, net) for i in (0, 1)]
    trackers = [c.tracker for c in cars]
    beliefs = [c.belief for c in cars]
    maps = [c.local_map for c in cars]
    link = Experiment('B2', {c.i: c.planner for c in cars}, case, seed)
    env = create_environment(boxes, horizon=160, capture_dt=1./HZ, evader_speed=SPEED[0])
    opponent = DiscEvader(True, evader_speed=SPEED[0], max_acceleration=ACCEL, depth=8,
                          simulations=32, window=8, seed=case['seed'], cruise=True)
    opponent.prepare(env, state[:2, 0])
    logs, events, executed = [], [], []
    for cycle in range(cycles):
        active = state[env.active_idxs[:2], 0] > .5
        if not active.any():
            break
        start = np.stack([t[0] for t in previous])
        poses = start[:, 0]
        np.testing.assert_allclose(poses.ravel(), state[:8, 0], atol=1e-9, rtol=0.)
        link.deliver(cycle)
        visible = np.zeros((2, 2), bool)
        observations, plans = {}, {}
        proposals, info = [None] * 4, [None] * 4
        for i, car in enumerate(cars):
            observations[i], visible[i] = car.observe(
                cycle, start[i+2], poses[:2], active, boxes, link.receive(i, cycle))
            plans[i], proposals[i+2], info[i+2] = car.propose(
                observations[i], sensed_cars(i+2, poses, boxes))
        for i, (motion, details) in enumerate(propose_evaders(
                opponent, env, state, start, active, trackers, observations, visible, boxes)):
            proposals[i], info[i] = motion, details
        accepted, vetoed = simulator_veto(previous, proposals, boxes, cycle)
        prefix = np.stack([t[:HZ+1] for t in accepted], axis=1)
        positions = prefix[:, :, 0]
        state = advance(env, state, positions)
        link.advance(cycle, positions[:, 2:], positions[:, :2], active.copy(),
                     env.last_capture_events, observations, plans, trackers, beliefs, maps, boxes, RAYS)
        for event in env.last_capture_events:
            beliefs[event['pursuer']].capture(event['evader'])
            events.append(dict(event, distance=float(np.linalg.norm(
                positions[event['sample'], 2+event['pursuer']] -
                positions[event['sample'], event['evader']]))))
        for i, car in enumerate(cars):
            car.executed(positions[:, i+2])
        logs.append(dict(cycle=cycle, local=dict(zip(NAMES, info)), vetoed=vetoed,
                         conflicts=veto_conflicts(accepted, proposals, vetoed, boxes),
                         gaps=clearance([prefix[:, j] for j in range(4)], boxes)))
        executed.append(prefix if not cycle else prefix[1:])
        previous = [remainder(t) for t in accepted]
    verify(previous, boxes)
    history = np.concatenate(executed)
    gaps = clearance([history[:, i] for i in range(4)], boxes)
    summary = dict(protocol='B2-disc-0.30-v2', case=case['case'], map_hash=case['map_hash'],
                   checkpoint_sha256=digest, case_seed=case['seed'], requested_cycles=cycles,
                   seed=seed, cycles=len(logs), hz=HZ, radius=RADIUS, buffer=BUFFER,
                   vehicle_order=NAMES, events=events, link=link.check(len(logs)),
                   choices={j: Counter(row['local'][j]['choice'] for row in logs) for j in NAMES},
                   vetoes=Counter(i for row in logs for i in row['vetoed']),
                   min_centre_distance=2*RADIUS+min(gaps['pairs'].values()),
                   min_static_gap=min(gaps['static'].values()), gaps=gaps,
                   peak_speed=np.linalg.norm(history[:, :, 1], axis=2).max(axis=0).tolist(),
                   peak_acceleration=float(np.linalg.norm(history[:, :, 2], axis=2).max()))
    return summary, logs, dict(history=history, boxes=boxes,
                               **{'stop_'+k: t for k, t in zip(NAMES, previous)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='e87dev00_s00')
    parser.add_argument('--seed', type=int, choices=(771, 772, 773), default=771)
    parser.add_argument('--cycles', type=int, default=5)
    parser.add_argument('--check-starts', action='store_true')
    parser.add_argument('--save', action='store_true', help='create a fresh validation folder')
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = development_cases()
    if args.check_starts:
        gaps = []
        for case in cases:
            boxes, _, tracks = load_world(case)
            gaps.append(clearance(tracks, boxes))
        print(json.dumps(dict(cases=len(gaps), min_static_gap=min(min(g['static'].values()) for g in gaps),
                              min_centre_distance=2*RADIUS+min(min(g['pairs'].values()) for g in gaps))))
        return
    case = {c['case']: c for c in cases}[args.case]
    with enable('cpu'):
        summary, logs, arrays = play(case, args.seed, args.cycles)
    print(json.dumps(summary, indent=2))
    if args.save:
        from tempfile import mkdtemp
        base = BODY / 'validation'
        base.mkdir(parents=True, exist_ok=True)
        dest = Path(mkdtemp(prefix=f'{args.case}_{args.seed}_', dir=base))
        np.savez_compressed(dest/'motion.npz', **arrays)
        (dest/'run.json').write_text(json.dumps(dict(summary=summary, logs=logs), indent=2)+'\n')
        print(dest)


if __name__ == '__main__':
    main()

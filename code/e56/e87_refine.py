"""P0 refine05. Rerank only existing B2 actions after the first capture."""
import numpy as np

from e87_p0 import P0Car, Request, SPEED, measured_edges, safe_local, sim
from e87_body_motion import HZ


def improving_actions(rows, features, delta, baseline_distance, threshold):
    """Order by distance at the next decision, keeping menu order on ties."""
    if features is None or not rows:
        return []
    # Menu columns 44:46 are the predicted first-second displacement.
    distance = np.linalg.norm(features[:, 44:46] - delta, axis=1)
    return [Request(np.asarray(rows[i]['endpoint']), rows[i]['duration'],
                    rows[i]['pass_through'])
            for i in np.argsort(distance, kind='stable')
            if baseline_distance - distance[i] > threshold]


class RefineCar(P0Car):
    def __init__(self, i, case, net):
        super().__init__(i, case, net, arm='safe05')

    def propose(self, obs, detections):
        # Run the planner only once. Preserve even its tangent / braking fallback.
        base = super().propose(obs, detections)
        plan, motion, details = base
        if len(obs.belief.captured) != 1 or motion is None:
            return base
        goal, role = self.roles.goal(obs, self.planner.goal)
        if role != 'block':
            details['role'] = role
            return base

        distance = np.linalg.norm(motion[HZ, 0] - goal)
        actions = improving_actions(self.controller.last_search['root'],
                                    self.planner.menus.get(self.i), goal - obs.pose,
                                    distance, self.margin)
        details['refine_candidates'] = len(actions)
        if not actions:
            return base
        start = np.stack((obs.pose, obs.velocity, obs.acceleration))
        neighbours = sim.neighbours(detections, obs.peer_messages, obs.timestamp,
                                    obs.belief.tracks.values())
        track, check = safe_local(start, actions[0], SPEED[self.i+2], goal,
                                  measured_edges(obs), neighbours, actions[1:], self.margin)
        details['refine_rejected'] = check['rejected']
        # Do not generate a new detour toward an infeasible interception point.
        if check['choice'] not in ('policy', 'search'):
            return base
        gain = distance - np.linalg.norm(track[HZ, 0] - goal)
        if gain <= self.margin:
            return base
        # Each rejected request increments exactly one counter in safe_local.
        selected = actions[sum(check['rejected'].values())]
        details.update(role='block', goal=goal.tolist(), choice='search',
                       requested=selected.endpoint.tolist(), refine_gain_m=float(gain))
        return plan, track, details

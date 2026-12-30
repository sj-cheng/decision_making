"""Python boundary for a future E87 port of the author's C_PUCT_V1.

The stock upstream problem registry has no E87 class. No native module is
imported here. Both the port and the trained search object must be injected.
"""
from typing import Callable

import numpy as np

from . import Observation


def search_root(obs: Observation) -> tuple[np.ndarray, int]:
    """Local reconstruction for an adapted four-slot search, ordered E0 E1 P0 P1.

    Rows store the latest measured absolute state [x,y,vx,vy], observation
    age, and status (1 available, 0 unknown, -1 captured). A masked zero row
    is never a physical vehicle at the origin.
    """
    rows = np.zeros((4, 6), dtype=float)
    turn = 2 + obs.agent_id
    ego = np.r_[obs.position, obs.velocity]
    rows[turn] = [*ego, 0., 1.]
    for tid in obs.captured_ids:
        rows[tid, 5] = -1.
    for tid, row in zip(obs.attacker_ids, obs.attackers, strict=True):
        rows[tid] = [*(ego + row[:4]), row[4], 1.]
    if len(obs.defenders):
        peer = obs.defenders[0]
        rows[3-obs.agent_id] = [*(ego + peer[:4]), peer[4], 1.]
    state = np.r_[rows.ravel(), obs.time, obs.acceleration]
    return state.astype(np.float32).reshape(-1, 1), turn


def extract_action(best_action, turn: int) -> np.ndarray:
    """Extract only the deciding pursuer's action from the joint result."""
    a = np.asarray(best_action, dtype=float)
    if turn not in (2, 3) or a.shape not in ((8,), (8, 1)) or not np.isfinite(a).all():
        raise ValueError("expected an eight-component finite joint acceleration and a pursuer turn")
    return a.reshape(4, 2)[turn].copy()


class AuthorLearner:
    """Adapt the upstream solver.search(problem, root_state, turn) call shape."""

    def __init__(self, solver, problem_factory: Callable[[Observation], object]):
        if (getattr(solver, "solver_name", None) != "C_PUCT_V1"
                or not callable(getattr(solver, "search", None)) or not callable(problem_factory)):
            raise TypeError("requires a ported C_PUCT_V1 and local E87 problem factory")
        self.solver = solver
        self.problem_factory = problem_factory

    def search(self, observation: Observation) -> np.ndarray:
        problem = self.problem_factory(observation)
        state, turn = search_root(observation)
        if ((problem.name, problem.state_dim, problem.action_dim, problem.num_robots)
                != ("e87_nte", len(state), 8, 4)
                or not np.array_equal(problem.action_idxs, np.arange(8).reshape(4, 2))):
            raise ValueError("incompatible NTE game, expected local e87_nte four-slot layout")
        result = self.solver.search(problem, state, turn=turn)
        if not result.success:
            raise RuntimeError("NTE search returned no valid action")
        return extract_action(result.best_action, turn)

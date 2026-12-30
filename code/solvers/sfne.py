"""State-feedback Nash equilibrium for infinite-horizon games (unimplemented)."""

from solvers.solver import Solver


class SFNE(Solver):
    """Placeholder for the solver outlined in Handbook of Dynamic Game Theory, p. 87."""

    def policy(self, problem, state):
        raise NotImplementedError("SFNE has no implemented state-feedback Nash policy")

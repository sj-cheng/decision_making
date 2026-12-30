"""CPU smoke test. Compare P5's behavior branch to unmodified P4 play."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code/legacy_runs"))

import e87_p5_branches as b
from e87_p4_value import ValueCar


@torch.inference_mode()
def check(behavior, horizon):
    case = b.r.resolve(b.schedule[b.order[0]])
    with b.speed.fast():
        world = b.World(case, behavior)
        world.plan()
        choices = b.subset(world, 0, np.random.default_rng(3))
        assert len(choices) >= 2
        assert world.proposals[2] is choices[0].motion
        assert all(c.features[30] == 0 for c in choices)
        labels = b.label(world, 0, choices[:2], horizon)
        assert labels['valid'].tolist() == [True, True, False, False]
        np.testing.assert_array_equal(labels['y'], labels['outcomes'] @ b.REWARD)
        assert world.t == 0 and world.proposals[2] is choices[0].motion

    def value(i, case, net, *, arm):
        return ValueCar(i, case, net, checkpoint=b.MODEL)

    car = value if behavior == 'V1' else b.p4.SafetyCar
    with b.speed.fast(), patch.object(b.p4, 'SafetyCar', car):
        ref = b.p4.World(case)
        result = np.zeros(3)
        for step in range(horizon):
            if not ref.active().any():
                break
            ref.plan()
            if step == 0:
                np.testing.assert_array_equal(ref.proposals[2], world.proposals[2])
            result += ref.execute()
        np.testing.assert_allclose(result, labels['outcomes'][0], atol=1e-6)
        print('P4 replay matched', behavior, horizon, result, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with TemporaryDirectory() as tmp, patch.object(b, 'OUT', Path(tmp)):
        b.setup_jobs()
        assert len(np.unique(b.order)) == 25 * b.N
        check('F2', 3)
        check('V1', 5)

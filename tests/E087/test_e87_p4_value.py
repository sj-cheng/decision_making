"""Checkpoint-free synthetic tests for the P4 branch ranker."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import torch

CODE = Path(__file__).resolve().parents[2] / 'code'
sys.path[:0] = [str(CODE), str(CODE / 'legacy_runs'), str(Path(__file__).resolve().parent)]

import e87_p4_value as v
from test_e87_p4_safety import obs, request, propose


def dataset(file):
    rng = np.random.default_rng(771)
    maps = np.repeat([f'map_{k}' for k in range(10)], 16)
    x = np.zeros((len(maps), 4, v.WIDTH), np.float32)
    y = rng.normal(size=(len(maps), 4)).astype(np.float32)
    x[:, :, 0] = np.arange(4)
    x[:, :, v.FEATURE_NAMES.index('dx')] = y
    _, held = v._partition(maps)
    x[held, :, v.FEATURE_NAMES.index('dy')] = 1000.
    valid = np.ones_like(y, dtype=bool)
    valid[::2, 2:] = False
    x[~valid] = np.nan
    y[~valid] = np.nan
    np.savez_compressed(file, x=x, y=y, valid=valid, maps=maps)


class ValueTest(unittest.TestCase):
    def test_within_state_pairs_only(self):
        y = np.array([[7., 5., 5., 50.], [-2., -3., 4., 1.]])
        valid = np.array([[1, 1, 1, 0], [1, 1, 0, 0]], bool)
        gaps = v._pairs(y, valid)
        self.assertEqual(np.count_nonzero(gaps), 3)
        np.testing.assert_array_equal(gaps, v._pairs(y+np.array([[100.], [10.]]), valid))
        z = torch.from_numpy(y).requires_grad_()
        loss = v._loss(z, torch.from_numpy(gaps), 1.)
        loss.backward()
        self.assertTrue((z.grad[~valid] == 0).all())
        self.assertTrue((z.grad[:, 0] < 0).all())
        self.assertLess(loss, v._loss(-z, torch.from_numpy(gaps), 1.))

    def test_fit_and_replay(self):
        with TemporaryDirectory() as tmp:
            path, output = Path(tmp)/'dataset.npz', Path(tmp)/'out'
            dataset(path)
            result = v.fit(path, output, 'cpu')
            self.assertEqual(result, v.fit(path, output, 'cpu'))
            metrics = json.loads((output/'metrics.json').read_text())
            self.assertFalse(set(metrics['train']['maps']) & set(metrics['validation']['maps']))
            self.assertGreater(metrics['comparison']['V1']['pair_accuracy'], .95)
            self.assertEqual(min(h['val_loss'] for h in metrics['history']), result['val_loss'])
            rng = torch.random.get_rng_state()
            model = v.load_ranker(output/'model.pt')
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            self.assertEqual(float(model.mean[v.FEATURE_NAMES.index('dy')]), 0.)
            for detections in ((), np.zeros((1, 2))):
                source, _, _ = propose('F2', obs(), request(8.), [request(.7), request(-.7)], detections)
                car = v.ValueCar.__new__(v.ValueCar)
                car.ranker = model
                car.candidates = source.candidates
                car._audit = source._audit
                with patch.object(v.SafetyCar, 'propose', return_value=(None, None, None)):
                    _, motion, report = car.propose(None, detections)
                self.assertEqual(report['arm'], 'V1')
                self.assertEqual(report['candidates'][0]['reason'], 'dynamics')
                if len(detections):
                    self.assertIsNone(motion)
                    self.assertEqual(report['selected_index'], -1)
                else:
                    best = max(car.candidates, key=lambda c:c.score)
                    self.assertIs(motion, best.motion)
                    self.assertEqual(report['selected_index'], best.index)
            with (output/'model.pt').open('ab') as f:
                f.write(b'corrupt')
            with self.assertRaises(ValueError):
                v.fit(path, output, 'cpu')


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()

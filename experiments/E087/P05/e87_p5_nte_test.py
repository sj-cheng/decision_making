"""One training episode per seed in a temporary directory. Run with a free CUDA device."""
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code/legacy_runs"))

import e87_p5_nte_train as train
from e87_p5_nte_train import r


def check(seed):
    # Verify the full P4 manifest before substituting tiny test budgets.
    meta = train.manifest(seed)
    assert meta['seed'] == seed and meta['goal'] == 100000 and meta['batch'] == 12
    idx = int(np.random.default_rng(seed).permutation(np.arange(50, 50050))[0])
    work = train.folder(seed)
    with patch.object(train, 'BUDGETS', (1, 2)), patch.object(train, 'manifest', return_value=meta), \
            patch.dict(r.ARMS, {'A5': 1}):
        train.train(seed, 'roll')
        with np.load(work / 'data/00000_00.npz') as data:
            assert int(data['seed']) == seed and int(data['idx']) == idx
            assert data['x'].shape == (int(data['steps']), 2, 60)
        train.train(seed, 'fit')
        digest = r.sha(work / 'policy_00001.pt')
        for budget in train.BUDGETS:
            proof = r.read(work / f'checkpoint_{budget}.json')
            assert proof['sha256'] == digest == r.sha(train.ROOT / proof['path'])
            assert proof['batch'] == 1 and proof['seed'] == seed
        (work / 'checkpoint_2.json').unlink()
        (work / 'checkpoint_2.pt').unlink()
        (work / 'policy_00001.pt').unlink()
        (work / 'fit.json').unlink()
        train.train(seed, 'roll')
        train.train(seed, 'fit')
        assert r.read(work / 'fit.json')['recovered']
        assert r.sha(work / 'checkpoint_2.pt') == digest
    return idx, r.sha(work / 'policy_00000.pt')


if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parents[3] / "code/legacy_runs")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with tempfile.TemporaryDirectory(dir='/dev/shm') as folder, patch.object(train, 'ROOT', Path(folder)):
        results = [check(s) for s in train.SEEDS]
        assert all(len(set(col)) == len(results) for col in zip(*results))
        print('P5 independent A5F streams, publication and recovery passed', results)

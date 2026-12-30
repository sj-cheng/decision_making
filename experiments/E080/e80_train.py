"""One training lane per family. Select by available device memory at startup."""
import fcntl
import importlib
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e80_common import OUT,torch,device

if __name__=='__main__':
    torch.set_num_threads(1)
    family=sys.argv[1]
    assert family in ('b','c','d')
    module=importlib.import_module('e80_'+family)
    with (OUT/f'{family}.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        target=device()
        print('training',family,target,flush=True)
        try:module.run(target)
        except torch.cuda.OutOfMemoryError:
            print('GPU memory insufficient, resuming on CPU',flush=True)
            module.run('cpu')

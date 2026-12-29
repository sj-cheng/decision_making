"""Extend the paired training panel to all 250 E79 training starts."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import multiprocessing as mp
from pathlib import Path
import time
from unittest.mock import patch

import torch
import e87_pilot as pilot
from e87_follow import ROOT, SRC, SCREEN, b2, read, sha, sim

OUT = ROOT.parent/'full_tune_v1'
OLD = ROOT/'pilot'


def teacher(key):
    folder = OLD/'episodes'/'teacher'/key
    return folder if folder.is_dir() else OUT/'episodes'/'teacher'/key


def prepare():
    _, _, previous = pilot.panels()
    assert read(OLD/'manifest.json') == previous
    assert read(OLD/'progress.json')['phase'] == 'complete'
    train = sorted(pilot.cases('train'),key=pilot.key)
    assert len({pilot.key(c) for c in train})==250
    dev = sim.development_cases()
    assert not {c['map_hash'] for c in train}&{c['map_hash'] for c in dev}
    for c in train:
        sim.load_world(c)
    manifest = dict(base=previous['base'], keys=list(map(pilot.key,train)),
                    old=previous['train_keys'], source=sha(OLD/'manifest.json'),
                    worlds={pilot.key(c):sha(Path(c['path'])) for c in train},
                    point={pilot.key(c):sha(pilot.archive(c)) for c in train},
                    code={k:sha(SRC/k) for k in ('e87_full_data.py','e87_pilot.py','e87_refine.py',
                          'e87_p0.py','e87_body.py','e87_body_motion.py','e87_body_replay.py')})
    assert set(manifest['old']) <= set(manifest['keys'])
    for k in manifest['old']:
        assert manifest['worlds'][k]==previous['train_worlds'][k]
        assert manifest['point'][k]==previous['point_data'][k]
    path=OUT/'data_manifest.json'
    if path.exists():
        assert read(path)==manifest
    else:
        b2.write(path,manifest)
    return train,manifest


def collect(workers):
    train,manifest=prepare()
    jobs=[c for c in train if pilot.key(c) not in manifest['old']]
    assert len(jobs)==200
    (OUT/'episodes'/'teacher').mkdir(parents=True,exist_ok=True)
    start=time.time()
    done=0
    errors=[]
    def status():
        data=dict(started=start,time=time.time(),completed=done,total=len(jobs),reused=50,
                  workers=workers,failed=errors)
        b2.write(OUT/'data_progress.json',data)
        print(time.ctime(),data,flush=True)
    status()
    with patch.object(pilot,'OUT',OUT),patch.object(b2.lidar,'raycast_lidar',b2.fast_scan), \
            ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        waiting={pool.submit(pilot.episode,'teacher',c,manifest['base']):pilot.key(c) for c in jobs}
        for future in as_completed(waiting):
            try:
                future.result()
                done+=1
            except Exception as exc:
                errors.append(waiting[future])
                print(waiting[future],repr(exc),flush=True)
            status()
    assert not errors and done==len(jobs)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'data.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        collect(64)

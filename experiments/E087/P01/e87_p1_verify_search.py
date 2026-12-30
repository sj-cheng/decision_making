"""Reconstruct delivered observations for the two bounded-search agents from saved traces."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import fcntl
import multiprocessing as mp
import time
from unittest.mock import patch

import torch

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code" / "legacy_runs"))

from e87_follow import sim, read, b2, PROTOCOL
from e87_p1_diagnose import diagnose
from e87_p1_expand import BASE, PILOT, OUT, search

DEST=OUT/'diagnostics'


def audit(job):
    root,arm,key,case=job
    return arm,key,diagnose(arm,case,root=root,method=search.build(arm))


def run():
    cases={c['case']:c for c in sim.development_cases()}
    order=read(BASE/'manifest.json')['keys']
    pilot=set(read(PILOT/'manifest.json')['keys'])
    jobs=[(PILOT if k in pilot else OUT,a,k,cases[k[4:]]) for k in order for a in search.BASES]
    totals={a:Counter() for a in search.BASES}
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as pool:
        pending=jobs
        while pending:
            waiting=[]
            ready=[]
            for root,a,k,c in pending:
                if (root/PROTOCOL/(a+'-bounded')/k/'run.json').exists():
                    ready.append((root,a,k,c))
                else:
                    waiting.append((root,a,k,c))
            if ready:
                for a,k,data in pool.map(audit,ready):
                    b2.write(DEST/(a+'_'+k+'.json'),data)
                    totals[a].update(data)
                b2.write(DEST/'summary.json',dict(episodes=len(jobs)-len(waiting),arms=totals))
            else:
                state=read(OUT/'progress.json')
                assert not state['failed'] and time.time()-state['time']<600
                time.sleep(4)
            pending=waiting
    for a,r in totals.items():
        print(a,r)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DEST.mkdir(exist_ok=True,parents=True)
    with (DEST/'run.lock').open('a') as lock,patch.object(b2.lidar,'raycast_lidar',b2.fast_scan):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()

"""Work backwards from the last test. Leave a gap ahead of the existing forward queue."""
import fcntl
import os
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import torch
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e79_eval import OUT,e,m,v,SEEDS,play,arm

def main():
    torch.set_num_threads(1)
    size=len(os.sched_getaffinity(0))
    cases=m.cases('test')
    jobs=[(c,'expanded',kind,s) for family in v.FAMILIES for c in cases for kind in family for s in SEEDS]
    paths=[OUT/'results'/(arm(p,k,s)+'_p2')/(c['case']+'.json') for c,p,k,s in jobs]
    with (OUT/'assist.lock').open('a') as lock, ProcessPoolExecutor(size) as pool:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending=set()
        end=len(jobs)
        start=0
        print('reverse workers',size,'jobs',end)
        while True:
            while start<end and paths[start].exists():start+=1
            if end-start<300:break
            while len(pending)<size and end-start>=300:
                end-=1
                if not paths[end].exists():pending.add(pool.submit(play,jobs[end]))
            if not pending:break
            done,pending=wait(pending,return_when=FIRST_COMPLETED)
            for f in done:f.result()
            print('forward',start,'reverse',end,'active',len(pending))
        for f in pending:f.result()

if __name__=='__main__':main()

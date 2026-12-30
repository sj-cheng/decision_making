"""ABC and D share simulation workers. Balance work by completed jobs, not launch order."""
import collections
import traceback
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e80_d import actor
import fcntl
import time
import os
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from e80_common import m,e,OUT,SEEDS,D_KINDS,torch,np
from e80_sim import eval_case,probe_case


def job(task):
    label,c=task
    if label.startswith('probe'):
        probe_case(c,int(label[-1]))
    else:
        eval_case(c,label)
    return label


def destination(label,c):
    folder=OUT/'probes'/label[-1] if label.startswith('probe') else OUT/'results'/label
    return folder/(c['case']+'.json')


def campaign():
    size=len(os.sched_getaffinity(0))
    test=m.cases('test')
    train=m.cases('train')
    portions=[('A',48,[f'A{i}' for i in range(1,7)],test),
              ('probe',32,[f'probe{i}' for i in (1,2,4,7)],train),
              ('off',12,[f'off_{s}' for s in SEEDS],test)]
    queues={}
    for group,weight,arms,cs in portions:
        queues[group]=collections.deque((arm,c) for c in cs for arm in arms if not destination(arm,c).is_file())
    sequence=collections.deque(g for g,w,_,_ in portions for _ in range(w))
    # Interleave D checkpoints once all new actors have passed rollout checks.
    planned=[f'{kind}_{s}' for s in SEEDS for kind in D_KINDS]
    done=collections.Counter()
    retries=collections.Counter()
    failed=[]
    if (OUT/'D/ready.json').is_file():
        for name in planned:
            actor(test[0],name)
        print('D preflight passed',len(planned),'actors',size,'workers',flush=True)
    begun=time.time()
    with ProcessPoolExecutor(size) as pool:
        pending={}
        while True:
            if 'D' not in queues and (OUT/'D/ready.json').is_file():
                assert all((OUT/'D'/(k+'.pt')).is_file() for k in planned)
                queues['D']=collections.deque((name,c) for c in test for name in planned if not destination(name,c).is_file())
                sequence.extendleft(['D']*48)
                print('remaining', {g:len(q) for g,q in queues.items()},flush=True)
            while len(pending)<size and any(queues.values()):
                g=sequence[0]
                sequence.rotate(-1)
                if not queues[g]:continue
                task=queues[g].popleft()
                pending[pool.submit(job,task)]=(g,task)
            if not pending:
                if 'D' in queues:break
                time.sleep(20)
                continue
            finished,_=wait(pending,return_when=FIRST_COMPLETED)
            for f in finished:
                group,(label,c)=pending.pop(f)
                try:
                    assert f.result()==label and destination(label,c).is_file()
                except Exception:
                    traceback.print_exc()
                    key=(label,c['case'])
                    retries[key]+=1
                    if retries[key]==1:
                        queues[group].append((label,c))
                    else:
                        failed.append(key)
                        e.save(OUT/'failed_jobs.json',failed)
                    continue
                done[label]+=1
            n=sum(done.values())
            if n<10 or n%10==0 or not pending:
                print(n,'completed',len(pending),'running',round(time.time()-begun),'seconds',flush=True)
                e.save(OUT/'cpu_status.json',dict(completed=dict(done),running=len(pending),waiting={k:len(v) for k,v in queues.items()}))
    if failed:
        raise RuntimeError(f'{len(failed)} failed jobs; see failed_jobs.json')
    for _,_,arms,cs in portions+[('D',0,planned,test)]:
        for arm in arms:
            assert all(destination(arm,c).is_file() for c in cs)
    e.save(OUT/'sim_complete.json',dict(complete=True))


if __name__=='__main__':
    torch.set_num_threads(1)
    with (OUT/'cpu.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        campaign()

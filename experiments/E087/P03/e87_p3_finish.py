"""Finish the 100k milestone with the same cases, models, simulator and replay checks."""
import fcntl,signal,os,sys,time,subprocess,random
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import torch

# Legacy modules still read their source lists relative to code/legacy_runs.
_CODE = Path(__file__).resolve().parents[3] / "code/legacy_runs"
sys.path.insert(1, str(_CODE))
if __name__ == "__main__":
    os.chdir(_CODE)

from e87_p3_validate import ROOT,PREV,read,write,ev,pull,candidates,resolve

folder=ROOT/'validation'/'100000'
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if (folder/'scores.json').exists():return
    names=candidates(100000)
    assert [a[:2] for a in names]==['A1','A2','A3','A4','A5']
    cases=[resolve(c) for c in read(PREV/'schedule.json')[:50]]
    assert len({c['map_hash'] for c in cases})==5
    for a in names:
        assert all((folder/ev.PROTOCOL/a/("771_"+k['case'])/'run.json').exists() for k in cases)
    ev.FOLDER=folder
    scores={}
    def stage(arms,n,final=False):
        jobs=[(a,k) for k in cases for a in arms]
        random.Random(870912).shuffle(jobs)
        rows={a:[] for a in arms}
        def status(done):
            write(folder/('progress.json' if final else 'audit.json'),dict(phase='evaluating' if final else 'audit',
                  total=300 if final else 250,done=done,time=time.time(),arms=names,workers=n))
        offset=250 if final else 0
        status(offset)
        with patch.object(ev.b2.lidar,'raycast_lidar',ev.b2.fast_scan),ProcessPoolExecutor(n,mp_context=get_context('fork')) as pool:
            for i,f in enumerate(as_completed([pool.submit(ev.test,j) for j in jobs]),1):
                r=f.result()
                rows[r['arm']].append(r)
                if final or i%10==0:status(i+offset)
        for a,data in rows.items():
            assert len(data)==len({r['case'] for r in data})==50
            scores[a]={k:sum(r[k] for r in data) for k in ('first','double','clean','veto','cycles')}
            if not final:assert scores[a]==read(ROOT/'validation'/'early'/'100000'/a[:2]/'scores.json')[a]
        print(time.ctime(),'verified',arms)
    stage(names,24)
    write(folder/'audit.json',dict(phase='complete',done=250,total=250,time=time.time(),arms=names,scores=scores))
    # Only take over after the five cached arms pass independent replay.
    with ExitStack() as stack:
        old=[]
        for key,pid in zip(('early','validate'),map(int,sys.argv[1:]),strict=True):
            proc=Path('/proc')/str(pid)
            lock=ROOT/(key+'.lock')
            assert (proc/'fd/9').resolve()==lock and (proc/'cwd').resolve()==Path.cwd()
            assert (proc/'cmdline').read_bytes().split(b'\0')[:3]==[b'python',b'-u',f'e87_p3_{key}.py'.encode()]
            old.append((pid,stack.enter_context(lock.open('a'))))
        assert not (folder/'progress.json').exists()
        for pid,f in old:
            os.kill(pid,signal.SIGTERM)
            fcntl.flock(f,fcntl.LOCK_EX)
        print(time.ctime(),'waiting for final A6 checkpoint')
        while True:
            try:
                pull()
            except (subprocess.SubprocessError,OSError) as exc:
                print(time.ctime(),exc)
                time.sleep(5)
                continue
            steps=read(ROOT/'A6/771/fit.json')['steps']
            if steps>=100000:
                new=candidates(100000)
                if len(new)==6:break
            time.sleep(5 if steps>=99000 else 40)
        assert new[:5]==names and new[-1].startswith('A6_')
        names=new
        print(time.ctime(),'launching 50 final episodes',names[-1])
        stage(names[-1:],50,True)
        write(folder/'scores.json',scores)
        write(folder/'progress.json',dict(phase='complete',total=300,done=300,time=time.time(),arms=names))
        print(time.ctime(),scores)
if __name__=='__main__':main()

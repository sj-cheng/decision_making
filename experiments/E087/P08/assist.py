"""Main CPU workers. Only TITAN's coordinator can publish a training batch."""
import subprocess,sys,time,shlex,fcntl,traceback,os
from concurrent.futures import ProcessPoolExecutor
from rollcheck import ROOT,b,setup,read,write,sha
from pathlib import Path

server=sys.argv[1]
remote=str(ROOT).replace('/data2/','/data1/',1)
assert remote!=str(ROOT)
work=ROOT/'assist'
work.mkdir(exist_ok=True)
ssh=['ssh','-oBatchMode=yes','-oConnectTimeout=6','-oStrictHostKeyChecking=yes',
     '-oUserKnownHostsFile='+str(Path.home()/'.ssh/e80_known_hosts')]
cmd=['rsync','-a','--timeout=15','-e',shlex.join(ssh)]
def transfer(args):
    subprocess.run(cmd+args,check=True,timeout=28)

def main():
    lock=(ROOT/'logs/assist.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    worlds,orders=setup('assist')
    tickets=work/'tickets'
    tickets.mkdir(exist_ok=True)
    out=work/'out'
    out.mkdir(exist_ok=True)
    futures={}
    sent=set()
    pending=set()
    errors=0
    last=0
    with ProcessPoolExecutor(48) as pool:
        while True:
            try:
                if read(ROOT/'meta/sync.json')['training_complete']:break
                transfer(['--delete','--exclude=*.tmp',server+':'+remote+'/handoff/tickets/',str(tickets)+'/'])
                jobs={}
                need=set()
                for f in sorted(tickets.glob('*.json')):
                    k=f.stem
                    if k in sent or k in futures or k in pending:continue
                    x=read(f)
                    m,s,i,j,idx,h=[x[a] for a in ('name','seed','batch','slot','index','hash')]
                    assert m in ('A1C','A2C') and s in b.SEEDS and 4<=j<12
                    assert (idx,x['case'])==(orders[s][i*12+j],worlds[idx]['case'])
                    assert k==f'{m}_{s}_{i:05}_{j:02}'
                    folder=b.path(m,s)
                    for sub in ('data','diagnostics'):(folder/sub).mkdir(parents=True,exist_ok=True)
                    p=folder/f'policy_{i:05}.pt'
                    if not p.exists():need.add(str(p.relative_to(work)))
                    jobs[k]=(m,s,i,j,idx,worlds[idx],h)
                if need:
                    transfer(['-R']+[server+':'+remote+'/models/./'+p for p in sorted(need)]+[str(work)+'/'])
                for k,job in jobs.items():
                    m,s,i,j,idx,w,h=job
                    assert sha(b.path(m,s)/f'policy_{i:05}.pt')==h
                    futures[k]=(pool.submit(b.sample,job),job)
                for k,(f,job) in list(futures.items()):
                    if not f.done():continue
                    del futures[k]
                    try:f.result()
                    except Exception:
                        traceback.print_exc()
                        errors+=1
                        sent.add(k)
                        continue
                    m,s,i,j=job[:4]
                    for sub,ext in [('data','.npz'),('diagnostics','.json')]:
                        src=b.path(m,s)/sub/f'{i:05}_{j:02}{ext}'
                        dst=out/(k+ext)
                        if not dst.exists():os.link(src,dst)
                    pending.add(k)
                if pending:
                    transfer([str(out/(k+ext)) for k in sorted(pending) for ext in ('.npz','.json')]+[server+':'+remote+'/handoff/returned/'])
                    sent.update(pending)
                    for k in pending:
                        for ext in ('.npz','.json'):(out/(k+ext)).unlink()
                    pending.clear()
                if time.time()-last>=5 or jobs:
                    last=time.time()
                    state=dict(time=last,running=len(futures),transferred=len(sent)-errors,errors=errors,new=len(jobs))
                    print(time.ctime(),state,flush=True)
                    write(ROOT/'meta/assist.json',state)
                time.sleep(1.5 if futures else 3)
            except (OSError,subprocess.SubprocessError):
                traceback.print_exc()
                time.sleep(3)
    write(ROOT/'meta/assist.json',dict(time=time.time(),complete=True,transferred=len(sent)-errors,errors=errors))
if __name__=='__main__':main()

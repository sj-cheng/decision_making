"""One persistent assignment ledger. Sync only closed files between machines."""
import os
from pathlib import Path
from subprocess import run, SubprocessError
import hashlib,json,time,shlex
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "experiments"))
from E087.locations import stage

OUT = stage("rebuild_trial", historical=True)
PEER=os.environ.get("DM_TITAN_HOST", "dm-titan")
REMOTE=f'{PEER}:{str(OUT).replace("/data2/","/data1/")}'
SSH=['ssh','-oBatchMode=yes','-oStrictHostKeyChecking=yes',f'-oUserKnownHostsFile={Path.home()}/.ssh/e80_known_hosts',
     '-oConnectTimeout=10','-oServerAliveInterval=15','-oServerAliveCountMax=2']
N=50050
HOSTS=['main','titan']
RUN=hashlib.sha256((OUT/'teacher.json').read_bytes()).hexdigest()

def get(name):
    return json.loads((OUT/name).read_text())
def save(name,x):
    p=OUT/name
    t=p.with_suffix('.new')
    t.write_text(json.dumps(x)+'\n')
    t.replace(p)
def sync(*args):
    run(['rsync','-at','--timeout=90','-e',shlex.join(SSH),*args],timeout=180,check=True)

def dispatch():
    sync(REMOTE+'/titan.json',str(OUT)+'/')
    stats={h:get(h+'.json') for h in HOSTS}
    if not (OUT/'assigned.json').exists():
        save('assigned.json',{h:dict(get(h+'_queue.json'),initial=True) for h in HOSTS})
    q=get('assigned.json')
    assigned=[i for v in q.values() for i in v['ids']]
    j=len(assigned)
    assert sorted(assigned)==list(range(j))
    for h in HOSTS:
        s=stats[h]
        a=q[h]
        assert a['run']==s['run']==RUN
        if a['initial'] and s['complete']:
            a.update(initial=False,final=False)
        if not a['initial'] and not a['final']:
            target=s['workers']*2
            remain=len(a['ids'])-s['completed']
            if remain<target:
                take=min(N-j,target-remain)
                a['ids'].extend(range(j,j+take))
                j+=take
            a['final']=j==N
    save('assigned.json',q)
    for h in HOSTS:
        save(h+'_queue.json',q[h])
    sync(str(OUT/'titan_queue.json'),REMOTE+'/')
    sync('--ignore-existing','--include=*.npz','--exclude=*',str(OUT/'data')+'/',REMOTE+'/data/')
    sync('--ignore-existing','--include=*.npz','--exclude=*',REMOTE+'/data/',str(OUT/'data')+'/')
    # Copy only finished model exports, never mutable training checkpoints.
    sync('--ignore-existing','--include=*.pt','--exclude=*',REMOTE+'/exports/',str(OUT/'exports')+'/')
    sync('--include=*.json','--exclude=*',REMOTE+'/status/',str(OUT/'remote_status')+'/')
    local={int(f.stem) for f in (OUT/'data').glob('*.npz')}
    ready=next((k for k in range(N) if k not in local),N)
    report=dict(time=time.time(),assigned=j,episodes=len(local),training=sum(i>=50 for i in local),
                valid=sum(i<50 for i in local),ready_train=max(0,ready-50),hosts=stats)
    save('progress.json',report)
    print(time.ctime(),len(local),ready,j,[s['failed'] for s in stats.values()])
    return ready==N and all(s['complete'] for s in stats.values()) and len(list((OUT/'exports').glob('R[1-5]_*.pt')))==15

if __name__=='__main__':
    while True:
        try:
            if dispatch(): break
        except (SubprocessError,OSError) as exc:
            print(time.ctime(),exc)
        time.sleep(20)

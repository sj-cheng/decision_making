"""Stream four P4 sampler groups from main to dedicated TITAN learners."""
import sys, shlex, time, subprocess as sp
from pathlib import Path
import os

# Legacy modules still read their source lists relative to code/legacy_runs.
_CODE = Path(__file__).resolve().parents[3] / "code/legacy_runs"
sys.path.insert(1, str(_CODE))
if __name__ == "__main__":
    os.chdir(_CODE)

from e87_p4_train import ROOT,train,folder,r,torch
from e87_p3_validate import SSH,HOST
from e87_r_cpu import usage
ARMS={'A1C':333,'A2C':346,'A3M':358,'A4M':370}

def run(name):
    local=folder(name)
    remote=str(local).replace('/data2/','/data1/',1)
    assert remote!=str(local) and name in ARMS
    dest=HOST+':'+remote+'/'
    def call(args):
        for attempt in range(12):
            try:
                sp.run(args,check=True,timeout=90)
                return
            except (sp.SubprocessError,OSError) as exc:
                print(time.ctime(),exc)
                time.sleep(min(30,2**attempt))
        raise RuntimeError('remote transfer failed')
    def send(*args):
        call(['rsync','-a','--timeout=45','-e',shlex.join(SSH),*map(str,args)])
    call(SSH+[HOST,'mkdir -p '+shlex.quote(remote+'/ready')+' '+shlex.quote(remote+'/data')])
    write=r.write
    def publish(b,n):
        paths=[local/'data'/f'{b:05}_{j:02}.npz' for j in range(n)]
        send(*paths,dest+'data/')
        send(local/'ready'/f'{b:05}.json',dest+'ready/')
    def bridge(path,info):
        if path==local/'collect.json':
            info=dict(info,collector='main')
        write(path,info)
        if path.parent==local/'ready':
            publish(info['batch'],info['n'])
        if path!=local/'collect.json':return
        if info['batch']==0 and info['episodes']==0:
            send(local/'policy_00000.pt',dest)
            send(local.parents[1]/'manifest.json',HOST+':'+str(local.parents[1]).replace('/data2/','/data1/',1)+'/')
            for ready in sorted((local/'ready').glob('*.json')):
                meta=r.read(ready)
                publish(meta['batch'],meta['n'])
        if info['phase']=='waiting_for_update':
            ck='policy_%05d.pt'%info['batch']
            send(path,dest)
            # Poll for publication on TITAN, then fetch the exact version.
            call(SSH+[HOST,'for k in $(seq 1 75); do test -f '+shlex.quote(remote+'/'+ck)+' && exit 0; sleep 1; done; exit 1'])
            send(dest+ck,str(local)+'/')
        elif info['phase']=='complete' or info['episodes']%info['workers']==0:
            send(path,dest)
    r.write=bridge
    print(time.ctime(),name,'waiting for CPU headroom')
    while r.read(ROOT/'eval/fair/progress.json')['completed']<ARMS[name]:
        time.sleep(2)
    train(name,'roll')
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(sys.argv[1])

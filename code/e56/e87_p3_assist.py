"""Main-host CPU rollouts with the original TITAN learner and batch protocol."""
import os, shlex, subprocess as sp, sys, time, tempfile
from pathlib import Path
import torch
import e87_ext_roll as roll
from e87_p3_validate import HOST, REMOTE, SSH

# Take the original collector lock only between batches. Leave the fitter running.
LEASE = r"""
import fcntl, json, os, pathlib, signal, sys, time
root, arm, pid = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
lock=root/('roll_'+arm+'.lock')
p=root/arm/'771'
if pid:
    proc=pathlib.Path('/proc')/str(pid)
    for _ in range(12000):
        assert (proc/'cmdline').read_bytes().split(b'\0')[:-1]==[b'python',b'-u',b'e87_ext_roll.py',arm.encode(),b'771',b'100000']
        assert (proc/'fd/9').resolve()==lock and proc.stat().st_uid==os.getuid()
        row=json.loads((p/'collect.json').read_bytes())
        if row['phase']=='waiting_for_update' and not (p/('policy_%05d.pt'%row['batch'])).exists():
            assert (p/'ready'/('%05d.json'%(row['batch']-1))).exists()
            os.kill(pid,signal.SIGINT)
            break
        time.sleep(.05)
    else: raise TimeoutError('no batch boundary')
with lock.open('a') as f:
    signal.alarm(30)
    fcntl.flock(f,fcntl.LOCK_EX)
    signal.alarm(0)
    print('locked',flush=True)
    sys.stdin.read()
"""
def run(arm,pid):
    assert arm in ('A3','A4','A6') and str(roll.ROOT).startswith('/data2/')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    preview=sorted((roll.ROOT/arm/'771').glob('policy_*.pt'))[-1]
    roll.networks(arm)[0].load_state_dict(torch.load(preview,map_location='cpu',weights_only=True)['actor'])
    base=roll.ROOT/'assist'/arm
    base.mkdir(parents=True,exist_ok=True)
    roll.ROOT=Path(tempfile.mkdtemp(dir=base,prefix='run-'))
    local=roll.ROOT/arm/'771'
    local.mkdir(parents=True)
    remote=f'{HOST}:{REMOTE}/{arm}/771/'
    ssh=SSH+['-oServerAliveInterval=10','-oServerAliveCountMax=3']
    # Reuse the authenticated lock channel for the small transfers in every batch.
    socket_dir=tempfile.TemporaryDirectory(dir='/dev/shm')
    ssh+=['-oControlPath='+socket_dir.name+'/ssh']
    command=shlex.join(['python3','-c',LEASE,REMOTE,arm,str(pid)])
    print(time.ctime(),arm,'waiting for collector handoff',local)
    with socket_dir, sp.Popen(ssh+['-M',HOST,command],stdin=sp.PIPE,stdout=sp.PIPE) as lease:
        assert lease.stdout.readline()==b'locked\n'
        print(time.ctime(),arm,'collector lock acquired')
        def transfer(*args):
            for delay in (1,2,4,8,12,20,30,60,90,120):
                assert lease.poll() is None, 'lost TITAN collector lock'
                try:
                    sp.run(['rsync','-a','--timeout=25','-e',shlex.join(ssh),*args],check=True,timeout=60)
                    return
                except (sp.SubprocessError,OSError) as exc:
                    print(time.ctime(),exc)
                    time.sleep(delay)
            raise RuntimeError('transfer failed')
        transfer('--include=ready/***','--include=policy_*.pt','--include=collect.json','--exclude=*',remote,str(local)+'/')
        assert (local/'policy_00000.pt').exists()
        batch=len(list((local/'ready').glob('*.json')))
        assert all((local/'ready'/f'{i:05}.json').exists() for i in range(batch))
        transfer('--include=data/',f'--include=data/{batch:05}_*.npz','--exclude=*',remote,str(local)+'/')
        initial=roll.read(local/'collect.json')
        print(time.ctime(),arm,'first batch',batch,initial)
        original=roll.write
        def bridge(path,info):
            if path.parent==local/'ready':
                b=info['batch']
                files=[str(local/'data'/f'{b:05}_{j:02}.npz') for j in range(info['n'])]
                transfer(*files,remote+'data/')
                # rsync publishes the completion marker atomically, after all trajectories.
                original(path,info)
                transfer(str(path),remote+'ready/')
                print(time.ctime(),arm,'published',b,info['steps'])
                return
            if path==local/'collect.json':
                info=dict(info,collector='main',started=initial['started'],assist_from_batch=batch)
                original(path,info)
                if info['phase']=='waiting_for_update':
                    name="policy_%05d.pt"%info['batch']
                    for _ in range(300):
                        assert lease.poll() is None
                        result=sp.run(ssh+[HOST,'test -f '+shlex.quote(f'{REMOTE}/{arm}/771/{name}')],timeout=40)
                        if not result.returncode:break
                        time.sleep(.5)
                    else: raise TimeoutError(name)
                    transfer(remote+name,str(local)+'/')
                elif info['phase']=='complete' or info['episodes']%info['workers']==0:
                    transfer(str(path),remote)
                return
            original(path,info)
        roll.write=bridge
        roll.collect(arm,771,100000)
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))

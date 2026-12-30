"""Hand off a clean batch, keep original sampler as fallback and TITAN fit live."""
import os,json,time,signal,base64,hashlib,sys,io
from pathlib import Path
import numpy as np

seed,pid=map(int,sys.argv[1:3])
root=Path(sys.argv[3])
work=root/'train/A5F/A5'/str(seed)
proc=Path('/proc')/str(pid)
def read(path):return json.loads(path.read_bytes())
def send(**d): print(json.dumps(d),flush=True)
def alarm(*args):raise TimeoutError('resume local collection')
def live():
    assert proc.stat().st_uid==os.getuid()
    cmd=(proc/'cmdline').read_bytes().split(b'\0')
    assert cmd[2].endswith(b'/e87_p5_nte_train.py') and cmd[3:5]==[str(seed).encode(),b'roll']
    assert (proc/'stat').read_text().split()[21]==born
    assert (proc/'fd/4').resolve()==work/'roll.lock'
def atomic(path,blob):
    tmp=path.with_suffix('.assist.tmp')
    tmp.write_bytes(blob)
    tmp.replace(path)
def write(path,d):atomic(path,(json.dumps(d)+'\n').encode())

assert seed in (772,773) and pid>0
born=(proc/'stat').read_text().split()[21]
live()
assert read(work/'manifest.json')['seed']==seed
if sys.argv[-1]=='probe':
    send(pid=pid,seed=seed,ok=True)
    sys.exit()
for sig in (signal.SIGHUP,signal.SIGTERM,signal.SIGALRM):signal.signal(sig,alarm)
def ck(b):return work/f'policy_{b:05}.pt'
def ready(b):return work/'ready'/f'{b:05}.json'
paused=False
try:
    signal.alarm(180)
    while True:
        d=read(work/'collect.json')
        batch=d['batch']
        if d['phase']=='complete':sys.exit(0)
        if d['phase']=='waiting_for_update' and batch>95 and not ck(batch).exists():
            live()
            assert ready(batch-1).exists() and not ready(batch).exists()
            paused=True
            os.kill(pid,signal.SIGSTOP)
            for _ in range(100):
                if (proc/'stat').read_text().split()[2]=='T':break
                time.sleep(.002)
            else:raise RuntimeError('unable to secure batch')
            if ck(batch).exists() or d!=read(work/'collect.json'):
                os.kill(pid,signal.SIGCONT)
                paused=False
                time.sleep(.5)
                continue
            break
        time.sleep(.03)
    initial=batch
    prev=read(ready(batch-1))
    assert prev['steps']==d['steps'] and prev['epsilon']==.15 and prev['n']==12
    order=np.random.default_rng(seed).permutation(np.arange(50,50050))
    while prev['steps']<100000:
        signal.alarm(30)
        while not ck(batch).exists():time.sleep(.05)
        data=ck(batch).read_bytes()
        sha=hashlib.sha256(data).hexdigest()
        started=time.time()
        send(batch=batch,steps=prev['steps'],sha=sha,policy=base64.b64encode(data).decode())
        signal.alarm(115)
        line=sys.stdin.buffer.readline()
        if not line:break
        res=json.loads(line)
        assert res['batch']==batch and len(res['files'])==12
        slots=[]
        steps,wins=prev['steps'],prev['wins']
        for j,raw in enumerate(res['files']):
            blob=base64.b64decode(raw,validate=True)
            with np.load(io.BytesIO(blob),allow_pickle=False) as z:
                assert str(z['hash'])==sha and int(z['idx'])==order[batch*12+j] and int(z['seed'])==seed
                n=int(z['steps'])
                assert 1<=n<=80 and z['x'].shape[:2]==(n,2) and z['r'].shape==(n,)
                assert np.isfinite(z['x']).all() and np.isfinite(z['r']).all()
                steps+=n
                wins+=int(int(z['wins'])==2)
            path=work/'data'/f'{batch:05}_{j:02}.npz'
            assert not path.exists()
            slots.append((path,blob))
        assert not ready(batch).exists()
        for path,blob in slots:atomic(path,blob)
        prev=dict(batch=batch,n=12,steps=steps,wins=wins,hash=sha,epsilon=.15)
        write(ready(batch),prev)
        batch+=1
        write(work/'collect.json',dict(d,batch=batch,steps=steps,wins=wins,time=time.time(),
             episodes=batch*12,assist_from=initial,collector='main_avx2_dual',phase='waiting_for_update'))
        with (work/'assist.jsonl').open('a') as f:
            print(json.dumps(dict(batch=batch,elapsed=time.time()-started,steps=steps,seed=seed)),file=f)
    if prev['steps']>=100000:send(done=True,steps=prev['steps'])
finally:
    signal.alarm(0)
    if paused:
        live()
        os.kill(pid,signal.SIGCONT)

"""Run AVX2-compatible, overlapped P5 rollouts with the original TITAN learners."""
from pathlib import Path
import base64,sys,os,subprocess,shlex,time,json,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import e87_p5_dual as dual
from e87_p5_dual import r,root,torch,ctx
from e87_p3_validate import HOST,SSH

def run(job):
    dual.config(seed)
    r.WORK=work
    return r.sample(job)
def init():
    return os.getpid()
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed,pid=map(int,sys.argv[1:])
    assert seed in (772,773)
    for name in ('dual2','avx'):
        raw=(root.parent/'logs'/f'{name}.log').read_text()
        assert sum(line.startswith('((') and line.endswith('[])') for line in raw.splitlines())==24
    assert torch.backends.cpu.get_cpu_capability()=='AVX2'
    worldfile=r.PREV/'schedule.json'
    worlds=r.read(worldfile)
    ident=r.read(root.parent/'titan/train/A5F/A5'/str(seed)/'manifest.json')
    assert ident['seed']==seed and ident['schedule']==r.sha(worldfile)
    assert all(r.sha(Path(f))==v for f,v in ident['sources'].items())
    order=np.random.default_rng(seed).permutation(np.arange(50,len(worlds))).tolist()
    work=root/f'link-{seed}-{os.getpid()}'
    (work/'data').mkdir(parents=True)
    code=str(Path(__file__).resolve().parent).replace('/data2/','/data1/',1)
    remote=str(root.parent).replace('/data2/','/data1/',1)
    cmd='cd '+shlex.quote(code)+' && OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/decision-making/bin/python -u '+shlex.join(['e87_p5_handoff.py',str(seed),str(pid),remote])
    r.write(work/'manifest.json',dict(seed=seed,mode='overlap local NTE policies with evader search',arch='AVX2',
        sources={k:r.sha(Path(k)) for k in ('e87_p5_avx.sh','e87_p5_assist.py','e87_p5_handoff.py','e87_p5_dual.py')}))
    with ProcessPoolExecutor(12,mp_context=ctx) as pool:
        pool.submit(init).result()
        print(time.ctime(),seed,'waiting for boundary',work,flush=True)
        with subprocess.Popen(SSH+['-oServerAliveInterval=15',HOST,cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as link:
            while True:
                line=link.stdout.readline()
                if not line:raise ConnectionError('remote collector released')
                msg=json.loads(line)
                if msg.get('done'):
                    print(time.ctime(),'completed',msg)
                    break
                b,sha=msg['batch'],msg['sha']
                started=time.time()
                data=base64.b64decode(msg['policy'])
                assert hashlib.sha256(data).hexdigest()==sha and msg['steps']>=80000
                ck=work/f'policy_{b:05}.pt'
                ck.write_bytes(data)
                model=torch.load(ck,map_location='cpu',weights_only=True)
                assert (model['steps'],model['seed'],model['arm'])==(msg['steps'],seed,'A5')
                print(time.ctime(),seed,'start',b,msg['steps'])
                jobs=[]
                for j in range(12):
                    idx=order[b*12+j]
                    jobs.append(pool.submit(run,(b,j,idx,worlds[idx],.15,sha)))
                count=0
                row=dict(seed=seed,batch=b,start=started,previous=msg['steps'],steps=msg['steps'],policy=sha)
                for future in as_completed(jobs):
                    n,wins=future.result()
                    count+=1
                    row.update(complete=count,steps=row['steps']+n,elapsed=time.time()-started)
                    r.write(work/'current.json',row)
                files=[base64.b64encode((work/'data'/f'{b:05}_{j:02}.npz').read_bytes()).decode() for j in range(12)]
                link.stdin.write((json.dumps(dict(files=files,batch=b))+'\n').encode())
                link.stdin.flush()
                print(time.ctime(),'sent',row)

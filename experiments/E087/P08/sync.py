"""Mirror TITAN's committed P08 batches. Only publish milestones backed by weights."""
from pathlib import Path
import fcntl,hashlib,json,shlex,subprocess,sys,time,traceback

ROOT=Path(__file__).resolve().parents[1]
REMOTE=str(ROOT).replace('/data2/','/data1/',1)
META=ROOT/'meta'
assert REMOTE!=str(ROOT) and (META/'plan.json').exists()
ssh=['ssh','-oBatchMode=yes','-oStrictHostKeyChecking=yes','-oConnectTimeout=8',
     '-oUserKnownHostsFile='+str(Path.home()/'.ssh/e80_known_hosts')]
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,d):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(d,allow_nan=False)+'\n')
    tmp.replace(p)


def transfer():
    cmd=['rsync','-aR','--timeout=120','--exclude=*.writing','--exclude=*.tmp',
         '--exclude=*.temp','--exclude=*.lock','-e',shlex.join(ssh)]
    for p in ('meta','logs','models'):
        cmd.append(sys.argv[1]+':'+REMOTE+'/./'+p+'/')
    subprocess.run(cmd+[str(ROOT/'titan')+'/'],check=True,timeout=240)


def report():
    lanes={}
    n=0
    finished=True
    t=ROOT/'titan'
    col=read(t/'meta/collection-A1C-A2C.json')
    for name in ('A1C','A2C'):
        root=t/'models'/name
        spec=read(root/'manifest.json')
        assert spec['run_id']==ROOT.name and spec['runtime_sha']==sha(ROOT/'post/baselines.py')
        assert spec['schedule']==sha(ROOT/'inputs/schedule.json')
        for seed in spec['seeds']:
            key=f'{name}_{seed}'
            lane=col['lanes'][key]
            path=root/name[:2]/str(seed)
            fit=read(path/'fit.json') if (path/'fit.json').exists() else read(path/'origin.json')
            milestones=[]
            for row in sorted((path/'ready').glob('*.json')):
                s=read(row)
                if len(milestones)==3:break
                stage=spec['stages'][len(milestones)]
                if s['steps']<stage:continue
                if s['steps']>fit['steps']:break
                b=s['batch']+1
                model=path/f'policy_{b:05}.pt'
                if not model.is_file():break
                digest=sha(model)
                nxt=path/'ready'/f'{b:05}.json'
                if nxt.exists():assert digest==read(nxt)['hash']
                if seed==771 and stage==30000:assert digest==spec['old_sha']
                card=META/'checkpoints'/f'{key}_{stage}.json'
                record=dict(method=name,train_seed=seed,stage=stage,steps=s['steps'],batch=b,
                            weight=str(model.relative_to(ROOT)),sha=digest,manifest=sha(root/'manifest.json'))
                if card.exists():assert read(card)==record
                else:write(card,record)
                milestones.append(stage)
                n+=1
            done=fit.get('complete',False) and lane['phase']=='complete' and len(milestones)==3
            finished=finished and done
            lanes[key]=dict(steps=fit['steps'],collected=lane['steps'],phase=lane['phase'],
                            partial=lane.get('partial',0),stages=milestones,complete=done)
    result=dict(time=time.time(),checkpoints=n,lanes=lanes,training_complete=finished,
                workers=col['live'],retries=col['retries'],collector_time=col['time'])
    write(META/'sync.json',result)
    print(time.ctime(),n,[l['steps'] for l in lanes.values()],finished,flush=True)
    return finished


if __name__=='__main__':
    lock=(ROOT/'logs/sync.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (META/'checkpoints').mkdir(exist_ok=True)
    (ROOT/'titan').mkdir(exist_ok=True)
    while True:
        try:
            transfer()
            if report():
                transfer()
                assert report()
                break
        except (subprocess.SubprocessError,OSError):
            traceback.print_exc()
        time.sleep(35)

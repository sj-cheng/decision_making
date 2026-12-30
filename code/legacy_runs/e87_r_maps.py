"""Verify the original nested E86 training and validation panels on each host."""
import hashlib, json, os
from pathlib import Path
import numpy as np
from e87_maps import ROOT
from e87_body_motion import BUFFER
from solvers.disc_geometry import static_gap

OUT=ROOT.parent/'body_r030/rebuild_5hz_v1'
TITAN=str(OUT).startswith('/data1/')
HOST='titan' if TITAN else 'main'
BASE=ROOT.parents[1]

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,v):
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(v,allow_nan=False,ensure_ascii=False)+'\n')
    tmp.replace(p)

def paths():
    yield BASE/'e79'/ROOT.name/'valid',50
    yield BASE/'e79'/ROOT.name/'train',250
    yield BASE/'e84'/ROOT.name/'extra',4750
    for k,n in [(10000,5000),(20000,10000),(50000,30000)]:
        yield BASE/'e85'/ROOT.name/str(k)/'extra',n

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    used={c['map_hash'] for d in (ROOT/'development',BASE/'e79'/ROOT.name/'test') for c in read(d/'cases.json')}
    schedule=[]
    bad=[]
    for path,n in paths():
        cases=read(path/'cases.json')
        maps={c['map_hash'] for c in cases}
        assert len(cases)==n and len(maps)*10==n and not maps&used
        used.update(maps)
        for c in cases:
            world=path/'worlds'/(c['case']+'.json')
            d=read(world)
            boxes=np.array(d['map'],dtype='<f8').reshape(-1,2,2)
            assert hashlib.sha256(boxes.tobytes()).hexdigest()==c['map_hash']
            p=np.asarray(d['worlds'][0]['initial'],float).ravel()[:8].reshape(4,2)
            gap=min(static_gap(p[i:i+1],boxes) for i in range(4))
            if gap<BUFFER or min(np.linalg.norm(p[i]-p[j]) for i in range(4) for j in range(i))<.6+BUFFER:
                bad.append([len(schedule),c['case'],gap])
            schedule.append(dict(c,path=str(world.relative_to(BASE)),sha=sha(world)))
        print(path,n,'invalid',len(bad),flush=True)
    assert len(schedule)==len({c['case'] for c in schedule})==50050
    write(OUT/'invalid.json',bad)
    dest=OUT/'schedule.json'
    if dest.exists(): assert read(dest)==schedule
    else: write(dest,schedule)
    print(sha(dest),bad[:5])
if __name__=='__main__':
    prepare()

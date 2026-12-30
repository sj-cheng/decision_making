"""Separate component checks. Keep all native 3v1 rollouts out of E87 2v2 results."""
import ast
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from scipy.spatial import Voronoi

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code/legacy_runs"))

from e87_p1.dacoop import adapter
from e87_p1.methods import SOURCES, HERE, dacoop
from e87_p1.voronoi import edge_midpoint

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "experiments"))
from E087.locations import stage

ROOT = SOURCES/'dacoop'
CODES = ROOT/'Codes'
WEIGHTS = CODES/'Results/4000.pt'
OUT = stage("P01") / 'search_expand_v1/checks'
sys.dont_write_bytecode = True


def reference():
    meta = json.loads((HERE/'dacoop/upstream.json').read_text())
    def git(*args):
        return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()
    assert git('rev-parse','HEAD')==meta['commit']==adapter.REVISION
    assert git('rev-parse','HEAD^{tree}')==meta['tree']
    assert not git('status','--porcelain','--','Codes')
    assert dacoop().weights==meta['weights_sha256']
    sys.path.insert(0,str(CODES))
    import environment
    # Load exactly the published nested class, without the GUI loop or CUDA-only loader.
    src=CODES/'validation.py'
    tree=ast.parse(src.read_text())
    net_class,=[n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='Net_attention2']
    scope=dict(torch=torch,nn=torch.nn,num_action=24)
    exec(compile(ast.Module(body=[net_class],type_ignores=[]),str(src),'exec'),scope)
    net=scope['Net_attention2']()
    net.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True))
    return environment.environment(.99,'Valid','attention2'),net.eval()


@torch.inference_mode()
def native(seed):
    np.random.seed(seed)
    env,net=reference()
    actor=adapter.checkpoint_q(WEIGHTS)
    x=env.reset()
    comparisons=0
    error=0.
    disagreements=0
    for _ in range(1000):
        choices=[]
        scores=[]
        for row in x.T:
            y,w=net(torch.tensor(row,dtype=torch.float32)[None])
            decision=int(y.argmax())
            if env.t%5==0:
                candidate=actor(row.astype('f'))
                error=max(error,float(np.max(np.abs(y.numpy()[0]-candidate))))
                disagreements+=int(candidate.argmax()!=decision)
                comparisons+=1
            choices.append(decision)
            scores.append(w[0])
        x,_,done=env.step(np.array([choices]),np.array(scores))
        if np.any(done==3) or np.all(np.isin(done,[1,2])):
            break
    assert env.t<=1000 and np.all(np.isfinite(x))
    return dict(seed=seed,steps=env.t,all_capture=bool(np.all(done==1)),collision=bool(np.any(done==3)),
                done=done.tolist(),n=comparisons,disagreements=disagreements,max_error=error)


def components():
    env,net=reference()
    actor=adapter.checkpoint_q(WEIGHTS)
    rng=np.random.default_rng(870611)
    # Reflect sites in the square to obtain clipped 2D Voronoi cells independently.
    count=edges=0
    for _ in range(500):
        sites=rng.uniform(-8.9,8.9,size=(4,2))
        copies=[sites]
        for j in (0,1):
            for b in (-9.,9.):
                q=sites.copy()
                q[:,j]=2*b-q[:,j]
                copies.append(q)
        v=Voronoi(np.concatenate(copies))
        ridges={tuple(sorted(p)):idx for p,idx in zip(v.ridge_points,v.ridge_vertices)}
        for i in (1,2):
            mid=edge_midpoint(sites[0],sites[i],np.delete(sites,[0,i],axis=0))
            line=ridges.get((0,i))
            if line is None:
                assert mid is None
            else:
                assert -1 not in line and mid is not None
                np.testing.assert_allclose(mid,v.vertices[line].mean(axis=0),atol=1e-7)
                edges+=1
            count+=1
    # Use one real neighbour and one out-of-range slot. Compare the complete
    # first-car feature vector and action direction with the native 3-agent code.
    def polar(r):
        angle=rng.uniform(-np.pi,np.pi)
        return r*np.array([np.cos(angle),np.sin(angle)])
    worst=0.
    for i in range(480):
        env.reset()
        p=polar(rng.uniform(205,2450))
        t=polar(rng.uniform(220,4400))
        obs=polar(rng.uniform(105,1150))
        heading=rng.uniform(-np.pi,np.pi)
        env.agent_position=np.stack(([0.,0.],p,[8200.,0.]),axis=1)
        env.agent_orientation[:,0]=[np.cos(heading),np.sin(heading)]
        env.target_position=t[:,None]
        env.obstacle_closest_with_other_agent[:,0]=obs
        env.update_state()
        field=adapter.FieldInput(t,obs,p,heading)
        z=adapter.encode(field)
        np.testing.assert_allclose(env.state[:,0],z,atol=1e-6)
        with torch.inference_mode():
            y,_=net(torch.tensor(z)[None])
            q=actor(z)
            assert int(y.argmax())==int(q.argmax())
            worst=max(worst,float(np.max(np.abs(y.numpy()[0]-q))))
        action=i%24
        env.step(np.full((1,3),action),np.zeros((3,2)))
        u=env.agent_orientation[:,0]
        w=adapter.direction(field,action)
        np.testing.assert_allclose(u/np.linalg.norm(u),w/np.linalg.norm(w),atol=1e-6)
    return dict(voronoi_pairs=count,voronoi_edges=edges,single_peer_states=480,actions_tested=24,max_q_error=worst)


if __name__=='__main__':
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(native,range(87100,87120)))
    (OUT/'native.json').write_text(json.dumps(results,indent=2))
    print('3 vs 1',sum(r['all_capture'] for r in results),sum(r['collision'] for r in results),
          sum(r['n'] for r in results),sum(r['disagreements'] for r in results),max(r['max_error'] for r in results))
    checked=components()
    print(checked)
    (OUT/'components.json').write_text(json.dumps(checked,indent=2))

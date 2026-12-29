"""P4 isolated variants, retaining P3 actor and optimizer formats and rollout budgets."""
import sys, time, json, hashlib
from pathlib import Path
import torch
import numpy as np
import e87_ext_roll as r
import e87_ext_fit as fit
import e87_p3_speed as speed

ROOT=r.ROOT.parent/'parallel4'
BASE_POLICY=r.Policy
SEED=771
ARMS=('A6F','A5F','A3E','A1B','A2B','A1C','A2C','A3M','A4M')
def goal(name):
    return 100000 if name in ('A6F','A5F') else 30000

def folder(name):
    return ROOT/'train'/name/name[:2]/str(SEED)

def fix_history(module,args):
    # The upstream decoder adds column -1 to the offset prediction. Right
    # padding must hold the last observation while the recurrent mask stays unchanged.
    if len(args)<2 or args[1] is None:
        return
    h,mask=args
    lengths=mask.long().sum(1)
    last=h[torch.arange(len(h),device=h.device),lengths-1]
    return torch.where(mask[...,None],h,last[:,None]),mask

def psto_check():
    import e87_psto_train as p
    model=p.Ground().eval()
    model.lstm.register_forward_pre_hook(fix_history)
    with torch.inference_mode():
        i=torch.arange(10)
        mask=i[None]<=i[:,None]
        x=torch.randn(10,10,4)*mask[...,None]
        a=model.lstm(x,mask)
        ref=torch.cat([model.lstm(x[j:j+1,:j+1]) for j in range(10)])
        torch.testing.assert_close(a,ref,atol=1e-5,rtol=1.e-5)
        print('PSTO masked and unpadded 1..10 identical within',float((a-ref).abs().max()))

class Tree(BASE_POLICY):
    def __init__(self,*args,level=3):
        super().__init__(*args)
        self.level=level
    def propose(self,v):
        from e87_p4_nte import decision
        assert v.time==len(self.buf)
        data,cmd=decision(self.actor,v,self.rng,self.epsilon,level=self.level)
        self.buf.append(data)
        return cmd

def policy(name,actor,seed,epsilon):
    if name.startswith('A5'):
        return Tree('A5',actor,seed,max(0.,epsilon),level=int(name[-1]) if name[-1].isdigit() else 3)
    if name=='A6F':
        return BASE_POLICY('A6',actor,seed,epsilon)
    if name=='A3E':
        # P3 uses 1-steps/160000. Reach the floor at 24k in this 30k comparison.
        eps=0. if epsilon<0 else max(.01,1.-(1.-epsilon)*160000./24000.)
        return BASE_POLICY('A3',actor,seed,eps)
    from e87_p4_agents import Policy
    return Policy(name,actor,seed,epsilon)

def sources(name):
    paths=['e87_p4_train.py','e87_ext_roll.py','e87_ext_fit.py','e87_p3_speed.py','e87_body.py',
           'e87_body_motion.py','e87_link.py','e87_p1/evaluation.py','e87_r_teacher.py','e87_p1/api.py',
           'e87_p1/planar/bridge.py','e87_p1_search.py','e87_body_batch.py','e86_accel.py']
    if name.startswith('A5'): paths+=['e87_p4_nte.py','e87_ntelocal.py','e87_p1/nte/__init__.py','e87_p1/nte/author.py']
    elif name=='A6F':paths+=['e87_psto_train.py','e87_p1/psto/adapter.py']
    else:
        paths+=['e87_p1/rmappo.py','e87_p1/dacoop/adapter.py']
        if name!='A3E':paths+=['e87_p4_agents.py']
    return {p:r.sha(Path(p)) for p in paths}

def train(name,role):
    assert name in ARMS and role in ('roll','fit')
    base=name[:2]
    root=ROOT/'train'/name
    root.mkdir(exist_ok=True,parents=True)
    manifest=dict(variant=name,seed=SEED,goal=goal(name),batch=r.ARMS[base],sources=sources(name),
                  schedule=r.sha(r.PREV/'schedule.json'),protocol='local-disc-common-5Hz')
    path=root/'manifest.json'
    if role=='roll':
        if path.exists():assert r.read(path)==manifest
        else:r.write(path,manifest)
    else:
        while not path.exists():time.sleep(.5)
        assert r.read(path)==manifest
    if name=='A6F':
        psto_check()
        def networks(arm,device='cpu'):
            a,c=r.networks(arm,device)
            a.lstm.register_forward_pre_hook(fix_history)
            return a,c
        fit.networks=networks
    r.ROOT=fit.ROOT=root
    r.fast=speed.fast
    r.Policy=lambda arm,actor,seed,epsilon:policy(name,actor,seed,epsilon)
    print('starting',name,role,goal(name),root)
    if role=='fit':fit.fit(base,SEED,goal(name))
    else:r.collect(base,SEED,goal(name))

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train(*sys.argv[1:])

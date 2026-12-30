"""P08 electronics-free adapter sanity checks, plus a separate one-step PPO learnability test."""
from pathlib import Path
import os,sys,time
import numpy as np
import torch
import e87_p4_train as p4
from e87_p4_agents import boundary_features,feasible_command,Policy
from e87_p1.api import Track,LocalView
from e87_body_motion import reserve,Request
from e87_r_maps import read,write,sha

ROOT=Path(__file__).resolve().parents[4]
DATA=ROOT/'inputs'
BODY=ROOT.parents[2]
zero=np.zeros(2)
blank=np.empty((0,2))
angles=np.arange(256)*2*np.pi/256


def view(side,dist,i,peer):
    pos=np.array([0.,(i-.5)*2.4 if peer else 0.])
    target=Track(0,0.,np.array([side*dist,0.]),zero)
    other=Track(1-i,-.2,-pos,zero) if peer else None
    return LocalView(i,0.,pos,zero,zero,np.pi/2,angles,np.full(256,10.),blank,blank,
                     other,(target,),())


def mechanics(name):
    for has_peer in (False,True):
        for sign in (-1,1):
            for i in (0,1):
                x=view(sign,4.,i,has_peer)
                z=boundary_features(x)
                assert z[269]==int(has_peer) and z[275]==1 and z[281]==0
                np.testing.assert_allclose(z[277:279],(x.targets[0].position-x.position)/20)
                if has_peer:np.testing.assert_allclose(z[271:273],-x.position/10)
                for k in (-1,1):
                    cmd,tag=feasible_command(x,np.array([.45*sign*k,0.]))
                    track=reserve(np.stack((x.position,zero,zero)),Request(cmd.endpoint,cmd.duration,cmd.through),1.125)
                    assert track is not None and k*sign*track[100,0,0]>0
    def test_reward(dx):
        h=np.zeros((201,4,3,2))
        h[:,0,0,0]=4.
        h[:,1,0,0]=-4.
        h[100,2,0,0]=dx
        return p4.r.rewards({'events':[]},[{'vetoed':[]}]*2,h)[0]
    assert test_reward(.25)>test_reward(-0.) and test_reward(0.)<test_reward(-.25)
    # Replay saved pre-update actions, from the correct batch and reset, not the final weights.
    old=BODY/'parallel4/train'/name/name[:2]/'771'
    net,_=p4.r.networks(name[:2])
    worst=0.
    with torch.no_grad():
        for batch in (0,15,31):
            policy=old/f'policy_{batch:05}.pt'
            net.load_state_dict(torch.load(policy,map_location='cpu',weights_only=True)['actor'])
            net.eval()
            for j in (0,5,11):
                with np.load(old/'data'/f'{batch:05}_{j:02}.npz') as f:
                    assert str(f['hash'])==sha(policy)
                    z=torch.tensor(f['x'])
                h=torch.zeros(2,1,64)
                mask=torch.ones(len(z),2,1)
                mask[0]=0
                y=z.flatten(0,1)
                prob,_=net.evaluate_actions(y[:,:296],h,y[:,296:298],mask.flatten(0,1),active_masks=torch.ones(len(y),1))
                err=float((prob.flatten()-y[:,298]).abs().max())
                worst=max(err,worst)
                assert err<.003
                obs=z[0,:,:296]
                a=net(obs,h,mask[0],deterministic=True)[0]
                b=net(obs,torch.ones_like(h),mask[0],deterministic=True)[0]
                torch.testing.assert_close(a,b)
    return worst


def evaluate(net,base):
    local,_=p4.r.networks(base)
    local.load_state_dict(net.state_dict())
    local.eval()
    results={}
    for peer in (False,True):
        direct=[]
        projection=[]
        raw=[]
        for sign in (-1,1):
            for i in (0,1):
                for d in (2.85,3.65,4.65,5.35):
                    x=view(sign,d,i,peer)
                    actor=Policy(base+'C',local,0,-1.)
                    cmd=actor.propose(x)
                    tr=reserve(np.stack((x.position,zero,zero)),Request(cmd.endpoint,cmd.duration,cmd.through),1.125)
                    assert tr is not None
                    raw.append(float(1.125*np.tanh(actor.buf[0][-3])*sign))
                    projection.append(float(tr[100,0,0])*sign)
                    direct.append(actor.counts['direct'])
        results['peer' if peer else 'solo']=dict(approach=float(np.mean(projection)),direct=float(np.mean(direct)),
            toward=float(np.mean(np.array(projection)>0)),velocity=float(np.mean(raw)))
    return results


def simple(name,seed):
    # This diagnostic deliberately uses only a signed direction reward. Its weights never enter 2v2.
    torch.manual_seed(seed)
    base=name[:2]
    net,critic=p4.r.networks(base,'cuda')
    fit=p4.fit.PPO(net,critic)
    before=evaluate(net,base)
    rng=np.random.default_rng(seed)
    n=96
    curve={}
    for b in range(192):
        side=rng.permutation(np.tile([-1.,1.],n//2))
        obs=np.array([[boundary_features(view(s,d,i,peer)) for i in (0,1)]
                      for s,d,peer in zip(side,rng.uniform(2.6,5.8,n),rng.integers(2,size=n))])
        with torch.no_grad():
            a,lp,_=net(obs.reshape(-1,296),np.zeros((2*n,1,64),'f'),np.zeros((2*n,1),'f'))
            cmd=a.cpu().numpy().reshape(n,2,2)
            rows=np.concatenate((obs,cmd,lp.cpu().numpy().reshape(n,2,1)),axis=-1)
            rewards=(side*np.tanh(cmd[:,:,0]).mean(1)).astype('f')
        fit.update([(x[None],np.array([r],'f')) for x,r in zip(rows,rewards)],b*n)
        if b+1 in (32,64,96,128,160,192):
            with torch.random.fork_rng(devices=[0]):
                after=evaluate(net,base)
            curve[b+1]=after
            print('probe',seed,b+1,after,flush=True)
    ok=all(v['approach']>.04 and v['toward']>=.75 and v['approach']>before[k]['approach'] for k,v in after.items())
    return dict(before=before,after=after,seed=seed,curve=curve,updates=192,passed=ok)


if __name__=='__main__':
    assert os.environ['P08_HOST']=='titan' and __debug__
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    name=sys.argv[1]
    assert name in ('A1C','A2C')
    with p4.speed.fast():
        drift=mechanics(name)
        print('historical sequence check',drift,flush=True)
        seed=int(sys.argv[2])
        result=simple(name,seed)
    result.update(name=name,probe=sha(Path(__file__)),max_logp_error=drift,when=time.time())
    write(ROOT/'meta'/f'{name}-probe-{seed}.json',result)
    print(result,flush=True)
    assert result['passed']

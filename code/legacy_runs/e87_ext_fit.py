"""GPU learner for E87-P3. Only release updated policies after a full, verified on-policy batch."""
import copy,time,sys,os,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from e87_ext_roll import ROOT,ARMS,networks,save,sha,read,write,rmappo,dac

def tensor(x):
    return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def step(loss,opt,params):
    assert torch.isfinite(loss).all()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step()

class PPO:
    def __init__(self,a,c):
        self.actor=a
        self.critic=c
        self.params=list(a.parameters())+list(c.parameters())
        self.opt=torch.optim.Adam(self.params,lr=3e-4,eps=1e-5)
    def update(self,rolls,steps):
        n=len(rolls)
        X=torch.nn.utils.rnn.pad_sequence([tensor(x) for x,r in rolls])
        R=torch.nn.utils.rnn.pad_sequence([tensor(r) for x,r in rolls])
        T=len(R)
        good=torch.arange(T,device='cuda')[:,None]<torch.tensor([len(r) for x,r in rolls],device='cuda')
        def flat(x):return x.reshape(-1,x.shape[-1])
        def init(k):
            mask=torch.ones(T,k,1,device='cuda')
            mask[0]=0
            return torch.zeros(k,1,64,device='cuda'),flat(mask)
        def values(idx):
            h,m=init(len(idx))
            return self.critic(X[:,idx,:,:296].reshape(-1,592),h,m)[0].reshape(T,-1)
        with torch.no_grad():
            # Check the whole rollout before the first optimizer step changes the policy.
            h,m=init(n*2)
            z=flat(X)
            mask=good.flatten().repeat_interleave(2)
            replay,_=self.actor.evaluate_actions(z[:,:296],h,z[:,296:298],m,active_masks=mask.float()[:,None])
            error=(replay.flatten()-z[:,298])[mask].abs().max().item()
            assert error<.003,error
            print("pre-update max logp difference",error)
            value=values(list(range(n)))*good
            nxt=torch.cat([value[1:],torch.zeros_like(value[:1])])
            delta=(R+.99*nxt-value)*good
            adv=delta.clone()
            for t in reversed(range(T-1)):
                adv[t]+=.99*.95*adv[t+1]
            target=value+adv
            adv=(adv-adv[good].mean())/(adv[good].std()+1e-6)
        losses=[]
        for epoch in range(8):
            for idx in torch.randperm(n).chunk(3):
                idx=idx.tolist()
                h,m=init(len(idx)*2)
                data=flat(X[:,idx])
                ok=good[:,idx]
                mask=ok.flatten().repeat_interleave(2)
                logp,entropy=self.actor.evaluate_actions(data[:,:296],h,data[:,296:298],m,active_masks=mask.float()[:,None])
                diff=(logp.flatten()-data[:,298])[mask]
                ratio=diff.exp()
                A=adv[:,idx][ok].repeat_interleave(2)
                policy=-torch.minimum(ratio*A,ratio.clamp(.8,1.2)*A).mean()
                pred=values(idx)[ok]
                value_loss=F.smooth_l1_loss(pred,target[:,idx][ok])
                loss=policy+.5*value_loss-.01*entropy
                step(loss,self.opt,self.params)
                losses.append([policy.item(),value_loss.item(),entropy.item()])
        return np.mean(losses,axis=0).tolist()

class DDQN:
    def __init__(self,a,c):
        self.actor=a
        self.critic=copy.deepcopy(a).eval()
        self.opt=torch.optim.Adam(a.parameters(),lr=3e-5)
        self.replay=[]
        self.prior=np.zeros(1000000)
        self.updates=0
    def update(self,rolls,steps):
        before=len(self.replay)
        for x,r in rolls:
            for p in (0,1):
                times=np.flatnonzero(x[:,p,9]>=0)
                for i,t in enumerate(times):
                    u=times[i+1] if i+1<len(times) else len(r)
                    # No learned decision while the deterministic scan is active.
                    reward=np.dot(r[t:u],.99**np.arange(u-t))
                    nxt=x[u,p,:9] if u<len(r) else np.zeros(9)
                    self.replay.append(np.r_[x[t,p],reward,nxt,.99**(u-t) if u<len(r) else 0.].astype('f'))
        size=len(self.replay)
        assert 0<size<=len(self.prior)
        self.prior[before:size]=max(1.,self.prior[:before].max(initial=0))
        data=tensor(np.stack(self.replay))
        losses=[]
        for _ in range(max(1,(size-before)//2)):
            if self.updates%1000==0:self.critic.load_state_dict(self.actor.state_dict())
            prob=self.prior[:size]**.6
            prob/=prob.sum()
            idx=np.random.choice(size,128,p=prob)
            iw=tensor((size*prob[idx])**(-min(1.,.4+.6*steps/1000000)))
            z=data[idx]
            q,att=self.actor(z[:,:9])
            with torch.no_grad():
                act=self.actor(z[:,11:20])[0].argmax(1,keepdim=True)
                tgt=z[:,10]+z[:,20]*self.critic(z[:,11:20])[0].gather(1,act).flatten()
                past=self.critic(z[:,:9])[1]
            err=q.gather(1,z[:,9:10].long()).flatten()-tgt
            self.prior[idx]=err.detach().abs().cpu().numpy()+1e-4
            kl=F.kl_div(att.clamp_min(1e-9).log(),past,reduction='batchmean')
            loss=(err.square()*iw/iw.max()).mean()+.05*kl
            step(loss,self.opt,self.actor.parameters())
            self.updates+=1
            losses.append(loss.item())
        return [float(np.mean(losses)),size,self.updates]

def fit(arm,seed,goal):
    torch.manual_seed(seed)
    np.random.seed(seed)
    path=ROOT/arm/str(seed)
    while not (path/'policy_00000.pt').exists():time.sleep(1)
    net,c=networks(arm,'cuda')
    def load(f):
        return torch.load(f,map_location='cpu',weights_only=True)
    net.load_state_dict(load(path/'policy_00000.pt')['actor'])
    if arm=='A5':
        from e87_ntelocal import Supervisor
        cls=Supervisor
    elif arm=='A6':
        from e87_psto_train import Trainer
        cls=Trainer
    else:cls=PPO if c is not None else DDQN
    obj=cls(net,c)
    batch=steps=0
    resume=path/'resume.pt'
    def publish():
        target=path/f'policy_{batch:05}.pt'
        current={k:v.detach().cpu() for k,v in net.state_dict().items()}
        if not target.exists():
            schema,rev={'A1':('e87-local-mappo-v1',rmappo.REVISION),'A2':(rmappo.SCHEMA,rmappo.REVISION),
                        'A3':('e87-local-dac-v1',dac.REVISION),'A4':('e87-local-dac-v1',dac.REVISION),
                        'A5':('e87-local-tree-v1','adaptation-v1'),'A6':('e87-ground-psto-v1','764e2a156f4f74fc3d24a25dfaa6871c57ec7944')}[arm]
            save(target,dict(actor=current,seed=seed,arm=arm,steps=steps,schema=schema,revision=rev))
        else:
            chk=load(target)['actor']
            assert all(torch.equal(v,chk[k]) for k,v in current.items())
    if resume.exists():
        state=load(resume)
        batch,steps=state['batch'],state['steps']
        net.load_state_dict(state['actor'])
        if obj.critic is not None: obj.critic.load_state_dict(state['critic'])
        obj.opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state(state['gpu'])
        s=state['numpy']
        np.random.set_state((s[0],np.array(s[1],dtype=np.uint32),*s[2:]))
        if 'replay' in state:
            obj.replay=list(state['replay'].numpy())
            obj.prior[:len(obj.replay)]=state['prior'].numpy()
            obj.updates=state['updates']
        publish()
    print(arm,seed,torch.cuda.get_device_name(),steps)
    while steps<goal:
        ready=path/'ready'/f'{batch:05}.json'
        while not ready.exists():time.sleep(.5)
        s=read(ready)
        assert s['batch']==batch and s['n']==ARMS[arm] and s['hash']==sha(path/f'policy_{batch:05}.pt')
        rolls=[]
        for j in range(s['n']):
            with np.load(path/'data'/f'{batch:05}_{j:02}.npz') as f:
                assert str(f['hash'])==s['hash'] and int(f['seed'])==seed
                rolls.append((f['x'],f['r']))
        assert steps+sum(len(r) for x,r in rolls)==s['steps']
        steps=s['steps']
        old=[p.detach().clone() for p in net.parameters()]
        info=obj.update(rolls,steps)
        change=sum((p.detach()-prev).square().sum() for p,prev in zip(net.parameters(),old)).sqrt().item()
        assert 0<change<1.e5 and np.isfinite(info).all()
        batch+=1
        ns=np.random.get_state()
        state=dict(actor=net.state_dict(),critic=obj.critic.state_dict() if obj.critic is not None else None,
                   optimizer=obj.opt.state_dict(),batch=batch,steps=steps,rng=torch.get_rng_state(),
                   numpy=(ns[0],ns[1].tolist(),*ns[2:]),gpu=torch.cuda.get_rng_state())
        if hasattr(obj,'replay'):
            state.update(replay=torch.from_numpy(np.stack(obj.replay)),prior=torch.from_numpy(obj.prior[:len(obj.replay)]),updates=obj.updates)
        save(resume,state)
        publish()
        row=dict(time=time.time(),arm=arm,seed=seed,steps=steps,goal=goal,batch=batch,loss_stats=info,
                 parameter_change=change,complete=bool(steps>=goal))
        write(path/'fit.json',row)
        print(time.ctime(),row)

if __name__=='__main__':
    torch.set_num_threads(1)
    fit(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

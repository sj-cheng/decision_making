"""Ground PSTO pilot, author encoder/Beta/predictor. Centralized critic and PPO on paired local inputs."""
import ast
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from e87_p1.methods import SOURCES
from e87_r_maps import sha
from e87_p1.psto.adapter import PstoAdapter,visible_target

def originals():
    scope=dict(torch=torch,nn=nn,__name__='psto_ground')
    for file,digest in [('models/model.py','4dce4167c9269e44c543fe1086fd11d550aaaa9b381b67564ea72579a9478eb5'),
                        ('lstm.py','a908690107bbeeed20cf60b1248d1dac92d0152190e9dc35b561df2ebd270c8d'),
                        ('nav_utils.py','ea9bbc97222c792c997e65cd5ddb6f7da371eccbe77ece2f71d26e8fc4b6ac9d')]:
        path=SOURCES/'psto'/file
        assert sha(path)==digest
        tree=ast.parse(path.read_text())
        if file=='nav_utils.py':
            tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BetaActor']
        exec(compile(tree,str(path),'exec'),scope)
    return scope['FullModel'](),scope['BetaActor'](2,48),scope['TrajectoryPredictor'](4,64,30)

class Ground(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder,self.beta,self.lstm=originals()
    def distribution(self,x):
        a,b=self.beta(self.encoder(x[:,:1440].reshape(-1,2,6,120),x[:,1440:1453]))
        return torch.distributions.Beta(a,b)
    def controller(self,buf,evaluation):
        def policy(image,state):
            x=np.r_[image.ravel(),state].astype('f')
            dist=self.distribution(torch.from_numpy(x[None]))
            u=(dist.mode if evaluation else dist.sample()).clamp(1e-6,1-1e-6)
            lp=dist.log_prob(u).sum().item()
            action=u[0].numpy()
            buf.append(np.r_[x,action,lp,history.ravel(),len(ctrl.history),-1].astype('f'))
            return action
        def predictor(h):
            history[:len(h)]=h
            return self.lstm(torch.from_numpy(h[None])).reshape(10,3)[:,:2].numpy()
        history=np.zeros((10,4),dtype='f')
        ctrl=PstoAdapter(policy,predictor)
        def call(v):
            history.fill(0.)
            t=visible_target(v)
            result=ctrl.propose(v)
            if t is not None:buf[-1][-1]=t.id
            return result
        return call

def supervised(x,history,events):
    # Future positions are training labels only, never passed to propose().
    target=np.zeros((*x.shape[:2],30),dtype='f')
    t_end=[len(x),len(x)]
    for ev in events:t_end[ev['evader']]=int(ev['time'])
    for i in range(len(x)):
        for p in (0,1):
            j=int(x[i,p,-1])
            if j<0 or i+10>t_end[j]:
                x[i,p,-1]=-1
                continue
            target[i,p].reshape(10,3)[:,:2]=history[(i+1)*100:(i+11)*100:100,j,0]
    return np.concatenate([x,target],axis=2)

class Trainer:
    def __init__(self,a,c):
        # Disable action-head dropout in both collection and ratio evaluation.
        self.actor=a.eval()
        self.actor.lstm.train()  # cuDNN needs training mode for predictor backprop. Beta head stays deterministic.
        self.critic=nn.Sequential(nn.Linear(2906,128),nn.LayerNorm(128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1)).cuda()
        self.params=list(a.parameters())+list(self.critic.parameters())
        self.opt=torch.optim.AdamW(self.params,lr=2e-4)
    def update(self,rolls,steps):
        x=torch.tensor(np.concatenate([x for x,r in rolls]),device='cuda')
        z=x.flatten(0,1)
        cent=x[:,:,:1453].flatten(1)
        with torch.no_grad():
            v=self.critic(cent).flatten()
            adv=[]
            start=0
            for _,r in rolls:
                b=v[start:start+len(r)]
                delta=torch.tensor(r,device='cuda')+.99*F.pad(b[1:],(0,1))-b
                for t in range(len(r)-2,-1,-1):delta[t]+=.99*.95*delta[t+1]
                adv.append(delta)
                start+=len(r)
            adv=torch.cat(adv)
            target=v+adv
            adv=(adv-adv.mean())/(adv.std()+1e-6)
            diff=(self.actor.distribution(z).log_prob(z[:,1453:1455]).sum(1)-z[:,1455]).abs().max().item()
            assert diff<.005,diff
        stats=[]
        for epoch in range(6):
            for inds in torch.randperm(len(x),device='cuda').chunk(4):
                data=x[inds].flatten(0,1)
                dist=self.actor.distribution(data)
                r=(dist.log_prob(data[:,1453:1455]).sum(1)-data[:,1455]).exp()
                A=adv[inds].repeat_interleave(2)
                pol=-torch.minimum(A*r,A*r.clamp(.8,1.2)).mean()-.01*dist.entropy().sum(1).mean()
                val=F.smooth_l1_loss(self.critic(cent[inds]).flatten(),target[inds])
                examples=data[data[:,1497]>=0]
                pred=pol.new_zeros(())
                if len(examples):
                    lengths=examples[:,1496]
                    assert lengths.min()>=1 and lengths.max()<=10
                    mask=torch.arange(10,device='cuda')[None]<lengths[:,None]
                    future=self.actor.lstm(examples[:,1456:1496].reshape(-1,10,4),mask)
                    pred=F.smooth_l1_loss(future,examples[:,1498:])
                loss=pol+.5*val+.25*pred
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
                self.opt.step()
                stats.append([pol.item(),val.item(),pred.item()])
        return np.mean(stats,axis=0).tolist()

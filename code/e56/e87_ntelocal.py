"""E87 A5 pilot. Local Python adaptation of progressively widened search and neural distillation.
The forward model predicts joint motion locally. Ground-truth physics is confined to the rollout environment.
"""
import numpy as np
import torch
from torch import nn
from e87_p1.nte import encode,decode
from e87_p1.nte.author import search_root
from e87_p1_search import bounded_direction

class Network(nn.Module):
    def __init__(self):
        super().__init__()
        def branch(): return nn.Sequential(nn.Linear(5,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU())
        self.attack=branch()
        self.partner=branch()
        self.trunk=nn.Sequential(nn.Linear(104,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,5))
    def forward(self,x):
        def encode_set(net,z):
            return (net(z[...,:5])*z[...,5:]).sum(dim=1)
        z=x[:,40:].reshape(-1,3,6)
        out=self.trunk(torch.cat([x[:,:40],encode_set(self.attack,z[:,:2]),encode_set(self.partner,z[:,2:])],1))
        return out[:,:2].tanh()*1.5,out[:,2:4].clamp(-2.,.5),out[:,4]

def limit(x,r):
    return x*min(1.,r/max(1.e-8,np.linalg.norm(x)))

def features(s,ego,view):
    x=np.zeros(58,dtype='f')
    x[:8]=[*s[ego,:2]/10,*s[ego,2:4]/1.5,*view.acceleration/1.5,view.time/80.,len(view.captured)/2]
    x[8:40]=view.scan_ranges.reshape(32,-1).min(axis=1)/10.
    for k,i in enumerate((0,1,5-ego)):
        if s[i,5]>0:
            x[40+k*6:46+k*6]=[*(s[i,:2]-s[ego,:2])/20,*((s[i,2:4]-s[ego,2:4])/3),s[i,4]/10.,1.]
    return x

class Node:
    def __init__(self,s,act=None,reward=0.):
        self.s=s
        self.act=act
        self.reward=reward
        self.visits=0
        self.score=0.
        self.children=[]

def search(v,net,rng,explore):
    obs=encode(v)
    root,ego=search_root(obs)
    s=root[:24].astype(float).reshape(4,6)
    s[s[:,4]>2.5,5]=0.
    s[:,:2]=np.clip(s[:,:2]+s[:,2:4]*s[:,4,None],-9,9)
    initial=features(s,ego,v)
    mu,logstd,_=net(torch.from_numpy(initial[None]))
    mu=mu[0].numpy()
    sd=logstd[0].exp().numpy()
    points=v.points
    contacts=v.detections
    if len(contacts):
        # Do not assign ground-truth identities to anonymous obstacle returns.
        known=s[s[:,5]>0,:2]
        contacts=contacts[np.linalg.norm(contacts[:,None]-known,axis=2).min(axis=1)>.35]
    scanning=bounded_direction(v)
    def close(a,b,cloud,threshold):
        if len(cloud)==0:return False
        delta=b-a
        u=np.clip((cloud-a)@delta/max(1e-8,delta@delta),0.,1.)
        d=cloud-a-u[:,None]*delta
        return (d*d).sum(axis=1).min()<threshold**2
    def move(parent,turn):
        s=parent.s
        active=[i for i in (0,1) if s[i,5]>0]
        team=[i for i in (2,3) if s[i,5]>0]
        new=s.copy()
        penalty=0.
        joint=np.zeros((4,2))
        for i in team+active:
            others=active if i>=2 else team
            if others:
                j=min(others,key=lambda k:np.linalg.norm(s[i,:2]-s[k,:2]))
                d=(s[j,:2]-s[i,:2])*(1 if i>=2 else -1)
            else: d=scanning
            speed=1.125 if i>=2 else 1.5
            a=limit(d*10,speed)-s[i,2:4]
            if i==turn: a=a+rng.normal(0,.88,size=2)
            if i==ego and parent is top and rng.random()>.45+explore*.55:
                a=mu+sd*rng.normal(size=2)
            a=limit(a,1.5)
            joint[i]=a
            vel=limit(s[i,2:4]+a,speed)
            p=s[i,:2]+.5*(vel+s[i,2:4])
            if np.abs(p).max()>9 or close(s[i,:2],p,points,.3) or close(s[i,:2],p,contacts,.6):
                if i==ego: penalty+=.35
                new[i,2:4]=0.
            else:
                new[i,:2]=p
                new[i,2:4]=vel
        gain=0.
        for i in team+active:
            for j in team+active:
                if i>=j:continue
                if close(s[i,:2]-s[j,:2],new[i,:2]-new[j,:2],np.zeros((1,2)),.60) and ego in (i,j):
                    penalty+=.45
        for j in active:
            d=min(np.linalg.norm(new[i,:2]-new[j,:2]) for i in team)
            prev=min(np.linalg.norm(s[i,:2]-s[j,:2]) for i in team)
            gain+=.14*(prev-d)
            if any(np.linalg.norm(new[i,:2]-new[j,:2])<1 and not close(new[i,:2],new[j,:2],points,.06) for i in team):
                gain+=2.
                new[j,5]=-1
                new[j,2:4]=0.
        if not active:gain+=.05*(new[ego,:2]-s[ego,:2])@scanning
        return Node(new,joint,gain-penalty)
    top=Node(s)
    for _ in range(32):
        node=top
        path=[node]
        for d in range(5):
            turn=(ego+d)%4
            if node.s[turn,5]<=0:turn=ego
            if len(node.children)<=np.ceil(1.2*node.visits**.45):
                child=move(node,turn)
                node.children.append(child)
                node=child
                path.append(node)
                break
            sign=1 if turn>=2 else -1
            node=max(node.children,key=lambda c:sign*c.score/c.visits+.6*np.sqrt(node.visits**.5/c.visits))
            path.append(node)
            if (node.s[:2,5]<0).all():break
        g=0.
        if explore<1. and not (node.s[:2,5]<0).all():
            leaf=features(node.s,ego,v)
            g=.18*(1-explore)*float(net(torch.from_numpy(leaf[None]))[-1].clamp(-3,6).item())
        for item in reversed(path):
            g=item.reward+.99*g
            item.visits+=1
            item.score+=g
    best=max(top.children,key=lambda c:(c.visits,c.score/c.visits))
    return initial,best.act[ego]

def decision(net,v,rng,explore):
    x,a=search(v,net,rng,explore)
    return np.r_[x,a].astype('f'),decode(v,a)

class Supervisor:
    def __init__(self,a,c):
        self.actor=a
        self.critic=None
        self.opt=torch.optim.Adam(a.parameters(),lr=.0003)
    def update(self,rolls,steps):
        examples=[]
        for x,r in rolls:
            g=0.
            for t in range(len(r)-1,-1,-1):
                g=.99*g+r[t]
                examples.extend(np.c_[x[t],np.full(2,g)])
        z=torch.as_tensor(np.asarray(examples),device='cuda',dtype=torch.float32)
        metrics=[]
        for _ in range(5):
            for b in torch.randperm(len(z),device='cuda').split(256):
                y=z[b]
                mu,sd,val=self.actor(y[:,:58])
                policy=(.5*((y[:,58:60]-mu)/sd.exp()).square()+sd).mean()
                value=nn.functional.smooth_l1_loss(val,y[:,60])
                loss=policy+.25*value
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(),1.,error_if_nonfinite=True)
                self.opt.step()
                metrics.append([policy.item(),value.item()])
        return np.mean(metrics,axis=0).tolist()

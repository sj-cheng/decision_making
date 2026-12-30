"""E87 development protocols. Never give a policy access to trace diagnostics."""
import struct
from dataclasses import replace
import numpy as np
import torch
from e87_base import Content
from e87_encoder import encoder

STRIDES={'D1':20,'D2':10,'D3':1,'D4':5,'D5':2,'D6':1,'D7':1,'D8':1}
MODE={'B1':'A1','B2':'A2','B3':'A4','B4':'A1','B5':'A2','B6':'A4'}
# Fixed payload, including a reserved intent slot when absent. Excludes transport headers.
WIRE=struct.Struct('<BId7dBB')

class Experiment(Content):
    def __init__(self,arm,ps,c,seed):
        g=MODE.get(arm,arm)
        super().__init__('plain',ps,c,seed,0 if g=='A1' else STRIDES.get(g,2))
        self.mode=g
        self.seed=seed
        self.received=[]
        self.packets=[]
        self.previous={}
        self.change={}
        self.goals=[]
        self.curves=[]
        self.prev_window={}

    def begin(self,t,obs,plans):
        # E86-C12 uses five positions reconstructed from the local polynomial.
        # The same reconstruction is applied independently for each sender.
        from solvers.e50_distributed_geometry import evaluate_minco_endpoint
        for i,o in obs.items():
            plan=plans[i]
            path=evaluate_minco_endpoint(o.pose,plan.endpoint,duration=plan.duration,
                start_velocity=o.velocity,start_acceleration=o.acceleration,
                pass_through=plan.pass_through)['positions']
            if i in self.motions:
                prev=self.motions[i]
                indices=np.arange(10,51,10)
                self.change[i]=np.linalg.norm(prev[np.minimum(len(prev)-1,50+indices)]-
                                path[np.minimum(len(path)-1,indices)],axis=1).mean()
            else:self.change[i]=0.
            self.motions[i]=path
        self.goals.append([self.ps[i].goal.copy() for i in (0,1)])
        self.curves.append([self.motions[i][np.minimum(len(self.motions[i])-1,np.arange(0,101,5))] for i in (0,1)])

    def code(self,i,msg,k,window):
        g=self.mode
        if g=='A2':return None
        if g=='A3':return self.ps[i].goal.copy()
        if g=='A5':return msg.intent
        if g=='A6':return msg.pose+.6*msg.velocity
        if g=='A7':return window[2]
        if g=='A8':return msg.pose
        if g=='C1':return np.average(window,axis=0,weights=[5,4,3,2,1])
        if g=='C2':return np.average(window,axis=0,weights=[1,2,3,4,5])
        if g=='C3':
            # Shift the horizon to the next known 1 Hz decision boundary.
            path=self.motions[i]
            return path[np.minimum(len(path)-1,np.arange(60,101,10))].mean(0)
        if g=='C4':
            # Only the planned prefix before replanning, with no future observations.
            path=self.motions[i]
            return path[np.minimum(len(path)-1,np.arange(5*k+1,51))].mean(0)
        if g=='C5':
            return np.average(window,axis=0,weights=np.exp(-min(8.,self.change[i]*3)*np.arange(1,6)/5))
        if g=='C6':
            # Project the summary onto a speed/acceleration reachable disk at 0.6 s.
            h=.6
            dv=window.mean(0)-msg.pose-h*msg.velocity
            delta=h*msg.velocity+dv*min(1.,.5*1.5*h*h/max(1e-9,np.linalg.norm(dv)))
            return msg.pose+delta*min(1.,1.5*h/max(1e-9,np.linalg.norm(delta)))
        if g=='C8':
            z=torch.as_tensor(window-msg.pose,dtype=torch.float32)
            return msg.pose+encoder(self.seed)(z[None])[0].numpy()
        assert g in ('A4','C7',*STRIDES)
        return window.mean(0)

    def publish(self,i,msg,tick):
        g=self.mode
        k=tick%10
        path=self.motions[i]
        window=path[np.minimum(len(path)-1,5*k+np.arange(10,51,10))]
        intent=self.code(i,msg,k,window)
        prev=self.last.get(i)
        send=g!='D3' or k==9
        if g in ('D7','D8') and prev is not None:
            elapsed=tick-round(prev.timestamp*10)
            if g=='D7':
                # Compare five relative-horizon positions with the last transmitted window.
                old=self.prev_window[i]
                change=np.linalg.norm(old-window,axis=1).mean()
            else:change=np.linalg.norm(intent-prev.intent)
            send=elapsed>=20 or prev.captured!=msg.captured or change>=.5
        if not send:
            self.sent-=1
            return
        msg=replace(msg,intent=intent,beliefs=())
        mask=sum(1<<a for a in msg.captured)
        xy=intent if intent is not None else np.zeros(2)
        wire=WIRE.pack(i,msg.seq,msg.timestamp,*msg.pose,*msg.velocity,msg.heading,*xy,mask,intent is not None)
        self.packets.append(wire)
        self.prev_window[i]=window.copy()
        self.last[i]=msg
        self.queue.append((tick+1,msg))

    def receive(self,i,cycle):
        items=super().receive(i,cycle)
        if not items:return ()
        msg=items[0]
        assert msg.sender_id==1-i and not msg.beliefs and msg.timestamp<cycle
        alpha=1.
        if self.mode=='C7':
            # Trust recent reports that agree with motion from the previous packet.
            prev=self.previous.get(i)
            residual=0.
            if prev is not None:
                residual=np.linalg.norm(msg.pose-prev.pose-(msg.timestamp-prev.timestamp)*prev.velocity)
            alpha=np.exp(-2*residual-(cycle-msg.timestamp))
            msg=replace(msg,intent=alpha*msg.intent+(1-alpha)*(msg.pose+.6*msg.velocity))
        self.previous[i]=msg
        self.received.append([cycle,i,msg.seq,cycle-msg.timestamp,alpha,
                              *(msg.intent if msg.intent is not None else [0.,0.])])
        return (msg,)

    def check(self,n):
        assert self.frames==20*n and len(self.packets)==self.sent
        if self.mode=='A1':
            assert not self.sent and not self.received
        else:
            assert len(self.received)==2*(n-1)
            if self.mode not in ('D7','D8'):
                start=9 if self.mode=='D3' else 0
                stride=10 if start else self.stride
                assert self.sent==2*len(range(start,10*n,stride))
                ages=[(10*t-start-(10*t-1-start)//stride*stride)/10 for t in range(1,n) for i in (0,1)]
                np.testing.assert_allclose(self.ages,ages,atol=1e-6)
        return dict(packets=self.sent,bytes_sent=len(self.packets)*WIRE.size,
            mean_age=float(np.mean(self.ages)) if self.ages else None,
            subcycle_cpu_s=self.elapsed)

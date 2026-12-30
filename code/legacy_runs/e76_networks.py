"""E76 local policies, paired joint interventions, and matched 200-start tests."""
import fcntl
import os
import sys
import time
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import e75_value_exploration as prior
import e71a_parallel as chunks
import e69_reacquisition as reachable

camp=prior.campaign
b=prior.b
a=b.a
base=a.base
OUT=b.OUT.parents[1]/'e76'/b.OUT.name
SEEDS=(761,762,763)
TAGS=[f'{k}_{goal}_{s}' for k in ('mlp','gru','transformer') for goal in ('teacher','return') for s in SEEDS]
VALUES=[f'{k}_{goal}_{s}' for k in ('point','attention') for goal in ('absolute','advantage') for s in SEEDS]
GEN=[f'{k}_motion_{s}' for k in ('proposal','diff') for s in SEEDS]
PAD=32
read,save=a.read,a.save


def worlds():
    seen={c['map_hash'] for c in b.cases()+read(prior.OUT/'cases.json')}
    parts=[]
    for split,seed in [('development',76001),('blind',76002)]:
        cs=b.cases(OUT/split,seed,20,'e76'+split[:1],seen,starts_per_layout=10)
        hashes={c['map_hash'] for c in cs}
        assert len(cs)==200 and len(hashes)==20 and seen.isdisjoint(hashes)
        seen.update(hashes)
        parts.append(cs)
    return parts


def simulate(c,p,direct=False,**extra):
    cfg=base.settings()
    if direct:
        cfg.pop('search_experiment')
        cfg.update(direct_policy=p,pursuer_structure='local')
    else:
        cfg.update(team_planner=p,search_experiment=p.driver)
    with TemporaryDirectory(dir=OUT/'scratch') as tmp:
        return base.geometry.old.play_with_opponent(c,Path(tmp),**cfg,**extra)


class Driver(b.Planner):
    def __init__(self,c,budget=8,tag=None,force=None,sample=False):
        super().__init__(('set',budget,b.SEED),c)
        self.tag=tag
        self.value_only=tag is not None and tag.split("_")[0] in ("point","attention")
        self.independent_actions=bool(tag and not self.value_only)
        self.force=force or {}
        self.applied=[]
        self.sample=sample
        self.menus={}
        self.records=[]
        if tag:
            self.net=load(tag)

    def score_feasible(self,root,rows):
        x=np.stack([camp.state_action(root,k,r) for k,r in zip(root.children,rows)])
        self.menus[root.obs.agent_id]=x
        if self.value_only:
            with torch.inference_mode():
                z=self.net(None,torch.from_numpy(x)[None])[0].numpy()
            for row,delta in zip(rows,.3*np.tanh(z-z.mean())):
                row['value']+=float(delta)

    def __call__(self,obs,ctrls,world):
        self.menus.clear()
        plans,stats=super().__call__(obs,ctrls,world)
        record=[]
        for i,o in obs.items():
            start=time.perf_counter()
            rows=ctrls[i].last_search['root']
            x=self.menus.get(i)
            h=self.memory[i].sequence(o.cycle)
            j=plans[i].candidate_id
            if x is None or j<0:
                record.append((h,np.empty((0,62),np.float32),-1,-1,0.))
                continue
            assert len(rows)==len(x)<=PAD
            original=j
            lp=0.
            if self.independent_actions:
                with torch.inference_mode():
                    z=self.net(torch.from_numpy(h)[None],torch.from_numpy(x)[None])[0]
                    dist=torch.distributions.Categorical(logits=z)
                    j=int(dist.sample() if self.sample else z.argmax())
                    lp=float(dist.log_prob(torch.tensor(j)))
            if (o.cycle,i) in self.force:
                j,ref=self.force[o.cycle,i]
                np.testing.assert_allclose(x[j],ref,atol=1e-5,rtol=0)
                self.applied.append((o.cycle,i))
            if self.tag or (o.cycle,i) in self.force:
                r=rows[j]
                pt=np.asarray(r['endpoint'])
                plans[i]=replace(plans[i],candidate_id=j,action=pt-o.pose,endpoint=pt,duration=r['duration'],
                                 pass_through=r['pass_through'],value=r['value'])
            record.append((h,x,original,j,lp))
            stats['agent_planning_ms'][str(i)]+=1000*(time.perf_counter()-start)
        self.records.append(record)
        return plans,stats


def packed(record):
    h,x,teacher,j,lp=record
    menu=np.zeros((PAD,62),np.float32)
    menu[:len(x)]=x
    return h,menu,len(x),teacher,j,lp


def archive(path,rows,**extra):
    arrays=list(zip(*(packed(r) for r in rows)))
    base.dump_rows(path,**dict(zip(('h','x','n','teacher','j','lp'),map(np.asarray,arrays))),**extra)


def collect(c):
    path=OUT/'menus'/(c['case']+'.npz')
    if path.exists():return
    # Wider teacher menus deliberately unpruned within the inherited shortlist; high cap measured per root.
    p=Driver(c,24)
    tr=simulate(c,p)
    result=base.geometry.outcome(tr)
    rows=[r for cycle in p.records for r in cycle]
    archive(path,rows,double=result['captures']==2)
    choices=[t for t,rr in enumerate(p.records) if all(len(x)>=2 and j>=0 for _,x,j,_,_ in rr)]
    rng=np.random.default_rng(c['seed']+760)
    groups=[]
    for window in ([t for t in choices if t<result['first']],[t for t in choices if t>=result['first']]):
        if not window:continue
        t=int(rng.choice(window))
        alt=[]
        for _,x,j,_,_ in p.records[t]:
            rest=[k for k in range(len(x)) if k!=j and np.linalg.norm(x[k,:2]-x[j,:2])>.05]
            if not rest:break
            alt.append(int(rng.choice(rest)))
        if len(alt)<2:continue
        outcomes=[]
        for bits in ((0,0),(1,0),(0,1),(1,1)):
            if not any(bits):
                outcomes.append(result['captures']);continue
            force={(t,i):(alt[i],p.records[t][i][1][alt[i]]) for i in range(2) if bits[i]}
            q=Driver(c,24,force=force)
            y=simulate(c,q)
            assert set(q.applied)==set(force)
            outcomes.append(base.geometry.outcome(y)['captures'])
        groups.append(dict(t=t,alt=alt,captures=outcomes))
    save(OUT/'joint'/(c['case']+'.json'),groups)


def datajob(c):
    path=OUT/'menus'/(c['case']+'.npz')
    if path.exists() and not (OUT/'joint'/(c['case']+'.json')).exists():
        # The menu file is committed before its continuations. Recreate on resume.
        path.unlink()
    collect(c)


def run_pool(fn,jobs,workers,label):
    with ProcessPoolExecutor(min(workers,len(jobs))) as pool:
        fs=[pool.submit(fn,x) for x in jobs]
        for n,f in enumerate(as_completed(fs),1):
            f.result()
            save(OUT/(label+'_progress.json'),dict(done=n,total=len(fs)))


def evaluation(job):
    split,arm,c=job
    dest=OUT/split/'results'/arm/(c['case']+'.json')
    if dest.exists():return
    torch.manual_seed(c['seed'])
    if arm in ('set8','random12'):
        p=b.Planner(('set',8,b.SEED) if arm=='set8' else ('feas_random',12,b.SEED),c)
    elif arm.startswith('speed_'):
        from e76_followup import FastPolicy, BudgetDriver
        p=FastPolicy() if arm=='speed_direct' else BudgetDriver(c,arm)
    elif arm.split('_')[0] in ('proposal','diff'):
        p=MotionPolicy(arm)
    else:
        p=Driver(c,8,tag=arm)
    tr=simulate(c,p,direct=isinstance(p,MotionPolicy) or arm=='speed_direct')
    latency=[s['sensor_stats'][i]['local_decision_ms']+s['sensor_stats'][i]['message_ms']+
             s['coordination'].get('agent_planning_ms',{}).get(i,0.)+r['executor_ms']
             for s in tr['logs'] for i,r in s['minco'].items()]
    save(dest,dict(case=c['case'],seed=c['seed'],opponent=b.OUT.name,layout=c['layout'],
                   **base.geometry.outcome(tr),latency=latency,
                   team_latency=[s['coordination']['team_decision_ms']+sum(s['sensor_stats'][i]['message_ms']+r['executor_ms']
                       for i,r in s['minco'].items()) for s in tr['logs']],
                   checks=getattr(p,'measurements',[])))


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'scratch').mkdir(exist_ok=True)
    worlds()
    save(OUT/'protocol.json',dict(development=200,blind=200,layouts_per_split=20,starts_per_layout=10,
         seeds=SEEDS,actor=TAGS,value=VALUES,motion=GEN,teacher_check_cap=24,local_check_cap=8,
         horizon=80,opponent=b.OUT.name,selection='per family by seed-mean development doubles then capped time',
         gpu=3,cpu_affinity='0-47,56-103',joint_labels='2x2 same-state interventions, teacher continuation'))


class RankNet(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.embed=nn.Sequential(nn.Linear(62,96),nn.LayerNorm(96),nn.SiLU())
        self.use_history=kind in ('gru','mlp','transformer')
        if self.use_history:
            self.local=nn.Linear(base.STATE_DIM,96)
        if kind=='gru':
            self.history=nn.GRU(96,96,batch_first=True)
        if kind=='transformer':
            self.position=nn.Parameter(torch.zeros(1,4,96))
            self.history=nn.TransformerEncoder(nn.TransformerEncoderLayer(96,4,192,0.,batch_first=True),2)
        if kind=='attention':
            self.attn=nn.MultiheadAttention(96,4,batch_first=True)
        self.score=nn.Sequential(nn.Linear(192 if self.use_history else 96,96),nn.SiLU(),nn.Linear(96,1))

    def forward(self,h,x,mask=None):
        v=self.embed(x)
        if self.kind=='attention':
            v=v+self.attn(v,v,v,key_padding_mask=None if mask is None else ~mask,need_weights=False)[0]
        if self.use_history:
            z=self.local(h)
            if self.kind=='gru':z=self.history(z)[0]
            if self.kind=='transformer':z=self.history(z+self.position)
            v=torch.cat([v,z[:,-1,None].expand(-1,v.shape[1],-1)],-1)
        y=self.score(v).squeeze(-1)
        return y if mask is None else y.masked_fill(~mask,-1e8)


class Proposal(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(4*base.STATE_DIM,256),nn.LayerNorm(256),nn.SiLU(),
                               nn.Linear(256,128),nn.SiLU(),nn.Linear(128,16))
    def forward(self,h):
        return self.net(h.flatten(1)).reshape(-1,4,4).tanh()


def model_for(tag):
    kind=tag.split('_')[0]
    if kind=='proposal':return Proposal()
    if kind=='diff':return chunks.Chunk('diff')
    return RankNet(kind)


def load(tag):
    m=model_for(tag)
    m.load_state_dict(torch.load(OUT/'models'/(tag+'.pt'),weights_only=True,map_location='cpu'))
    return m.eval()


class MotionMenu(nn.Module):
    def __init__(self,tag):
        super().__init__()
        self.tag=tag
        self.net=load(tag)
    def forward(self,h):
        if self.tag.startswith('diff'):
            u=self.net(h.repeat_interleave(4,0))[:,:4].reshape(-1,4,4)
        else:
            u=self.net(h)
        delta=u[:,:,:2]*2.5
        return delta,1.07+.93*u[:,:,2],u[:,:,3],torch.zeros_like(u[:,:,2])


class MotionPolicy(reachable.Student):
    def __init__(self,tag):
        self.model=MotionMenu(tag)
        self.memory=[base.Memory(),base.Memory()]
        self.checked=True
        self.checks=self.fallbacks=0
    def candidate_order(self,obs,delta,duration,logits):
        return np.arange(len(delta))


def actor_data(cases):
    H=[];X=[];T=[];N=[];A=[];W=[]
    for c in cases:
        with np.load(OUT/'menus'/(c['case']+'.npz')) as f:
            h,x,t,n=[f[k] for k in ('h','x','teacher','n')]
        target=t.copy()
        weight=np.ones(len(t),np.float32)
        for g in read(OUT/'joint'/(c['case']+'.json')):
            # Paired returns marginalized equally over the two sampled teammate choices.
            y=(np.asarray(g['captures']).reshape(2,2).T==2).astype(float)
            for i in range(2):
                gain=np.diff(y.mean(axis=1-i))[0]
                row=2*g['t']+i
                if gain>0:target[row]=g['alt'][i]
                if gain:weight[row]=10.
        keep=(n>1)&(t>=0)
        for arr,bucket in zip((h,x,t,n,target,weight),(H,X,T,N,A,W)):bucket.append(arr[keep])
    return [torch.from_numpy(np.concatenate(y)).cuda() for y in (H,X,T,N,A,W)]


def value_data(split, joint=False):
    x,o,w=camp.fit.dataset(split,'scratch')
    if joint:
        xx=[];oo=[]
        for c in camp.fit.TRAIN if split=='train' else base.VALID:
            with np.load(OUT/'menus'/(c['case']+'.npz')) as f:
                menus,teacher=f['x'],f['teacher']
            for g in read(OUT/'joint'/(c['case']+'.json')):
                y=np.asarray(g['captures']).reshape(2,2).T
                for i in (0,1):
                    row=g['t']*2+i
                    for peer in (0,1):
                        xx.append(menus[row,[teacher[row],g['alt'][i]]])
                        counts=y[:,peer] if i==0 else y[peer,:]
                        oo.append([[v,0,0] for v in counts])
        if xx:
            x=torch.cat([x,torch.from_numpy(np.stack(xx)).to(x)])
            o=torch.cat([o,torch.tensor(oo).to(o)])
            w=torch.cat([w,torch.full((len(xx),),.5,device=w.device)])
    sign=(o[:,0,0]==2).float()-(o[:,1,0]==2).float()
    return x,(o[:,:,0]==2).float(),sign,w


def fit(tag):
    path=OUT/'models'/(tag+'.pt')
    if (OUT/'fits'/(tag+'.json')).exists():return
    path.parent.mkdir(parents=True,exist_ok=True)
    kind,objective,seed=tag.split('_')[:3]
    torch.manual_seed(int(seed))
    net=model_for(tag).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0003)
    if tag in GEN:
        train,valid=[[t.cuda() for t in chunks.dataset(cs)] for cs in (base.TRAIN,base.VALID)]
    elif kind in ('point','attention'):
        train,valid=[value_data(s,tag.endswith('_joint')) for s in ('train','valid')]
    else:
        train,valid=[actor_data(cs) for cs in (camp.fit.TRAIN,base.VALID)]

    def loss(data,ix):
        if kind in ('point','attention'):
            x,y,s,w=[v[ix] for v in data]
            z=net(None,x)
            abs_loss=F.binary_cross_entropy_with_logits(z,y,reduction='none').mean(-1)
            if objective=='absolute':return (abs_loss*w).sum()/w.sum()
            p=w*s.abs()
            return (F.softplus(-s*(z[:,0]-z[:,1]))*p).sum()/p.sum().clamp_min(.001)+.1*(abs_loss*w).mean()
        if tag in GEN:
            h,y,m=[v[ix] for v in data]
            if kind=='diff':return chunks.objective(net,h,y,m)
            pred=net(h)
            errors=F.smooth_l1_loss(pred,y[:,None,:4].expand_as(pred),reduction='none').mean(-1)
            return errors.min(-1).values.mean()+.08*errors.mean()
        h,x,t,n,alt,weight=[v[ix] for v in data]
        mask=torch.arange(PAD,device='cuda')[None]<n[:,None]
        z=net(h,x,mask)
        if objective=='teacher':return F.cross_entropy(z,t)
        return (F.cross_entropy(z,alt,reduction='none')*weight).sum()/weight.sum()

    best=float('inf')
    for step in range(1,1801):
        idx=torch.randint(len(train[0]),(64,),device='cuda')
        net.train();opt.zero_grad()
        loss(train,idx).backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if step%100==0 or step==1:
            net.eval()
            with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
                torch.manual_seed(76000)
                v=sum(float(loss(valid,ix))*len(ix) for ix in torch.arange(len(valid[0]),device='cuda').split(128))/len(valid[0])
            if v<best:
                best=v
                chunks.atomic(net.state_dict(),path)
            save(OUT/'training'/(tag+'.json'),dict(step=step,best=best))
    save(OUT/'fits'/(tag+'.json'),dict(validation=best,train=len(train[0]),valid=len(valid[0]),steps=step))


def gpu_queue(tags,slots):
    from concurrent.futures import ThreadPoolExecutor
    def execute(tag):
        log=OUT/'logs'/(tag+'.log')
        log.parent.mkdir(exist_ok=True)
        with log.open('a') as f:
            subprocess.run([sys.executable,__file__,'fit',tag],stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(slots) as pool:list(pool.map(execute,tags))


def metrics(split,tag):
    cs=read(OUT/split/'cases.json')
    rs=[b.paired_record(OUT/split/'results'/tag/(c['case']+'.json'),c) for c in cs]
    ref=[b.paired_record(OUT/split/'results'/'set8'/(c['case']+'.json'),c) for c in cs]
    return dict(double=sum(r['captures']==2 for r in rs),paired=a.paired(rs,ref),
                capped=float(np.mean([r['double'] for r in rs])), collisions=sum(r['collisions'] for r in rs),
                latency_p95=float(np.percentile(np.concatenate([r['latency'] for r in rs]),95)))


def wait_for(path):
    while not path.exists():time.sleep(20)


if __name__=='__main__':
    torch.set_num_threads(1)
    cmd=sys.argv[1]
    if cmd in ('fit','gpu') and os.environ.get('CUDA_VISIBLE_DEVICES')!='3':raise RuntimeError('E76 GPU training requires physical GPU 3')
    if cmd=='fit':fit(sys.argv[2])
    if cmd=='gpu':
        gpu_queue([v for pair in zip(VALUES[:6],GEN) for v in pair]+VALUES[6:],3)
        wait_for(OUT/'joint_done.json')
        gpu_queue(TAGS,3)
        save(OUT/'gpu_done.json',True)
    if cmd=='controls':
        cs=worlds()[0]
        run_pool(evaluation,[('development',k,c) for c in cs for k in ('set8','random12')],20,'controls')
        save(OUT/'controls_done.json',True)
    if cmd=='joint':
        run_pool(datajob,camp.fit.TRAIN+base.VALID,72,'joint')
        save(OUT/'joint_done.json',True)

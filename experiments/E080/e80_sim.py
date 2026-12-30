"""E80 A and D. Receiver-side field masks, plus one-decision paired probes."""
from dataclasses import replace
import sys
from tempfile import TemporaryDirectory
from e80_common import OUT,e,m,a,SEEDS,Path,np,torch,check_splits

CAP,TRACK,MOTION=1,2,4


class Receiver:
    def __init__(self,mask,probe=None):
        self.mask=mask
        self.probe=probe
        self.log={}

    def bits(self,i,t):
        if self.probe and self.probe[:2]==(i,t):
            return self.mask & ~self.probe[2]
        return self.mask

    def __call__(self,i,t,belief,messages):
        bits=self.bits(i,t)
        incoming=tuple(replace(msg,beliefs=msg.beliefs if bits&TRACK else (),
                               captured=msg.captured if bits&CAP else (),map_delta=()) for msg in messages)
        motion=tuple(replace(msg,beliefs=(),captured=(),map_delta=()) for msg in messages) if bits&MOTION else ()
        if self.probe:
            self.log[i,t]=dict(before=belief.payload(),known=sorted(belief.captured),
               packets=[dict(sent=msg.cycle,arrived=msg.cycle+1,tracks=msg.beliefs,
                             captures=msg.captured,intent=msg.intent.tolist()) for msg in messages],mask=bits)
        return incoming,motion


def simulate(c,ps,recv,cycles=80):
    cfg=e.base.settings()
    cfg.update(cycles=cycles,pursuer_structure='local',search_experiment=None,isolated_planners=ps,
               strict_zero_comm=False,peer_period=2,peer_filter=recv)
    with TemporaryDirectory(dir=e.OUT/'scratch') as tmp:
        tr=e.base.geometry.old.play_with_opponent(c,Path(tmp),**cfg)
    assert tr['terminal'] or len(tr['logs'])==cycles
    known=[set(),set()]
    sent=[set(),set()]
    for t,r in enumerate(tr['logs']):
        assert r['delivered']==(2 if t%2 else 0)
        for i in (0,1):
            mask=recv.bits(i,t)
            if t and mask&CAP:known[i].update(sent[1-i])
            assert set(r['sensor_stats'][str(i)]['local_captures'])==known[i]
            h=ps[i].records[t][0][0][-1]
            assert bool(h[262])==bool(t and mask&MOTION)==bool(h[-1])
            if h[-1]:assert abs(h[-2]*12-(1 if t%2 else 2))<1e-5
            if not recv.mask&TRACK:
                assert all(v['source']==i for v in r['beliefs'][str(i)])
        if t%2==0:sent=[x.copy() for x in known]
        for event in r['captures']:
            known[event['pursuer']].add(event['target'])
    return tr


def diagnostic(tr,ps):
    # Ground truth used after rollout for analysis only.
    both=overlap=same=0
    lost=[None,None]
    gaps=[]
    active={0,1}
    snapshots=[]
    for t,r in enumerate(tr['logs']):
        views=[set(r['sensor_stats'][str(i)]['visible_ids']) & active for i in (0,1)]
        overlap+=bool(views[0]&views[1])
        for v in active:
            if v in views[0]|views[1]:
                if lost[v] is not None:gaps.append(t-lost[v])
                lost[v]=None
            elif t and v in snapshots[-1][0]+snapshots[-1][1]:lost[v]=t
        snapshots.append([sorted(v) for v in views])
        if t and len(active)==2:
            xy=np.array(tr['logs'][t-1]['targets'])
            poses=np.array(tr['logs'][t-1]['pursuers'])
            end=np.array([r['plans'][str(i)]['endpoint'] for i in (0,1)])
            gain=np.linalg.norm(poses[:,None]-xy,axis=-1)-np.linalg.norm(end[:,None]-xy,axis=-1)
            if gain.max(1).min()>.05:
                both+=1
                same+=int(len(set(gain.argmax(1)))==1)
        for ev in r['captures']:active.discard(ev['target'])
    return dict(overlap=overlap,approach_both=both,same_approach=same,reacquisition=gaps,
                views=snapshots,unresolved=sum(lost[v] is not None for v in active))


def probe_case(c,drop):
    path=OUT/'probes'/str(drop)/(c['case']+'.json')
    if path.exists():return
    with np.load(m.OUT/'train/menus'/(c['case']+'.npz')) as f:
        h,x,n,j,won=[f[k] for k in ('h','x','n','j','double')]
    # Same receiver and instant for every removal. No filtering on outcome.
    candidates=[(i,t) for t in range(1,len(h)//2,2) for i in (0,1) if j[2*t+i]>=0]
    if not candidates:
        e.save(path,dict(skip=True));return
    i,t=candidates[c['seed']%len(candidates)]
    recv=Receiver(7,(i,t,drop))
    ps={v:m.planner(c) for v in range(2)}
    tr=simulate(c,ps,recv)
    rows=m.records(ps)
    assert len(rows)>=2*t+2
    for u in range(2*t+2):
        if u==2*t+i:continue
        hh,xx,_,jj,_=rows[u]
        assert len(xx)==n[u] and jj==j[u]
        np.testing.assert_allclose(hh,h[u],rtol=0,atol=1e-5)
        np.testing.assert_allclose(xx,x[u,:n[u]],rtol=0,atol=1e-5)
    ix=2*t+i
    hh,xx,_,jj,_=rows[ix]
    old=x[ix,j[ix]]
    changed=bool(jj<0 or not np.allclose(old[[0,1,38,43]],xx[jj,[0,1,38,43]],rtol=0,atol=1e-5))
    r=tr['logs'][t]
    e.save(path,dict(case=c['case'],i=i,t=t,drop=drop,changed=changed,base_double=bool(won),
        packet=recv.log[i,t],after=r['beliefs'][str(i)],base_h=h[ix,-1].tolist(),probe_h=hh[-1].tolist(),
        before_action=old.tolist(),after_action=xx[jj].tolist() if jj>=0 else None,
        **diagnostic(tr,ps),**e.base.geometry.outcome(tr)))


def eval_case(c,name):
    dest=OUT/'results'/name/(c['case']+'.json')
    if dest.exists():return
    if name.startswith('A'):
        ps={i:m.planner(c) for i in range(2)}
        mask=int(name[1:])
        tr=simulate(c,ps,Receiver(mask))
    elif name.startswith('off_'):
        ps={i:a.Actor(c,'teacher_'+name.split('_')[1]) for i in range(2)}
        tr=m.run(c,0,ps)
    else:
        from e80_d import actor
        ps={i:actor(c,name) for i in range(2)}
        tr=simulate(c,ps,Receiver(7))
    latency=[s['sensor_stats'][i]['local_decision_ms']+s['sensor_stats'][i]['message_ms']+r['executor_ms']
             for s in tr['logs'] for i,r in s['minco'].items()]
    assert np.isfinite(latency).all()
    e.save(dest,dict(case=c['case'],layout=c['layout'],arm=name,latency=latency,
         **diagnostic(tr,ps),**e.base.geometry.outcome(tr)))


def smoke(mask):
    c=m.cases('train')[0]
    w=e.read(Path(c['path']))
    xy=w['worlds'][0]['initial']
    xy[:2]=[xy[4]-.01,xy[5]]
    with TemporaryDirectory(dir=OUT) as d:
        path=Path(d)/'fixture.json'
        e.save(path,w)
        case=dict(c,path=str(path))
        ps={i:m.planner(case) for i in range(2)}
        tr=simulate(case,ps,Receiver(mask),4)
        assert tr['logs'][0]['captures'] and len(tr['logs'])==4
        assert bool(tr['logs'][3]['sensor_stats']['1']['local_captures'])==bool(mask&CAP)
        diagnostic(tr,ps)
        if mask in (0,7):
            other={i:m.planner(case) for i in range(2)}
            m.run(case,2 if mask else 0,other,4)
            for left,right in zip(m.records(ps),m.records(other)):
                for v,b in zip(left,right):np.testing.assert_allclose(v,b,atol=1e-6,rtol=0)
    return mask


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    torch.set_num_threads(1)
    print('maps',check_splits())
    with ProcessPoolExecutor(8) as pool:
        print('passed',list(pool.map(smoke,range(8))))

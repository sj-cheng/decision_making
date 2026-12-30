"""Audit P5 on disk. Recompute events at 100 Hz, margins, brake tails and counts. No inference."""
import json,sys,hashlib,csv,time,os
from pathlib import Path
from collections import Counter, defaultdict
from multiprocessing import get_context
import numpy as np
out=Path(__file__).resolve().parent
p=out.parent
p4=p.parent/'parallel4'
code=out.parents[6]/'code/e56'
base=out.parents[3]
def load(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,rows):
    with (out/f).open('w',newline='') as s:
        w=csv.DictWriter(s,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def run(job):
    panel,arm,seed,g,c,rev,weight=job
    path=p/'eval'/g/arm/c['case']
    r=load(path/'run.json')
    s=r['summary']
    log=r['logs']
    T=s['cycles']
    assert s['group']==g and s['arm']==arm and s['revision']==rev and s['checkpoint_sha256']==weight
    assert (s['case'],s['seed'],s['case_seed'],s['map_hash'],s['world_sha256'])==(c['case'],seed,c['seed'],c['map_hash'],c['sha'])
    assert s['protocol']=='P4-disc-5Hz' and s['requested_cycles']==80 and s['link']['packets']==10*T and s['link']['bytes_sent']==710*T
    assert len(log)==T and tuple(s['vehicle_order'])==NAMES and s['hz']==HZ and s['radius']==.3 and s['buffer']==BUFFER
    with np.load(path/'motion.npz') as z:
        history=z['history']
        boxes=z['boxes']
        stops=[z['stop_'+k] for k in NAMES]
    assert sha(base/c['path'])==c['sha'] and hashlib.sha256(boxes.astype('<f8').tobytes()).hexdigest()==c['map_hash']
    assert history.shape==(1+T*HZ,4,3,2) and np.isfinite(history).all()
    pos=history[:,:,0]
    init=np.array(load(base/c['path'])['worlds'][0]['initial']).reshape(-1)[:8].reshape(4,2)
    assert np.allclose(init,pos[0],atol=1e-9,rtol=0)
    verify(stops,boxes)
    for j,t in enumerate(stops):assert np.allclose(history[-1,j],t[0],atol=1e-8,rtol=0)
    gaps=clearance([history[:,j] for j in range(4)],boxes)
    for k,vs in gaps.items():
        for key,v in vs.items():assert v>=BUFFER and abs(v-s['gaps'][k][key])<1e-8
    for j,limit in [(1,np.asarray(SPEED)),(2,ACCEL)]:
        for x in (history[:,:,j],np.diff(history[:,:,j-1],axis=0)*HZ):
            assert (np.linalg.norm(x,axis=2)<=limit+1e-7).all()
    # Capture is impossible at all other ticks. Give a tolerance to the prefilter only.
    dist=np.linalg.norm(pos[:,2:,None,:]-pos[:,None,:2,:],axis=3)
    near=dist.min(axis=1)
    live=np.ones(2,bool)
    events=[]
    for tick in np.flatnonzero((near<=1+1e-9).any(axis=1)):
        if not ((near[tick]<=1+1e-9)&live).any():continue
        for a,b in capture_pairs(pos[tick,2:],pos[tick,:2],(True,True),live,boxes):
            events.append((int(tick),a,b))
            live[b]=False
        if len(events)==2:break
    assert events==[(round(e['time']*HZ),e['pursuer'],e['evader']) for e in s['events']]
    for t,a,b in events:
        off=((t+99)//100+2)*100
        if off<len(pos):
            assert np.max(abs(history[off:,b,1:]))<1.e-8 and np.max(abs(pos[off:,b]-pos[off,b]))<1.e-8
    assert T==80 or len(events)==2
    count=Counter(v for l in log for v in l['vetoed'])
    assert count==s['vetoes']
    v=count['P0']+count['P1']
    e=count['E0']+count['E1']
    d=int(len(events)==2)
    f=int(bool(events))
    t1=events[0][0]/100 if f else 80.
    t2=events[-1][0]/100 if d else 80.
    g0=gaps['pairs']
    wall=min(gaps['static'][k] for k in NAMES[2:])
    team=g0['P0-P1']
    enemy=min(x for k,x in g0.items() if 'E' in k and 'P' in k)
    gap=min(wall,team,enemy)
    choices=Counter()
    first_menu=[]
    for i,l in enumerate(log):
        assert i==l['cycle']
        for a in NAMES[2:]:
            m=l['local'][a]
            choices[m['choice']]+=1
            if a in l['vetoed']:
                conf=l['conflicts'][a]
                for key,prefix in [('static','static'),('team','P'),('enemy','E')]:
                    choices['hit_'+key]+=int(any(x.startswith(prefix) for x in conf))
            if 'candidates' in m:
                good=[x for x in m['candidates'] if not x['reason']]
                if not i:first_menu.append([(x['index'],x['label'],x['prefix_end']) for x in good])
                if good:
                    pick=max(good,key=lambda z:z['score'])
                    assert m['selected_index']==pick['index']
                    alt=max(good,key=lambda z:z['f2'])
                    choices['decisions']+=1
                    choices['diff_f2']+=int(pick['index']!=alt['index'])
                    choices['diff_path']+=int(abs(pick['prefix_end'][0]-alt['prefix_end'][0])+abs(pick['prefix_end'][1]-alt['prefix_end'][1])>1e-5)
                else:assert m['selected_index']==-1
    first_hash=hashlib.sha256(json.dumps(first_menu).encode()).hexdigest() if first_menu else ''
    # For every single-capture failure inspect the remaining target from the next whole second.
    nearest=exposure=tail_blind=first_seen=visible=''
    if f and not d:
        target=1-events[0][2]
        after=int(t1)+1
        exposure=max(0,80-after)
        if after<=80:
            nearest=round(float(np.min(near[after*100:,target])),5)
        if exposure:
            seen=[any(target in l['local'][a]['camera'] for a in NAMES[2:]) for l in log[after:]]
            visible=sum(seen)
            tail_blind=int(len(seen)>=10 and not any(seen[-10:]))
            first_seen=seen.index(True) if any(seen) else -1
    return dict(panel=panel,group=g,arm=arm,seed=seed,case=c['case'],layout=c['layout'],map_hash=c['map_hash'],case_seed=c['seed'],
        games=1,first=f,double=d,clean=d*int(not v),all_clean=d*int(not(v+e)),no_fallback=d*int(not(v+choices['reserve'])),
        veto=v,eveto=e,any_p=int(v>0),any_e=int(e>0),cycles=T,first_s=t1,double_s=t2,single_s=round(t2-t1,2),at50=int(d and t2<=50),
        p_gap=gap,p_static=wall,p_team=team,p_enemy=enemy,under5=int(gap<.05),under1=int(gap<.01),all_min=min(min(z.values()) for z in gaps.values()),
        **{k:choices[k] for k in ['policy','search','avoid','tangent','reserve','decisions','diff_f2','diff_path','hit_static','hit_team','hit_enemy']},
        nearest=nearest,exposure=exposure,visible=visible,first_seen=first_seen,tail_blind=tail_blind,menu=first_hash)
def prepare():
    plan=load(p/'eval/plan.json')
    dev=load(p4/'development/verified.json')
    test=load(p/'holdout/verified.json')
    train=load(p.parent/'rebuild_5hz_v1/schedule.json')
    v=load(p/'value/ready.json')
    assert sha(p/'value/dataset.npz')==v['sha'] and sha(p.parent/'rebuild_5hz_v1/schedule.json')==v['schedule']
    assert sha(p4/'development/verified.json')==plan['panels']['development'] and sha(p/'holdout/verified.json')==plan['panels']['holdout']
    mh={c['map_hash'] for c in test}
    assert not mh&{c['map_hash'] for c in train+dev} and len(mh)==20 and len(test)==200
    with np.load(p/'value/dataset.npz') as z:
        assert not set(z['maps'])&mh and len(z['maps'])==20000 and z['valid'].sum()==79731
    cross=load(p/'eval/cross/manifest.json')
    for data in [plan,cross]:
        for name,h in data['files'].items():assert sha(code/name)==h,name
    p4ck=p4/'titan'/load(p4/'titan/A5F_100000.json')['path']
    def weight(a,seed):
        if a=='A5F':return sha(p4ck if seed==771 else p/f'titan/train/A5F/A5/{seed}/checkpoint_100000.pt')
        if a=='A5L3':return sha(p.parent/'parallel3/A5/771/policy_00128.pt')
        return sha(p.parent/f'models/{seed}.pt')
    def ranker(a,seed):
        if not a.startswith('V'):return None
        loc=p4/'value/fit' if a.startswith('V1') else p/f'value/fit/{seed}'
        h=sha(loc/'model.pt')
        done=load(loc/'done.json')
        assert done['model_sha256']==h and done['seed']==seed and done['metrics_sha256']==sha(loc/'metrics.json')
        if a.startswith('V2'):assert done['dataset_sha256']==v['sha']
        return h
    jobs=[]
    targets={}
    for path,n in [(p/'eval',4960),(p/'eval/cross',410)]:
        progress=load(path/'progress.json')
        assert not progress.get('errors') and not progress.get('failures') and not progress['live']
        assert progress['completed']==progress['total']==n and progress['scores']==load(path/'scores.json')
    for panel,seed,a in plan['matrix']:
        g=f'{panel}_{seed}_{a}'
        file=p/'eval'/g/'manifest.json'
        meta=load(file)
        digest=weight(a,seed)
        assert meta==dict(panel=panel,seed=seed,arm=a,weight=digest,ranker=ranker(a,seed),plan=sha(p/'eval/plan.json'))
        targets[g,a]=load(p/'eval/scores.json')[g]
        assert targets[g,a]==load(file.parent/'scores.json')[a]
        rev=sha(file)
        for c in (test if panel=='holdout' else dev):jobs.append((panel,a,seed,g,c,rev,digest))
    for a,scores in load(p/'eval/cross/scores.json').items():
        panel,cs=('valid',train[:50]) if a=='V1' else ('development',dev)
        assert weight(a,771)==cross['policy'][a] and cross['ranker']==ranker('V1',771)
        targets['cross',a]=scores
        for c in cs:jobs.append((panel,a,771,'cross',c,sha(p/'eval/cross/manifest.json'),weight(a,771)))
    assert len(jobs)==5370 and len(list((p/'eval').glob('*/*/*/run.json')))==5370
    return jobs,targets
if __name__=='__main__':
    sys.path.insert(0,str(code))
    from e87_body_replay import capture_pairs,verify,NAMES,HZ,BUFFER,SPEED,ACCEL,clearance
    start=time.time()
    jobs,targets=prepare()
    print('manifest checks passed',len(jobs),flush=True)
    rows=[]
    with get_context('fork').Pool(14) as pool:
        for row in pool.imap(run,jobs,chunksize=4):
            rows.append(row)
            if len(rows)%500==0:print(len(rows),int(time.time()-start),flush=True)
    for (g,a),expected in targets.items():
        group=[r for r in rows if r['group']==g and r['arm']==a]
        assert {k:sum(r[k] for r in group) for k in expected}==expected,(g,a)
    save('episodes.csv',rows)
    print('OK',len(rows),sum(r['cycles'] for r in rows),min(r['all_min'] for r in rows),int(time.time()-start))

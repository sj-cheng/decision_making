"""P07 offline evidence. From repository root: python experiments/E087/P07/inspect_results.py"""
import hashlib
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path
from itertools import groupby
import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[3]
ROOT=REPO/'current/E系列实验输出/e56_1000_cruise/e87/body_r030/parallel7/runs/20261230_1048'
OUT=ROOT/'analysis'
load=lambda f:json.loads(f.read_bytes())
digest=lambda b:hashlib.sha256(b).hexdigest()
PLAN=load(ROOT/'meta/plan.json')
REV=digest((ROOT/'meta/plan.json').read_bytes())
PANEL={c['case']:c for c in load(ROOT/'inputs/panel.json')}
REF={k: REPO/v for k,v in load(ROOT/'inputs/pilot_inputs.json')['references'].items() if not k.startswith('A')}
RADIO=load(ROOT/'inputs/comm_inputs.json')['reference_5hz']
TITAN={}


def read_batches():
    expected={(a,k) for a,items in PLAN['assignment'].items() for k in items}
    for f in sorted((OUT/'batches').glob('*.json')):
        r=load(f)
        assert r['revision']==REV and r['review']==digest((ROOT/'post/review.py').read_bytes())
        for z in r['rows']:
            key=z['arm'],z['case']
            assert key not in TITAN
            TITAN[key]=z
    assert set(TITAN)==expected and len(expected)==7560


def net_gaps(g):
    return [min(g['static'][k] for k in ('P0','P1')),g['pairs']['P0-P1'],
            min(v for k,v in g['pairs'].items() if k.startswith('E') and '-P' in k)]


def external(logs,kin,alive):
    counts=Counter()
    for k,row in enumerate(logs):
        for i,p in enumerate(('P0','P1')):
            obs=row['local'][p]
            m=obs['ppo']
            counts['total_actions']+=1
            counts[m['mapping']]+=1
            pos,vel,acc=kin[k,i+2]
            # Compare the two commands in the original velocity space.
            # 'fallback' returns the original request for the shared executor to modify.
            visible=[t for t in obs['camera'] if alive[k,t]]
            if not visible:continue
            delta=kin[k,visible,0]-pos
            u=delta[np.argmin(np.linalg.norm(delta,axis=1))]
            u=u/max(1e-8,np.linalg.norm(u))
            counts['seen_actions']+=1
            counts['visible_'+m['mapping']]+=1
            for label in ('requested','mapped'):
                v=(7.5*(np.asarray(m[label])-pos)-7*vel-2*acc)/8
                counts[label+'_dot']+=float(v@u)
                counts[label+'_toward']+=int(v@u>0)
                if label=='requested':
                    src=np.array(m['velocity'])
                    assert np.allclose(v,src*min(1.,1.125/max(1e-9,np.linalg.norm(src))),atol=2e-6)
            counts['actual_dot']+=float((kin[k+1,i+2,0]-pos)@u)
            counts['mean_dot']+=float(1.125*np.tanh(m['mean'])@u)
    return dict(counts)


def single(job):
    arm,key=job
    c=PANEL[key]
    ref=arm in REF
    src=(REF[arm] if ref else ROOT/'eval'/arm)/key
    raw=(src/'run.json').read_bytes()
    rh=digest(raw)
    r=json.loads(raw)
    s,logs=r['summary'],r['logs']
    n=s['cycles']
    assert len(logs)==n and s['world_sha256']==c['sha'] and s['seed']==771 and s['arm']==arm
    assert s['map_hash']==c['map_hash'] and s['case']==key and s['case_seed']==c['seed']
    assert s['radius']==.30 and s['hz']==100
    if ref:
        assert s['revision']==digest((src.parent.parent/'manifest.json').read_bytes())
        assert s['link']['bytes_sent']==710*n
        if arm in RADIO:assert abs(s['link']['mean_age']-.2)<1e-6
    else:
        assert rh==TITAN[job]['run_sha'] and s['revision']==REV
        assert s.get('comparison',{}).get('ok',True)
    with np.load(src/'motion.npz') as trace:
        kin=trace['history'][::100].copy()
    pos=kin[:,:,0]
    assert len(pos)==n+1
    events=s['events']
    times=np.full(2,80.)
    for e in events:times[e['evader']]=e['time']
    t=np.arange(n)
    active=t[:,None]<times
    pre=active.all(1)
    assert active.any(1).all()
    cam=np.array([[[j in row['local'][p]['camera'] for j in range(2)] for p in ('P0','P1')] for row in logs])
    any_seen=(cam & active[:,None,:]).any((1,2))
    delta=pos[:-1,2:,None]-pos[:-1,None,:2]
    dist=np.linalg.norm(delta,axis=3)
    close=(dist.min((1,2))<=2)&pre
    steps=np.linalg.norm(np.diff(pos[:,2:],axis=0),axis=2)
    # Projection onto nearest active target at each decision (offline only).
    unit=-delta/np.maximum(1e-8,dist[:,:,:,None])
    ids=np.where(active[:,None,:],dist,999).argmin(2)
    progress=(unit[t[:,None],np.arange(2),ids]*np.diff(pos[:,2:],axis=0)).sum(2)
    local=[row['local'][p] for row in logs for p in ('P0','P1')]
    counts=Counter(p for row in logs for p in row['vetoed'])
    assert s['vetoes']==counts
    veto=counts['P0']+counts['P1']
    peer=sum('P'+str(1-i) in row['conflicts'].get('P'+str(i),{}) for i in (0,1) for row in logs)
    double=int(len(events)==2)
    clean=double*int(not veto)
    g=net_gaps(s['gaps'])
    low=min(g)
    reserve=sum(x['choice']=='reserve' for x in local)
    brake=np.array([[row['local'][p]['choice']=='reserve' or p in row['vetoed'] for p in ('P0','P1')] for row in logs])
    streak=max((len(list(block)) for car in brake.T for b,block in groupby(car) if b),default=0)
    link=s['link']
    radio=link.get('age_ticks',[])
    avail=[x for x in radio if x is not None]
    res=dict(arm=arm,case=key,layout=c['layout'],map_hash=c['map_hash'],run_sha=rh,
             source='archive' if ref else s['line'],cycles=n,first=int(bool(events)),first_s=times.min(),
             double=double,double_s=times.max(),clean=clean,all_clean=double*int(not counts),
             veto=veto,veto_case=int(veto>0),peer_veto=peer,reserve=reserve,brake2=int(streak>=2),
             static=g[0],peer=g[1],opponent=g[2],gap=low,step_m=steps.sum(),slow=int((steps<.1).sum()),
             progress_m=progress.sum(),pre=pre.sum(),pre_seen=int((pre&any_seen).sum()),post=(~pre).sum(),
             post_blind=int((~pre&~any_seen).sum()),near=int(close.any()),seen=int((pre&any_seen).any()),
             missing=link.get('missing',0),slots=2*(n-1),old=sum(x>2 for x in avail),
             bytes_sent=link['bytes_sent'],dropped=link.get('dropped',0),age_total=sum(avail),
             win_no_reserve=clean*int(not reserve))
    for mm in (10,20,30,50):res['clean'+str(mm)]=clean*int(low>=mm/1000)
    if not ref:
        for k in ('cycles','double','first','clean','veto','peer_veto','reserve','clean20','slots','missing'):
            assert res[k]==TITAN[job][k],(job,k)
        res.update({'start_'+k:v for k,v in TITAN[job]['start'].items()})
        assert np.allclose(g,[TITAN[job]['worst'][k] for k in ('static','peer','opponent')])
    if arm.startswith('A'):
        res.update(external(logs,kin,active))
    else:
        valid=[x for x in local if x['selected_index']>=0]
        res['policy']=sum(x['choice']=='policy' for x in local)
        res['avoid']=sum(x['choice']=='avoid' for x in local)
        res['goal_gain']=sum(np.linalg.norm(np.asarray(x['goal'])-y)-np.linalg.norm(np.asarray(x['goal'])-z)
                             for x,y,z in zip(local,pos[:-1,2:].reshape(-1,2),pos[1:,2:].reshape(-1,2)))
        res['f2_regret']=sum(max(c['f2'] for c in x['candidates'] if c['score'] is not None)
                             -x['candidates'][x['selected_index']]['f2'] for x in valid)
        if arm.startswith('V3_P'):
            i=PLAN['arms'][arm]['car']
            marks=[k for k,z in enumerate(logs) if z['local']['P'+str(i)]['substituted']]
            res['subs']=len(marks)
            if marks:
                k=marks[0]
                with np.load(REF['V2']/key/'motion.npz') as f: original=f['history'][::100]
                assert np.array_equal(original[:k+1],kin[:k+1])
                res['first_change']=k
                res['executed']=int(np.linalg.norm(original[k+1,i+2,0]-kin[k+1,i+2,0])>1e-7)
                ref_events=load(REF['V2']/key/'run.json')['summary']['events']
                for span in (3,8):
                    cap=lambda ee:sum(k<e['time']<=k+span for e in ee)
                    res['delta_captures_'+str(span)]=cap(events)-cap(ref_events)
    return res


def extract():
    read_batches()
    jobs=[(a,k) for k in PANEL for a in [*REF,*PLAN['arms']]]
    with mp.get_context('fork').Pool(14) as pool:
        rows=[]
        for i,x in enumerate(pool.imap_unordered(single,jobs,chunksize=3),1):
            rows.append(x)
            if i%600==0:print('verified',i,flush=True)
    df=pd.DataFrame(rows).sort_values(['arm','case'])
    assert len(df)==8400 and not df.duplicated(['arm','case']).any()
    for a,rec in RADIO.items():
        part=df[df.arm==a].set_index('case').loc[list(PANEL)]
        assert digest(b''.join(bytes.fromhex(r) for r in part.run_sha))==rec['run_hashes_sha256']
        assert part.double.sum()==rec['double'] and part.clean.sum()==rec['clean']
    starts=['start_'+k for k in ('static','peer','opponent')]
    group=df.groupby('case')[starts]
    assert group.nunique().eq(1).all().all()
    df[starts]=group.transform('first')
    df['eligible']=(df[starts].min(axis=1)>=.02).astype(int)
    df['new20']=df.eligible*(df.gap<.02)
    for k in ('static','peer','opponent'):df['new_'+k]=df.eligible*(df[k]<.02)
    df.to_csv(OUT/'episodes.csv',index=False)


if __name__=='__main__':
    extract()

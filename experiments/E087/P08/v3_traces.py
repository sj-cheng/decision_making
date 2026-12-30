"""Descriptive four-way replay of already recorded V2 and V3 arms, without new rollouts."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,csv,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PREV=ROOT.parents[2]/'parallel7/runs/20261230_1048'
REPO=next(p for p in ROOT.parents if (p/'experiments/E087').exists())
OUT=ROOT/'analysis'
read=lambda p:json.loads(p.read_bytes())
refs=read(ROOT/'inputs/pilot_inputs.json')['references']
ARMS={a:REPO/refs[a] for a in ['V2','V3']}
ARMS.update({a:PREV/'eval'/a for a in ('V3_P0_all','V3_P1_all')})
CARS=('P0','P1')


def features(r,h,t,stop):
    rows=r['logs']
    ev=r['summary']['events']
    x=Counter({k:0 for k in ('seen_any','seen_both','target_slots','both_within4','same_side','feasible',
                            'candidates','no_feasible','veto_cycles','peer_conflict','vehicle_rejects')})
    for k in range(t,stop):
        row=rows[k]
        assert row['cycle']==k
        x['peer_conflict']+=int(any(q in row['conflicts'].get(p,{}) for p,q in (CARS,CARS[::-1])))
        x['veto_cycles']+=int(bool(set(CARS)&set(row['vetoed'])))
        for p in CARS:
            local=row['local'][p]
            feasible=sum(c['reason'] is None for c in local['candidates'])
            x['feasible']+=feasible
            x['candidates']+=len(local['candidates'])
            x['no_feasible']+=int(feasible==0)
            x['vehicle_rejects']+=local['rejected']['vehicles']
        for e in range(2):
            if any(a['evader']==e and a['time']<=k for a in ev):continue
            x['target_slots']+=1
            seen=[e in row['local'][p]['camera'] for p in CARS]
            x['seen_any']+=int(any(seen))
            x['seen_both']+=int(all(seen))
            v=h[k,2:]-h[k,e]
            if np.linalg.norm(v,axis=1).max()<=4.:
                x['both_within4']+=1
                x['same_side']+=int(v[0]@v[1]>0)
    return dict(x,steps=stop-t,events=sum(t<a['time']<=stop for a in ev),
                peer_gap=min(z['gaps']['pairs']['P0-P1'] for z in rows[t:stop]))


def game(c):
    paths={a:p/c['case'] for a,p in ARMS.items()}
    records={}
    hist={}
    for a,p in paths.items():
        r=read(p/'run.json')
        s=r['summary']
        assert (s['arm'],s['seed'],s['case_seed'],s['world_sha256'],s['map_hash'])==(a,771,c['seed'],c['sha'],c['map_hash'])
        assert s['radius']==.30 and s['hz']==100 and s['vehicle_order']==['E0','E1','P0','P1']
        with np.load(p/'motion.npz') as z:hist[a]=z['history'][::100,:,0].copy()
        records[a]=r
    n=min(len(r['logs']) for r in records.values())
    def selected(a,k):
        return tuple(records[a]['logs'][k]['local'][p]['selected_index'] for p in CARS)
    first=next((k for k in range(n) if len({selected(a,k) for a in ARMS})>1),None)
    move=next((k for k in range(n) if any(np.abs(h[k+1]-hist['V2'][k+1]).max()>1e-7 for h in hist.values())),None)
    wins={a:int(len(r['summary']['events'])==2) for a,r in records.items()}
    item=dict(case=c['case'],first_choice=first,first_motion=move,**wins)
    rows=[]
    if first is not None:
        item['max_pre_error']=max(float(np.max(np.abs(h[:first+1]-hist['V2'][:first+1]))) for h in hist.values())
        for length in (3,8):
            stop=min(n,first+length)
            for a,r in records.items():
                rows.append(dict(case=c['case'],arm=a,t0=first,horizon=length,double=wins[a],
                                 action0=selected(a,first)[0],action1=selected(a,first)[1],
                                 **features(r,hist[a],first,stop)))
    return item,rows


def save(name,rows):
    path=OUT/name
    with path.with_suffix('.partial').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix('.partial').replace(path)


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        items,rows=zip(*pool.map(game,read(ROOT/'inputs/panel.json')))
    assert len(items)==120
    save('v3_cases.csv',items)
    save('v3_windows.csv',[z for group in rows for z in group])
    summary=dict(cases=len(items),first_choice=sum(x['first_choice'] is not None for x in items),
                 first_motion=sum(x['first_motion'] is not None for x in items),
                 prefix_mismatch=sum(x.get('max_pre_error',0)>1e-7 for x in items),
                 wins={a:sum(x[a] for x in items) for a in ARMS},
                 revision=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'v3_summary.json').write_text(json.dumps(summary)+'\n')
    print(summary)

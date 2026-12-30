"""Offline E87 telemetry replay and paired analysis. Does not publish commands."""
from pathlib import Path
import csv,json,struct,time
import numpy as np
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "experiments"))
from E087.locations import stage

ROOT = stage("point")
W=struct.Struct('<BId7dBB')
def read(p):return json.loads(p.read_bytes())

def replay(path):
    row=read(path)
    with np.load(ROOT/'traces'/path.parent.name/(path.stem+'.npz')) as z:
        data={k:z[k] for k in z.files}
    n=row['cycles']
    assert data['timing'].shape==(n,2,2)
    assert data['curves'].shape==(n,2,21,2)
    assert all(np.isfinite(a).all() for a in data.values())
    raw=data['wire'].tobytes()
    assert row['bytes_sent']==len(raw)==row['packets']*W.size
    packets=list(W.iter_unpack(raw))
    assert all(p[1]==j for j,p in enumerate(packets,1))
    delivered=data['received']
    assert len(delivered)==(2*(n-1) if packets else 0)
    for t,i,seq,age,a,x,y in delivered:
        p=packets[int(seq)-1]
        assert p[0]==1-i and .099999<=age<=4 and abs(t-p[2]-age)<1e-7
        assert 0<=a<=1 and p[10] in range(4)
        intent=a*np.array(p[8:10])+(1-a)*(np.array(p[3:5])+.6*np.array(p[5:7]))
        np.testing.assert_allclose(intent,[x,y],atol=1e-7)
    # Goal association is an offline nearest-target proxy, never an actor input.
    q0=np.asarray(data['targets'][:-1])
    goals=data['goals'][1:]
    pre=np.arange(1,n)<row['first']
    dist=np.linalg.norm(goals[:,:,None,:]-q0[:,None,:,:],axis=-1)
    assoc=dist.argmin(-1)
    same=((assoc[:,0]==assoc[:,1])&pre).sum()
    # Signed dot product distinguishes opposite half-planes relative to a common target.
    q=q0[np.arange(len(q0)),assoc[:,0]]
    d=data['poses'][:-1]-q[:,None,:]
    opposite=((d[:,0]*d[:,1]).sum(1)<0)&(assoc[:,0]==assoc[:,1])&pre
    # Location at the next decision boundary versus the intent received then.
    err=[np.linalg.norm(np.array([x,y])-data['poses'][int(t)-1,1-int(i)])
         for t,i,j,age,a,x,y in delivered if packets[int(j)-1][-1]]
    return [int(pre.sum()),int(same),int(opposite.sum()),int((~data['feasible']).sum()),
        int(data['braking'].sum()),len(err),float(sum(err)),float(np.linalg.norm(data['goals']-data['endpoints'],axis=-1).mean())]

def dump(p,rows):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w') as f:csv.writer(f).writerows(rows)
    tmp.replace(p)

def report(arms, replay_map=map):
    maps=read(ROOT/'development/cases.json')
    ids=[(s,c) for s in (771,772,773) for c in maps]
    assert len(ids)==600
    summary=[['arm','n','wins771','wins772','wins773','double_pct','double_capped_s','second_given_first_pct',
        'collision_games','payload_bytes_per_team_second','mean_age_s','decision_and_executor_p95_ms',
        'same_target_proxy_pct','opposite_given_same_proxy_pct','infeasible_actions','braking_tails',
        'received_xy_vs_current_m','goal_endpoint_gap_m']]
    paired=[['arm','control','delta_pp','map_low95','map_high95','only_arm','only_control']]
    wins={};events={}
    for g in arms:
        rows=[];paths=[]
        for s,c in ids:
            p=ROOT/'results'/f'{g}_{s}'/(c['case']+'.json')
            r=read(p)
            assert r['seed']==s and r['map_hash']==c['map_hash'] and r['case_seed']==c['seed']
            rows.append(r)
            paths.append(p)
        diagnostics=list(replay_map(replay,paths))
        pre,same,opp,bad,tails,ne,err,gap=np.sum(diagnostics,axis=0)
        w=wins[g]=np.array([int(r['captures']==2) for r in rows])
        events[g]=[r['events'] for r in rows]
        ages=[x for x in rows if x['mean_age'] is not None]
        summary.append([g,600,*w.reshape(3,200).sum(1).tolist(),100*w.mean(),np.mean([r['double'] for r in rows]),
            100*w.sum()/max(1,sum(r['captures']>=1 for r in rows)),sum(r['collisions']>0 for r in rows),
            sum(r['bytes_sent'] for r in rows)/sum(r['cycles'] for r in rows),
            np.average([r['mean_age'] for r in ages],weights=[r['cycles']-1 for r in ages]) if ages else '',
            np.percentile([t for r in rows for t in r['latency']],95),100*same/max(pre,1),100*opp/max(same,1),
            int(bad),int(tails),err/ne if ne else '',gap/600])
        print(time.ctime(),'validated',g,int(w.sum()),flush=True)
    if 'A4' in wins:assert events['A4']==events['D5'],'replication mismatch'
    # Keep the bootstrap draws identical to the two-host merge for each pair.
    layouts=np.array([c['map_hash'] for s,c in ids])
    assert len(set(layouts))==20
    comparisons=[('A4',f'A{i}') for i in (1,2,3,5,6,7,8)]+[(f'B{i}',f'B{j}') for i,j in ((3,1),(3,2),(6,4),(6,5))]+[(g,'A4') for g in arms if g[0] in 'CD' and g!='D5']
    for g,b in comparisons:
        if g not in wins or b not in wins:continue
        dif=wins[g]-wins[b]
        v=np.array([dif[layouts==l].mean() for l in sorted(set(layouts))])
        ci=np.percentile(np.random.default_rng(870103).choice(v,(50000,20)).mean(1)*100,[2.5,97.5])
        paired.append([g,b,100*dif.mean(),*ci,int(sum(dif>0)),int(sum(dif<0))])
    dump(ROOT/'summary.csv',summary)
    data=dict(keys=[[s,c['case'],c['map_hash'],c['seed']] for s,c in ids],
              wins={g:w.tolist() for g,w in wins.items()},summary=summary)
    tmp=ROOT/'report.tmp'
    tmp.write_text(json.dumps(data))
    tmp.replace(ROOT/'report.json')
    dump(ROOT/'paired.csv',paired)

if __name__=='__main__':
    import sys
    folders=sorted((ROOT/'results').glob('*_771'))
    arms=[p.name.split('_')[0] for p in folders]
    assert len(arms) in (10,20)
    if 'merge' in sys.argv:
        host=read(ROOT/'report.json')
        titan=json.load(sys.stdin)
        assert host['keys']==titan['keys'] and host['summary'][0]==titan['summary'][0]
        assert not (host['wins'].keys() & titan['wins'].keys())
        wins={**host['wins'],**titan['wins']}
        assert len(wins)==30
        dump(ROOT/'all_scores.csv',host['summary']+titan['summary'][1:])
        pairs=[['arm','control','delta_pp','low95_maps','high95_maps','delta771','delta772','delta773','only_arm','only_control']]
        comparisons=[('A4',f'A{i}') for i in (1,2,3,5,6,7,8)]
        comparisons+=[(f'B{i}',f'B{j}') for i,j in ((3,1),(3,2),(6,4),(6,5))]
        comparisons+=[(g,'A4') for g in sorted(wins) if g[0] in 'CD' or g in ('B3','B6')]
        for g,b in comparisons:
            v=np.array(wins[g])-np.array(wins[b])
            maps=np.array([x[2] for x in host['keys']])
            d=np.array([v[maps==m].mean() for m in sorted(set(maps))])
            assert len(d)==20
            ci=np.percentile(np.random.default_rng(870103).choice(d,(50000,20)).mean(1)*100,[2.5,97.5])
            pairs.append([g,b,100*v.mean(),*ci,*list(v.reshape(3,200).mean(1)*100),int(sum(v>0)),int(sum(v<0))])
        dump(ROOT/'all_paired.csv',pairs)
        print('merged',len(wins),'arms',len(pairs)-1,'comparisons')
    elif 'sample' in sys.argv:
        for g in arms:
            p=next((ROOT/'results').glob(g+'_77?/*.json'),None)
            if p:print(g,p.name,replay(p)[:5])
    else:
        while any(not (ROOT/'results'/f'{g}.done.json').is_file() for g in arms):
            if 'wait' not in sys.argv:raise RuntimeError('batch still running')
            time.sleep(60)
        if 'parallel' in sys.argv:
            from multiprocessing import Pool
            import os
            with Pool(min(8,len(os.sched_getaffinity(0)))) as pool:
                report(arms,pool.map)
        else:
            report(arms)

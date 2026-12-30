"""Run in analysis_1228 on either host. Compact replay diagnostics without model calls."""
import csv,json
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
def trace(g,s,c):return root/'traces'/f'{g}_{s}'/(c+'.npz')
def result(g,s,c):return read(root/'results'/f'{g}_{s}'/(c+'.json'))
arms=sorted(p.name.split('.')[0] for p in (root/'results').glob('*.done.json'))
assert len(arms) in (20,10)
name='main' if 'A1' in arms else 'titan'
counts={'matching_D3_D6':0,'matching_A4_D5':0}
def check(a,b,s,c):
    r,t=[result(g,s,c) for g in (a,b)]
    for k in ['events','cycles','collisions','captures','first','double','mean_age']:
        assert r[k]==t[k],(a,b,s,c,k)
    with np.load(trace(a,s,c)) as u,np.load(trace(b,s,c)) as v:
        for k in ('poses','targets','endpoints','goals','feasible','braking','curves'):
            assert np.array_equal(u[k],v[k]),(a,b,s,c,k)
        for k in ('received','wire'):
            x=u[k];y=v[k]
            if a=='D3':
                if k=='received':x,y=[z[:,[0,1,3,4,5,6]] for z in (x,y)]
                else:
                    # Last pair of packets in each cycle. Strip only sequence numbers.
                    x=x.reshape(-1,2,71);y=y.reshape(-1,20,71)[:,18:]
                    x,y=[np.delete(z,[1,2,3,4],axis=2) for z in (x,y)]
            assert np.array_equal(x,y),(a,b,s,c,k)
    counts[f'matching_{a}_{b}']+=1
def predict(g,s,c):
    with np.load(trace(g,s,c)) as z:
        msg=z['received']; curves=z['curves']; poses=z['poses']
        t=msg[:,0].astype(int);p=1-msg[:,1].astype(int)
        assert np.allclose(msg[:,3],.2) and t.min()==1 and t.max()==len(poses)-1
        # At t-0.2 the five planned waypoints are t, t+0.2, ..., t+0.8.
        uniform=curves[t-1,p,10:19:2].astype('d').mean(1)
        point=msg[:,5:7]
        if g=='A4': np.testing.assert_allclose(point,uniform,atol=2e-6)
        # Compare same observations and same realized future on these logged trajectories.
        errors=[np.linalg.norm(z-poses[t,p],axis=1) for z in (uniform,point)]
        return [len(t),*(float(x.sum()) for x in errors)]
with open(root/'analysis_1228'/f'{name}.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow('arm seed case layout hash case_seed captures first double collisions packets bytes cycles calls_over_1s n_pred sum_uniform_m sum_intent_m'.split())
    for g in arms:
        for s in (771,772,773):
            for case in read(root/'development/cases.json'):
                c=case['case']
                r=result(g,s,c)
                assert r['arm']==f'{g}_{s}' and r['host']==name
                assert r['case']==c and r['seed']==s and r['map_hash']==case['map_hash'] and r['case_seed']==case['seed']
                assert len(r['events'])==r['captures'] and 0<=r['first']<=r['double']<=80 and (r['captures']==2 or r['double']==80)
                assert len(r['latency'])==2*r['cycles'] and r['bytes_sent']==71*r['packets']
                if g=='D3':check('D3','D6',s,c)
                if g=='A4':check('A4','D5',s,c)
                pred=predict(g,s,c) if g in ['A4','C8'] else (0,0,0)
                w.writerow([g,s,c,r['layout'],r['map_hash'],r['case_seed'],r['captures'],r['first'],r['double'],r['collisions'],r['packets'],r['bytes_sent'],r['cycles'],sum(x>1000 for x in r['latency']),*pred])
        print(g,'ok',flush=True)
if name=='main':
    assert set(counts.values())=={600}
    print(counts)
    (root/'analysis_1228/replay_checks.json').write_text(json.dumps(counts))

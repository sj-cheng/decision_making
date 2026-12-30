"""Matched analysis of the 20 completed R groups and frozen B2. Read only completed panels."""
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,json
import numpy as np
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code/legacy_runs"))

from e87_r_eval import DEV,OUT,ROOT,GROUPS,FREQ,source,sha,read,BOOTSTRAPS,BOOT_SEED
from e87_body_batch import OUT as B2

AN=OUT/'analysis'
POINT=ROOT/'analysis_1228'
BASE='R0_B2'
P=('P0','P1')
def csv_in(p):
    with p.open() as f: return list(csv.DictReader(f))
def csv_out(p,rows):
    with p.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def row(job):
    tag,key,s=job
    root=B2/'episodes' if tag==BASE else DEV/tag
    p=root/key
    assert (p/'motion.npz').stat().st_size>0
    run=read(p/'run.json')
    assert s==run['summary'] and len(run['logs'])==s['cycles']
    n=s['cycles']
    ev=s['events']
    w=len(ev)==2
    first=ev[0]['time'] if ev else 80.
    close=ev[1]['time'] if w else 80.
    gap=min(s['gaps']['pairs'].values())
    sta=min(s['gaps']['static'].values())
    assert min(gap,sta)>=s['buffer'] and s['radius']==.30 and s['hz']==100 and s['requested_cycles']==80
    assert (n==80 or w) and 0<first<=close<=80
    assert all(.6<=event['distance']<1 for event in ev)
    assert len(s['gaps']['pairs'])==6 and len(s['gaps']['static'])==4
    pv=sum(s['vetoes'].get(j,0) for j in P)
    moves=0
    static=peer=enemy=inactive=postv=0
    for t in run['logs']:
        for j in t['vetoed']:
            if j not in P: continue
            con=t['conflicts'][j]
            moves+=1
            static+=int('static' in con)
            peer+=int(any(k in con for k in P))
            enemy+=int(any(k.startswith('E') for k in con))
            if t['cycle']>=first and ev:
                postv+=1
                inactive+=int('E'+str(ev[0]['evader']) in con)
    assert moves==pv
    post=[t for t in run['logs'] if ev and t['cycle']>=first]
    seen=[any(1-ev[0]['evader'] in t['local'][j]['camera'] for j in P) for t in post]
    earlymiss=first<=30 and not w
    return dict(tag=tag,key=key,seed=s['seed'],layout=s['layout'],first=int(bool(ev)),double=int(w),first_s=first,
        double_s=close,only=int(bool(ev) and not w),early=int(first<=30),early_miss=int(earlymiss),
        seen_late=int(earlymiss and sum(seen[-20:])>=10),early_miss_no_veto=int(earlymiss and not pv),
        no_p_veto_double=int(w and not pv),no_veto_double=int(w and not s['vetoes']),veto_case=int(pv>0),
        veto=pv,static=static,peer=peer,enemy=enemy,postv=postv,inactive=inactive,
        gap=gap,static_gap=sta,p_gap=s['gaps']['pairs']['P0-P1'],
        p_static_gap=min(s['gaps']['static'][j] for j in P),cycles=n,
        local_change=2*n-sum(s['choices'][j].get('policy',0) for j in P),
        post=len(post),seen=sum(seen),post_change=sum(t['local'][j]['choice']!='policy' for t in post for j in P))
def collect():
    ref=read(B2/'complete.json')
    assert len(ref)==600 and len(GROUPS)==20
    jobs=[]
    for tag in [BASE]+GROUPS:
        a,g=tag.split('_')
        table=ref if tag==BASE else read(DEV/(tag+'.json'))
        assert sorted(table)==sorted(ref)
        digests={i:sha(source('oldA4' if tag==BASE else a,i)) for i in (771,772,773)}
        for k in sorted(ref):
            s=table[k]
            assert all(s[field]==ref[k][field] for field in ('layout','case_seed','map_hash','case','seed'))
            assert k==str(s['seed'])+'_'+s['case'] and s['checkpoint_sha256']==digests[s['seed']]
            assert s['link']['packets']==s['cycles']*2*FREQ[g] and s['link']['bytes_sent']==71*s['link']['packets']
            if tag!=BASE: assert s['arm']==a and s['config']==g
            jobs.append((tag,k,s))
    tables={}
    with ProcessPoolExecutor(8) as pool:
        for r in pool.map(row,jobs,chunksize=20):
            tables.setdefault(r['tag'],[]).append(r)
    csv_out(AN/'episodes.csv',[r for rows in tables.values() for r in rows])
    for file in ['main','titan']:
        original=csv_in(POINT/(file+'.csv'))
        for arm in ['A2','A3','A4','B2','B3','B5','B6']:
            cells={r['seed']+'_'+r['case']:r for r in original if r['arm']==arm}
            if not cells: continue
            assert sorted(ref)==sorted(cells)
            records=[]
            for k in sorted(ref):
                c=cells[k]
                assert (c['hash'],int(c['case_seed']))==(ref[k]['map_hash'],ref[k]['case_seed'])
                records.append(dict(key=k,layout=int(c['layout']),first=int(int(c['captures'])>=1),
                    double=int(int(c['captures'])==2),double_s=float(c['double']),first_s=float(c['first'])))
            tables['point_'+arm]=records
    return tables

def analyze(tables):
    layout=np.array([r['layout'] for r in tables[BASE]])
    assert sorted(Counter(layout).values())==[30]*20
    samples=np.random.default_rng(BOOT_SEED).integers(20,size=(BOOTSTRAPS,20))
    # Each bootstrap draw resamples whole maps, retaining the paired policies and seeds.
    weights=np.zeros((len(samples),20))
    for j in range(20): weights[:,j]=(samples==j).sum(1)/20
    def contrast(a,b):
        x,y=tables[a],tables[b]
        assert [r['key'] for r in x]==[r['key'] for r in y]
        lost=[r for r,s in zip(x,y) if r['double']<s['double']]
        gained=[r for r,s in zip(x,y) if r['double']>s['double']]
        z=dict(a=a,b=b,new=len(gained),lost=len(lost),lost_first=sum(r['first'] for r in lost),
            lost_early=sum(r['first_s']<=30 for r in lost),lost_no_veto=sum(not r['veto'] for r in lost))
        for metric,scale in [('double',100),('first',100),('double_s',1),('first_s',1),('no_p_veto_double',100),('veto_case',100)]:
            if metric not in y[0]: continue
            d=np.array([r[metric]-s[metric] for r,s in zip(x,y)])*scale
            means=np.array([d[layout==k].mean() for k in np.unique(layout)])
            ci=np.percentile(weights@means,[2.5,97.5])
            z[metric]=[round(v,3) for v in [means.mean(),*ci]]
            if metric=='double':
                z['maps_up_equal_down']=[int((means>0).sum()),int((means==0).sum()),int((means<0).sum())]
        return z
    summary={}
    for a,x in tables.items():
        summary[a]=z={}
        if 'gap' in x[0]:
            for k in ('gap','static_gap','p_gap','p_static_gap'):
                z[k]=min(r[k] for r in x)
                z[k+'_below1cm']=sum(r[k]<.01 for r in x)
            for k in ('only','early','early_miss','seen_late','early_miss_no_veto','no_p_veto_double','no_veto_double','veto_case',
                      'veto','static','peer','enemy','postv','inactive','cycles','local_change','post','seen','post_change'):
                z[k]=sum(r[k] for r in x)
            z['seed_wins']=[sum(r['double'] for r in x if r['seed']==s) for s in (771,772,773)]
        for k in ('first','double','first_s','double_s'):
            z[k]=round(sum(r[k] for r in x)/(600 if k.endswith('_s') else 1),4)
    comparisons=[]
    for g,a,b in [('B2',BASE,'R4_B2'),('B3','oldA4_B3','R4_B3'),('B5','oldA7_B5','R5_B5'),
                  ('B6','oldA7_B6','R5_B6'),('A2','oldB1_A2','R6_A2'),('A3','oldB1_A3','R6_A3'),('A4','oldB1_A4','R6_A4')]:
        comparisons.extend([(a,'point_'+g),(b,a)])
    comparisons.extend([('oldA4_B3',BASE),('oldA7_B6','oldA7_B5'),('R4_B2','R4_B1'),('R5_B5','R5_B4'),('R6_A2','R6_A1'),
        ('R4_B3','R4_B2'),('R5_B6','R5_B5'),('R6_A3','R6_A2'),('R6_A4','R6_A2'),('R6_D6','R6_A4'),('R2_B2','R1_B2'),
        ('R3_B2','R2_B2'),('R4_B2','R3_B2'),('R5_B5','R4_B2'),('R4_B2','R1_B2')])
    paired={a+' vs '+b:contrast(a,b) for a,b in comparisons}
    old_gap={r['seed']+'_'+r['case']:float(r['min_m']) for r in csv_in(POINT/'next/B2_cases.csv')}
    old=tables['point_B2']
    pairs=list(zip(old,tables[BASE]))
    assert len(old_gap)==600
    grouped={}
    for hit in [True,False]:
        part=[(i,j) for i,j in pairs if (old_gap[i['key']]<.60)==hit]
        grouped[str(hit)]=dict(n=len(part),point_wins=sum(i['double'] for i,j in part),
            old_win_new_loss=sum(i['double']>j['double'] for i,j in part),
            old_loss_new_win=sum(i['double']<j['double'] for i,j in part))
    (AN/'results.json').write_text(json.dumps(dict(arms=summary,paired=paired,point_subsets=grouped),indent=2))
    for name,z in paired.items(): print(name,z['double'],z['new'],z['lost'],z['lost_first'],z['lost_early'],z['lost_no_veto'],z.get('no_p_veto_double'))
    print(grouped)
if __name__=='__main__':
    AN.mkdir(exist_ok=True)
    analyze(collect())

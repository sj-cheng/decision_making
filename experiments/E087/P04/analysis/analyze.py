"""P4 audit. All outcomes matched on full case ID, map, model seed, spawn and source world.
Run directly in dm_env_py311. No training, generation or policy execution.
"""
import csv,hashlib,json
from pathlib import Path
from collections import Counter
import multiprocessing as mp
import numpy as np

out=Path(__file__).resolve().parent
root=out.parent
code=out.parents[6]/'code/e56'
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(f,rows):
    with (out/f).open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def check_code(files):
    for name,checksum in files.items():
        assert sha(code/name)==checksum,name

def episode(job):
    path,arm,group,ck,revision,case=job
    d=load(path)
    s,logs=d['summary'],d['logs']
    assert (s['seed'],s['case'],s['case_seed'],s['map_hash'],s['world_sha256'])==(771,case['case'],case['seed'],case['map_hash'],case['sha'])
    assert (s['arm'],s['group'],s['checkpoint_sha256'],s['revision'])==(arm,group,ck,revision)
    assert s['radius']==.3 and s['hz']==100 and s['requested_cycles']==80 and s['protocol']=='P4-disc-5Hz'
    T=s['cycles']
    assert s['link']['packets']==10*T and s['link']['bytes_sent']==710*T and len(logs)==T
    events=s['events']
    assert T==80 or len(events)==2
    assert all(.6<=e['distance']<1.0 for e in events)
    assert s['min_centre_distance']>=.6 and s['min_static_gap']>=s['buffer']
    assert Counter(p for l in logs for p in l['vetoed'])==s['vetoes']
    pair=s['gaps']['pairs']
    walls=min(s['gaps']['static'][k] for k in ('P0','P1'))
    pgap=min([walls]+[v for k,v in pair.items() if 'P' in k])
    double=int(len(events)==2)
    first=int(len(events)>0)
    veto=sum(s['vetoes'].get(p,0) for p in ('P0','P1'))
    other=sum(s['vetoes'].values())-veto
    times=[]
    c=Counter()
    for l in logs:
        for p in ('P0','P1'):
            local=l['local'][p]
            if 'total_ms' in local:times.append(local['total_ms'])
            if p in l['vetoed']:
                conflicts=l['conflicts'][p]
                c['wall']+=int('static' in conflicts)
                c['peer']+=int(any('P' in k for k in conflicts))
                c['evader']+=int(any('E' in k for k in conflicts))
            c[local['choice']]+=1
            cand=local.get('candidates')
            if cand is not None:
                ok=[x for x in cand if not x['reason']]
                if ok:
                    pick=max(ok,key=lambda x:x['score'])
                    assert local['selected_index']==pick['index']
                    alt=max(ok,key=lambda x:x['f2'])
                    c['different_F2']+=int(alt['index']!=pick['index'])
                    c['different_path']+=int(np.linalg.norm(np.subtract(alt['prefix_end'],pick['prefix_end']))>1e-5)
                    c['options']+=1
                    c['skipped']+=int(pick['index']!=ok[0]['index'])
                    c['n_feasible']+=len(ok)
                else:assert local['selected_index']==-1
    return dict(group=group,arm=arm,case=case['case'],layout=case['layout'],map_hash=s['map_hash'],case_seed=s['case_seed'],
        games=1,first=first,double=double,clean=int(double and not veto),all_clean=int(double and not (veto+other)),
        veto=veto,evader_veto=other,veto_games=int(veto>0),cycles=T,
        first_s=events[0]['time'] if first else 80.,double_s=events[-1]['time'] if double else 80.,
        p_min_gap=pgap,p_wall=walls,p_peer=pair['P0-P1'],under_1cm=int(pgap<.01),under_5cm=int(pgap<.05),
        **{k:c[k] for k in ('wall','peer','evader','policy','search','avoid','reserve','options','n_feasible','skipped','different_F2','different_path')}),times

def verify():
    schedule=root.parent/'rebuild_5hz_v1/schedule.json'
    devfile=root/'development/verified.json'
    schedule_data=load(schedule)
    val=schedule_data[:50]
    dev=load(devfile)
    assert len({c['map_hash'] for c in dev})==12 and len({c['map_hash'] for c in val})==5
    assert not {c['map_hash'] for c in dev}&{c['map_hash'] for c in schedule_data}
    for c in dev+val:assert sha(out.parents[3]/c['path'])==c['sha']
    snap=load(root/'titan/snapshot.json')
    assert len(snap['status'])==9 and len(snap['checkpoints'])==11
    train=[]
    for arm,s in snap['status'].items():
        fit=s['fit']
        assert fit['complete'] and s['phase']=='complete' and fit['steps']==s['ready_steps']==s['collect']['steps']>=fit['goal']
        train.append(dict(arm=arm,goal=fit['goal'],steps=fit['steps'],episodes=s['collect']['episodes'],batches=fit['batch']))
    save('train.csv',train)
    value=root/'value'
    marker=load(value/'fit/done.json')
    assert marker['status']=='complete'
    assert sha(value/'fit/model.pt')==marker['model_sha256']
    assert sha(value/'fit/metrics.json')==marker['metrics_sha256']
    assert sha(value/'dataset.npz')==marker['dataset_sha256']==load(value/'ready.json')['sha']
    check_code(marker['sources'])
    check_code(load(value/'manifest.json')['versions'])
    with np.load(value/'dataset.npz') as z:
        assert z['x'].shape==(2000,4,41) and z['valid'].sum()==7955
        assert set(z['maps'])<={c['map_hash'] for c in schedule_data[50:]}
        assert not set(z['maps'])&{c['map_hash'] for c in val+dev}
        np.testing.assert_allclose(z['outcomes']@np.array([5,-.5,.2],np.float32),z['y'],atol=1.e-6)
    tasks=[]; scoring={}; keys={}
    for base in sorted((root/'eval').iterdir()):
        g=base.name
        manifest=load(base/'manifest.json')
        check_code(manifest.get('files',{}))
        if (base/'runtime.json').exists():check_code(load(base/'runtime.json'))
        progress=load(base/'progress.json')
        score=load(base/'scores.json')
        assert progress['completed']==progress['total'] and not progress['failures'] and score==progress['scores'] and not progress['live']
        new=g in ('dev','value')
        cases=dev if new else val
        assert manifest['panel']==sha(devfile if new else schedule)
        assert progress['total']==len(cases)*len(score)
        if g=='value':
            assert marker['model_sha256']==manifest['model'] and sha(root/'eval/dev/manifest.json')==manifest['dev']
            assert manifest['runner']==sha(code/'e87_p4_value_run.py')
        for a,totals in score.items():
            if g=='value':weight=manifest['policy']
            else:weight=manifest['weights'][a]
            if g in snap['checkpoints']:
                meta=snap['checkpoints'][g]
                assert weight==meta['sha256']==sha(root/'titan'/meta['path'])
                assert meta['previous_steps']<int(g.split('_')[-1])<=meta['steps']
            elif a.startswith('A5'):assert weight==sha(root.parent/'parallel3/A5/771/policy_00128.pt')
            else:assert weight==sha(root.parent/'models/771.pt')
            assert len(list((base/a).glob('*/run.json')))==len(cases)
            scoring[g,a]=totals
            rev=sha(base/'manifest.json')
            for c in cases:
                tasks.append((base/a/c['case']/'run.json',a,g,weight,rev,c))
    assert len(tasks)==1940 and len(set(t[0] for t in tasks))==1940
    with mp.get_context('fork').Pool(10) as pool: results=pool.map(episode,tasks,chunksize=4)
    records=[r for r,t in results]
    summaries=[]
    for (g,a),score in scoring.items():
        rows=[r for r in records if r['group']==g and r['arm']==a]
        assert {k:sum(r[k] for r in rows) for k in score}==score
        keys[g,a]=rows
        tt=[v for r,t in results if r['group']==g and r['arm']==a for v in t]
        assert not tt or len(tt)==2*score['cycles']
        sums={k:sum(r[k] for r in rows) for k in list(rows[0])[6:] if k not in ('p_min_gap','p_wall','p_peer','double_s','first_s')}
        summary=dict(group=g,arm=a,**sums,veto_per100=round(100*sums['veto']/sums['cycles'],4),
                     p95_ms=round(float(np.percentile(tt,95)),3) if tt else '',p50_ms=round(float(np.median(tt)),3) if tt else '',
                     first_s=round(np.mean([r['first_s'] for r in rows]),4),double_s=round(np.mean([r['double_s'] for r in rows]),4),
                     min_gap=min(r['p_min_gap'] for r in rows))
        summaries.append(summary)
        print(g,a,*(summary[k] for k in ('double','clean','all_clean','veto_games','veto','evader_veto','veto_per100','first_s','double_s','under_1cm','under_5cm','p50_ms','p95_ms')))
    save('episodes.csv',records)
    save('totals.csv',summaries)
    return keys

if __name__=='__main__':verify()

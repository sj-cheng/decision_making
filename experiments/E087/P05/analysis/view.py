"""Build a standalone dashboard from validated games. Run after audit.py."""
from audit import *
series=['V2','V2fix','F2','B2-common','A5F','safe05']
with (out/'episodes.csv').open() as f:
    rows=[x for x in csv.DictReader(f) if x['panel']=='holdout' and x['arm'] in series]
def key(x):return x['seed'],x['case']
ids=sorted({key(x) for x in rows})
assert len(ids)==600
data={}
for a in series:
    records=sorted([x for x in rows if x['arm']==a],key=key)
    assert [key(x) for x in records]==ids
    data[a]=[[int(x[k]) for k in ('double','clean','all_clean')]+[min(100,int(float(x['p_gap'])*1000))] for x in records]
save('clearance.csv',[dict(arm=a,minimum_mm=t,games=600,**{key:sum(x[i] for x in data[a] if x[-1]>=t) for i,key in enumerate(('double','clean','all_clean'))}) for a in series for t in range(51)])
cases=[]
for seed,case,other,brief,focus in [
    (772,'e87p5h15_s02','F2','V2 在 13.40 秒先抓到一辆，后来距另一辆最近 1.011 米，仍未满足 1 米捕获条件。F2 在 30.13 秒双捕。',None),
    (773,'e87p5h04_s06','V2fix','固定余量时，P1 从第 8 到 69 周期连续 62 次沿用制动预案。V2 在 53.17 秒完成双捕。',3900),
    (772,'e87p5h03_s06','F2','F2 首捕较早，但第二辆始终没有抓到。V2 在 27.42 秒首捕，35.62 秒双捕。',3562)]:
    item=dict(seed=seed,case=case,brief=brief,methods=[])
    for a in ['V2',other]:
        folder=p/f'eval/holdout_{seed}_{a}'/a/case
        r=load(folder/'run.json')
        with np.load(folder/'motion.npz') as z:
            pos=z['history'][:,:,0,:]
            boxes=z['boxes']
        if a=='V2':
            item['boxes']=boxes.tolist()
            init=pos[0]
            if focus is None:
                start=(1+int(r['summary']['events'][0]['time']))*100
                target=1-r['summary']['events'][0]['evader']
                d=np.linalg.norm(pos[start:,2:]-pos[start:,target,None],axis=2).min(axis=1)
                focus=start+int(np.argmin(d))
                print(case,focus, d.min())
        else:np.testing.assert_allclose(init,pos[0])
        item['focus']=focus
        item['methods'].append(dict(name=a,events=r['summary']['events'],pos=np.round(pos,5).tolist(),
               reserve=[l['cycle'] for l in r['logs'] if any(l['local'][i]['choice']=='reserve' for i in ['P0','P1'])]))
    cases.append(item)
(out/'results.html').write_text((out/'template.html').read_text().replace('__DATA__',json.dumps(data,separators=(',',':'))).replace('__CASES__',json.dumps(cases,ensure_ascii=False,separators=(',',':'))))

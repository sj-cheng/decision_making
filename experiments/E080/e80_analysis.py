"""Paired development-set analysis. Resample layouts, keeping all starts and seeds paired."""
import hashlib,json,csv
import numpy as np
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e80_peer import OUT, CASES

def read(p):
    return json.loads(p.read_text())

def save(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    cases=sorted(read(CASES/'cases.json'),key=lambda c:(c['layout'],c['case']))
    assert [c['layout'] for c in cases]==list(np.repeat(np.arange(20),10))
    assert len(set(c['case'] for c in cases))==200
    old=CASES.parent/'results'
    root=OUT/'E'
    reports=read(OUT/'ABCD.json')['arms']|read(root/'report6.json')|read(root/'report24.json')
    remote=read(root/'verified6.json')['hashes']|read(root/'verified24.json')['hashes']|read(root/'verifiedSplit24.json')
    assert len(remote)==2616
    arms={}
    info=[]
    for tag,stats in reports.items():
        name,_,seed=tag.partition('_')
        if name in ('A0','A7'):folder=old/('set8_p0' if name=='A0' else 'set8_p2')
        elif name in ('E2','E3','il'):folder=old/(dict(E2='local',E3='team',il='il')[name]+'_'+seed+'_p2')
        else:folder=(root if name.startswith('E') else OUT)/'results'/tag
        assert len(list(folder.glob('*.json')))==200
        rows=[]
        for c in cases:
            path=folder/(c['case']+'.json')
            raw=path.read_bytes()
            r=json.loads(raw)
            assert (r['case'],r['layout'])==(c['case'],c['layout'])
            if name.startswith('E') and r.get('host')=='secondary':
                assert hashlib.sha256(raw).hexdigest()==remote.pop(str(path.relative_to(root)))
            rows.append([r['captures']==2,r['captures']>0,r['first'],r['double'],r['collisions']])
        a=np.array(rows,dtype=float)
        assert list(a.sum(0)[[0,1,4]])==[stats[k] for k in ('double','first','collisions')]
        arms.setdefault(name,{})[seed]=a
        info.append(dict(method=name,seed=seed,first=stats['first'],double=stats['double'],double_pct=stats['double']/2,by40=int((a[:,3]<=40).sum()),by60=int((a[:,3]<=60).sum()),collisions=stats['collisions'],first_s_cap80=a[:,2].mean(),double_s_cap80=a[:,3].mean(),titan=stats['secondary_n'],primary_p95_ms=stats['p95']))
    assert not remote
    data={k:np.stack([v[s] for s in sorted(v)]) for k,v in arms.items()}
    save('per_seed.csv',info)
    boot=np.random.default_rng(80).integers(20,size=(50000,20))
    results=[]
    def contrast(label,d):
        maps=d.reshape(-1,20,10).mean((0,2))*100
        lo,hi=np.quantile(maps[boot].mean(1),[.025,.975])
        row=dict(pair=label,delta_pp=round(float(maps.mean()),3),lo=round(float(lo),3),hi=round(float(hi),3),map_wins=int(sum(maps>0)),map_losses=int(sum(maps<0)))
        results.append(row)
        return row
    for i in (1,2,4):
        diff=np.stack([data[f'A{j+i}'][0,:,0]-data[f'A{j}'][0,:,0] for j in range(8) if not j&i])
        print(contrast('field '+str(i),diff))
    for x,y in [('A7','A0'),('A4','A0'),('A7','A3'),('il','off'),('gate','control'),('predict','control'),('E3','E2'),('E8','E7'),('E8','E3'),('E8','il'),('E8','A7'),('E8','A0'),('E5','E4'),('E9','E8'),('E10','E9'),('E6','E5'),('E11','E8'),('E12','E8')]:
        a,b=np.broadcast_arrays(data[x],data[y])
        delta=a[:,:,0]-b[:,:,0]
        both=(a[:,:,2]<=40)&(b[:,:,2]<=40)
        out=contrast(x+'-'+y,delta)
        out.update(wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                   both_first_by40=int(both.sum()),left_double_early=int(a[:,:,0][both].sum()),
                   right_double_early=int(b[:,:,0][both].sum()))
        print(out)
    for name in ('il','E7'):
        a,b=data['E8'],data[name]
        diff=(a[:,:,3]<=40).astype(float)-(b[:,:,3]<=40)
        contrast('E8-'+name+' at 40s',diff)
    keys=list(dict.fromkeys(k for row in results for k in row))
    save('paired_maps.csv',[{k:r.get(k,'') for k in keys} for r in results])
    for k in ['A0','A7','il','E7','E8','E9']:
        a=data[k]
        print(k,[int(((a[:,:,3]<=t)&(a[:,:,0]==1)).sum()) for t in (40,50,60,70,80)])
    for k,v in read(OUT/'ABCD.json')['C'].items():
        if k=='attention':print(k,*[np.mean([r[q] for r in v],0) for q in ('error_m','within_1m')])

def replay_values():
    from e80_b import torch, Team, data, B_KINDS, SEEDS
    torch.set_num_threads(1)
    d=data('valid')
    y=d[-1]
    out=[]
    print('reference and retrospective best',y[:,0].sum(0),y.max(1).values.sum(0))
    for k in B_KINDS:
        for s in SEEDS:
            net=Team(k)
            net.load_state_dict(torch.load(OUT/'B'/f'{k}_{s}.pt',map_location='cpu',weights_only=True))
            with torch.no_grad():
                a=net.eval()(*d[:-1]).argmax(1)
            gain=y.gather(1,a[:,None,:])[:,0]-y[:,0]
            assert abs(gain.mean().item()-read(OUT/'B'/f'{k}_{s}.json')['gain'])<1e-5
            out.append(dict(kind=k,seed=s,changed_of_800=int((a>0).sum()),
                            rescued=int((gain>0).sum()),lost=int((gain<0).sum()),
                            nominal_rescued=int((gain[:,0]>0).sum()),nominal_lost=int((gain[:,0]<0).sum())))
    save('value_changes.csv',out)


if __name__=='__main__':
    main()
    replay_values()

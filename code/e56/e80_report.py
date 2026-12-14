"""Summaries and completeness checks. Test results never go into training inputs."""
from e80_common import OUT,SEEDS,e,m,B_KINDS,C_KINDS,D_KINDS,np,torch
from e80_sim import check_splits

def load(folder,cs):
    rows=[e.read(folder/(c['case']+'.json')) for c in cs]
    assert len(rows)==200 and all(r['case']==c['case'] and r['layout']==c['layout'] for c,r in zip(cs,rows))
    return rows


def stats(rows,ref,other):
    def score(data):return np.asarray([int(r['captures']==2) for r in data])
    # Timing from another CPU cannot be pooled with the main deployment timing.
    local=[r['latency'] for r in rows if r.get('host')!='secondary']
    result=dict(n=len(rows),secondary_n=len(rows)-len(local),double=int(score(rows).sum()),first=sum(int(r['captures']>0) for r in rows),
                collisions=int(sum(r['collisions'] for r in rows)),
                p95=float(np.percentile(np.concatenate(local),95)) if local else None)
    for k,v in [('set8_p2',ref),('set8_p0',other)]:
        delta=score(rows)-score(v)
        means=np.asarray([delta[[r['layout']==l for r in rows]].mean() for l in range(20)])
        ci=np.quantile(np.random.default_rng(8001).choice(means,(20000,20)).mean(1),[.025,.975])
        result[k]=dict(wins=int(sum(delta>0)),losses=int(sum(delta<0)),map_interval=ci.tolist())
    return result


def models(group,kinds):
    out={}
    for kind in kinds:
        res=[]
        for seed in SEEDS:
            path=OUT/group/f'{kind}_{seed}'
            record=e.read(path.with_suffix('.json'))
            assert record and path.with_suffix('.pt').is_file()
            res.append(record)
        out[kind]=res
    return out


def summarize():
    assert check_splits()==50
    cs=m.cases('test')
    base=m.OUT/'results'
    p0,p2=[load(base/f'set8_p{v}',cs) for v in (0,2)]
    tables={'A0':stats(p0,p2,p0),'A7':stats(p2,p2,p0)}
    for seed in SEEDS:tables[f'il_{seed}']=stats(load(base/f'il_{seed}_p2',cs),p2,p0)
    for arm in [f'A{i}' for i in range(1,7)]+[f'{k}_{s}' for k in ('off',*D_KINDS) for s in SEEDS]:
        rows=load(OUT/'results'/arm,cs)
        assert all(x['arm']==arm for x in rows)
        tables[arm]=stats(rows,p2,p0)
    probes={}
    for field in (1,2,4,7):
        rows=[e.read(OUT/'probes'/str(field)/(c['case']+'.json')) for c in m.cases('train')]
        used=[r for r in rows if not r.get('skip')]
        probes[str(field)]=dict(n=len(used),changed=sum(r['changed'] for r in used),
            wins=sum(r['captures']==2 and not r['base_double'] for r in used),
            losses=sum(r['captures']<2 and r['base_double'] for r in used))
    e.save(OUT/'ABCD.json',dict(arms=tables,probes=probes,B=models('B',B_KINDS),
                                      C=models('C',C_KINDS),D=models('D',D_KINDS)))


if __name__=='__main__':summarize()
